from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from adaptive_s2s.audio_hnet import (
    CHUNK_SCALARS,
    CausalAudioHNet,
    ChunkOutput,
    UniformTickChunker,
)

QWEN35_MODEL_ID = "Qwen/Qwen3.5-9B"
QWEN35_AUDIO_START_ID = 248070
QWEN35_AUDIO_END_ID = 248071
QWEN35_AUDIO_PAD_ID = 248076

QWEN35_LORA_TARGET_SUFFIXES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_b",
    "in_proj_a",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


@dataclass(frozen=True)
class BridgeConfig:
    encoder_width: int = 320
    llm_dim: int = 4096
    projector_hidden: int = 1024
    projector_dropout: float = 0.0
    standardize_input: bool = False
    append_summary_token: bool = False
    chunker_kind: str = "uniform"
    uniform_stride: int = 4
    include_contour: bool = False
    hnet_target_ratio: float = 4.0
    hnet_max_chunk_ticks: int = 12
    audio_start_id: int = QWEN35_AUDIO_START_ID
    audio_end_id: int = QWEN35_AUDIO_END_ID
    audio_pad_id: int = QWEN35_AUDIO_PAD_ID

    def __post_init__(self):
        if self.encoder_width < 1 or self.llm_dim < 1 or self.projector_hidden < 1:
            raise ValueError("Dimensions must be positive")
        if self.chunker_kind not in {"uniform", "hnet"}:
            raise ValueError("chunker_kind must be 'uniform' or 'hnet'")


def resolve_qwen35_hidden_size(model: nn.Module) -> int:
    cfg = getattr(model, "config", None)
    if cfg is None:
        raise ValueError("Model has no config attribute")
    text_cfg = getattr(cfg, "text_config", None)
    if text_cfg is not None and hasattr(text_cfg, "hidden_size"):
        return int(text_cfg.hidden_size)
    if hasattr(cfg, "hidden_size"):
        return int(cfg.hidden_size)
    raise ValueError("Cannot determine hidden_size from model config")


def resolve_qwen35_lora_targets(model: nn.Module) -> list[str]:
    linear_suffixes: set[str] = set()
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and "visual" not in name.split("."):
            linear_suffixes.add(name.rsplit(".", 1)[-1])
    matched = [s for s in QWEN35_LORA_TARGET_SUFFIXES if s in linear_suffixes]
    if not matched:
        raise ValueError("No Qwen3.5 LoRA target linear layers found")
    return matched


def resolve_audio_token_ids(tokenizer: Any) -> tuple[int, int, int]:
    tokens = ("<|audio_start|>", "<|audio_pad|>", "<|audio_end|>")
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    if any(token not in vocab for token in tokens):
        raise ValueError("Tokenizer is missing the Qwen audio symbols")
    start, pad, end = (int(vocab[token]) for token in tokens)
    if min(start, pad, end) < 0 or len({start, pad, end}) != 3:
        raise ValueError("Expected three distinct nonnegative audio IDs")
    return start, pad, end


class AudioSoftTokenProjector(nn.Module):
    def __init__(
        self,
        encoder_width: int,
        llm_dim: int,
        hidden_dim: int = 1024,
        *,
        in_dim: int | None = None,
        dropout: float = 0.0,
        standardize_input: bool = False,
        append_summary_token: bool = False,
    ):
        super().__init__()
        self.encoder_width = int(encoder_width)
        self.in_dim = int(in_dim) if in_dim is not None else (self.encoder_width + CHUNK_SCALARS)
        self.llm_dim = int(llm_dim)
        self.hidden_dim = int(hidden_dim)
        self.standardize_input = bool(standardize_input)
        self.append_summary_token = bool(append_summary_token)
        if self.standardize_input:
            self.register_buffer("feat_mean", torch.zeros(self.in_dim, dtype=torch.float32))
            self.register_buffer("feat_std", torch.ones(self.in_dim, dtype=torch.float32))
        self.fc1 = nn.Linear(self.in_dim, self.hidden_dim)
        self.act = nn.GELU()
        self.norm = nn.LayerNorm(self.hidden_dim)
        self.drop = nn.Dropout(float(dropout))
        self.fc2 = nn.Linear(self.hidden_dim, self.llm_dim)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.fc2.bias)
        if self.append_summary_token:
            self.summary_fc1 = nn.Linear(self.in_dim * 2, self.hidden_dim)
            self.summary_norm = nn.LayerNorm(self.hidden_dim)
            self.summary_fc2 = nn.Linear(self.hidden_dim, self.llm_dim)
            nn.init.normal_(self.summary_fc2.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.summary_fc2.bias)
        self.noisy_token = nn.Parameter(torch.zeros(1, 1, self.llm_dim))
        nn.init.normal_(self.noisy_token, mean=0.0, std=0.02)

    def normalize_features(self, chunk_embeddings: Tensor) -> Tensor:
        if not self.standardize_input:
            return chunk_embeddings
        mean = self.feat_mean.to(device=chunk_embeddings.device, dtype=chunk_embeddings.dtype)
        std = self.feat_std.to(device=chunk_embeddings.device, dtype=chunk_embeddings.dtype)
        return ((chunk_embeddings - mean) / std).clamp(-6.0, 6.0)

    def fit_stats(self, chunks_flat: Tensor) -> None:
        if not self.standardize_input:
            return
        vals = chunks_flat.detach().float()
        if vals.ndim != 2 or vals.size(1) != self.in_dim or vals.size(0) == 0:
            raise ValueError("Expected non-empty 2D chunk tensor matching projector in_dim")
        mean = vals.mean(dim=0)
        std = vals.std(dim=0, unbiased=False).clamp_min(1e-3)
        self.feat_mean.copy_(mean.to(device=self.feat_mean.device))
        self.feat_std.copy_(std.to(device=self.feat_std.device))

    def chunk_hidden(self, chunk_embeddings: Tensor) -> Tensor:
        if chunk_embeddings.size(-1) != self.in_dim:
            raise ValueError(f"Expected chunk dim {self.in_dim}, got {chunk_embeddings.size(-1)}")
        x = self.normalize_features(chunk_embeddings)
        return self.drop(self.norm(self.act(self.fc1(x))))

    def forward(self, chunk_embeddings: Tensor) -> Tensor:
        return self.fc2(self.chunk_hidden(chunk_embeddings))

    def summary_hidden(self, chunk_embeddings: Tensor, valid_chunks: Tensor) -> Tensor:
        x = self.normalize_features(chunk_embeddings)
        mask = valid_chunks.to(device=x.device, dtype=torch.bool)
        counts = mask.sum(dim=1).clamp_min(1)
        mean_vec = (x * mask.unsqueeze(-1).to(dtype=x.dtype)).sum(dim=1) / counts.to(dtype=x.dtype).unsqueeze(
            -1
        )
        last_idx = (counts - 1).view(-1, 1, 1).expand(-1, 1, x.size(-1))
        last_vec = x.gather(1, last_idx).squeeze(1)
        pair = torch.cat((mean_vec, last_vec), dim=-1)
        return self.drop(self.summary_norm(self.act(self.summary_fc1(pair))))

    def project_summary(self, chunk_embeddings: Tensor, valid_chunks: Tensor) -> Tensor:
        return self.summary_fc2(self.summary_hidden(chunk_embeddings, valid_chunks))


class Qwen35AudioBridge(nn.Module):
    def __init__(self, cfg: BridgeConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.chunker_kind == "uniform":
            self.chunker: nn.Module = UniformTickChunker(
                width=cfg.encoder_width,
                stride=cfg.uniform_stride,
                include_contour=cfg.include_contour,
            )
        else:
            self.chunker = CausalAudioHNet(
                width=cfg.encoder_width,
                target_ratio=cfg.hnet_target_ratio,
                max_chunk_ticks=cfg.hnet_max_chunk_ticks,
            )
        self.projector = AudioSoftTokenProjector(
            encoder_width=cfg.encoder_width,
            llm_dim=cfg.llm_dim,
            hidden_dim=cfg.projector_hidden,
            in_dim=int(self.chunker.out_dim),
            dropout=cfg.projector_dropout,
            standardize_input=cfg.standardize_input,
            append_summary_token=cfg.append_summary_token,
        )

    def encode_chunks(
        self,
        hidden: Tensor,
        valid_ticks: Tensor | None = None,
        energy: Tensor | None = None,
        snr: Tensor | None = None,
        *,
        noisy_mask: Tensor | None = None,
        reconstruct: bool = False,
    ) -> tuple[Tensor, Tensor, ChunkOutput, Tensor | None]:
        if isinstance(self.chunker, CausalAudioHNet):
            chunk_out, recon = self.chunker(
                hidden, valid_ticks=valid_ticks, energy=energy, snr=snr, reconstruct=reconstruct
            )
        else:
            chunk_out = self.chunker(hidden, valid_ticks=valid_ticks, energy=energy, snr=snr)
            recon = None

        if chunk_out.embeddings.size(1) == 0:
            soft = hidden.new_zeros((hidden.size(0), 0, self.cfg.llm_dim))
            return soft, chunk_out.valid_chunks, chunk_out, recon

        soft = self.projector(chunk_out.embeddings)
        valid_chunks = chunk_out.valid_chunks.clone()
        if self.cfg.append_summary_token:
            summary_tok = self.projector.project_summary(chunk_out.embeddings, valid_chunks).unsqueeze(1)
            has_any = valid_chunks.any(dim=1, keepdim=True)
            soft = torch.cat((soft, summary_tok), dim=1)
            valid_chunks = torch.cat((valid_chunks, has_any), dim=1)
        if noisy_mask is not None and bool(noisy_mask.any().item()):
            soft = soft.clone()
            for i in range(hidden.size(0)):
                if bool(noisy_mask[i].item()):
                    soft[i, 0] = self.projector.noisy_token[0, 0].to(dtype=soft.dtype, device=soft.device)
                    valid_chunks[i, :] = False
                    valid_chunks[i, 0] = True
        return soft, valid_chunks, chunk_out, recon

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": self.cfg.__dict__,
                "state_dict": self.state_dict(),
            },
            path,
        )

    @classmethod
    def load(cls, path: Path, map_location: str = "cpu") -> Qwen35AudioBridge:
        payload = torch.load(path, map_location=map_location, weights_only=True)
        bridge = cls(BridgeConfig(**payload["config"]))
        bridge.load_state_dict(payload["state_dict"])
        return bridge


def build_audio_turn_token_ids(
    prefix_ids: list[int],
    user_text_ids: list[int],
    suffix_ids: list[int],
    num_audio_tokens: int,
    *,
    audio_start_id: int = QWEN35_AUDIO_START_ID,
    audio_pad_id: int = QWEN35_AUDIO_PAD_ID,
    audio_end_id: int = QWEN35_AUDIO_END_ID,
) -> list[int]:
    if num_audio_tokens < 0:
        raise ValueError("num_audio_tokens must be non-negative")
    audio_block = (
        [audio_start_id, *([audio_pad_id] * num_audio_tokens), audio_end_id] if num_audio_tokens > 0 else []
    )
    return [*prefix_ids, *audio_block, *user_text_ids, *suffix_ids]


def build_sft_example_ids(
    prompt_ids: list[int],
    reply_ids: list[int],
    stop_token_id: int | None = None,
) -> tuple[list[int], list[int]]:
    target = list(reply_ids)
    if stop_token_id is not None and (not target or target[-1] != stop_token_id):
        target.append(int(stop_token_id))
    full_ids = [*prompt_ids, *target]
    labels = [-100] * len(prompt_ids) + target
    return full_ids, labels


def inject_soft_audio_embeddings(
    input_ids: Tensor,
    text_embeds: Tensor,
    soft_audio: Tensor,
    valid_audio: Tensor,
    *,
    audio_pad_id: int = QWEN35_AUDIO_PAD_ID,
) -> Tensor:
    b, seq_len, dim = text_embeds.shape
    if input_ids.shape != (b, seq_len):
        raise ValueError("input_ids and text_embeds batch/sequence shapes must match")
    if soft_audio.size(0) != b or soft_audio.size(2) != dim:
        raise ValueError("soft_audio batch or hidden dim mismatch")

    if valid_audio.shape != soft_audio.shape[:2] or valid_audio.dtype != torch.bool:
        raise ValueError("Expected a boolean mask for the audio embeddings")
    slots = input_ids.to(text_embeds.device) == audio_pad_id
    active = valid_audio.to(text_embeds.device)
    if not torch.equal(slots.sum(1), active.sum(1)):
        raise ValueError("Audio pad count must match valid audio chunks in each turn")
    output = text_embeds.clone()
    output[slots] = soft_audio.to(text_embeds)[active]
    return output
