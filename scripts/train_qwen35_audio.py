from __future__ import annotations

import argparse
import collections
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from torch import Tensor, nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from phase6_audio_dataset import (
    Phase6Example,
    load_manifest,
    make_random_shuffled_control,
    validate_phase6_manifest,
)

from adaptive_s2s.audio_hnet import TICK_SECONDS
from inkling_duplex.qwen_audio_bridge import (
    QWEN35_MODEL_ID,
    BridgeConfig,
    Qwen35AudioBridge,
    build_audio_turn_token_ids,
    build_sft_example_ids,
    inject_soft_audio_embeddings,
    resolve_audio_token_ids,
    resolve_qwen35_hidden_size,
    resolve_qwen35_lora_targets,
)


@dataclass
class EncodedTickCacheItem:
    hidden: Tensor
    energy: Tensor
    snr: Tensor
    noisy: bool


@dataclass
class PreparedSample:
    example: Phase6Example
    prefix_ids: list[int]
    user_text_ids: list[int]
    suffix_ids: list[int]
    reply_ids: list[int]
    stop_id: int | None
    ticks: EncodedTickCacheItem | None


def load_mono_16k(path: Path) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        import soxr

        audio = soxr.resample(audio, sr, 16000).astype(np.float32)
    return np.ascontiguousarray(audio, dtype=np.float32)


@torch.inference_mode()
def extract_v6_ticks(
    runtime: Any,
    audio16: np.ndarray,
    *,
    noisy: bool = False,
    rich_prosody: bool = False,
) -> EncodedTickCacheItem:
    from adaptive_s2s.causal_prosody import extract_causal_frames
    from adaptive_s2s.delivery_model import BANDS, SAMPLES

    usable = (len(audio16) // SAMPLES) * SAMPLES
    if usable == 0:
        padded = np.zeros(SAMPLES, dtype=np.float32)
        padded[: len(audio16)] = audio16
        audio_in = padded
    else:
        audio_in = audio16[:usable]

    frames, _, _ = extract_causal_frames(audio_in)
    x = torch.from_numpy(frames)[None]
    if runtime.stem is not None:
        waveform = torch.as_tensor(audio_in, dtype=torch.float32)[None]
        local, _ = runtime.stem(waveform)
        x = torch.cat((x, local), dim=2)
    hidden, _ = runtime.model.encode(x)
    hidden = hidden[0].cpu().float()

    num_ticks = hidden.size(0)
    if rich_prosody and num_ticks > 0:
        spans = [(0, t + 1) for t in range(num_ticks)]
        probs = runtime.window_probabilities(hidden, spans).cpu().float()
        va = (probs @ runtime.anchors.to(dtype=probs.dtype, device=probs.device)).float()
        prosody_np = frames[: num_ticks * 4, BANDS:].reshape(num_ticks, 4, -1).mean(axis=1).astype(np.float32)
        prosody = torch.from_numpy(prosody_np)
        hidden = torch.cat((hidden, probs, va, prosody), dim=-1)

    tick_wave = audio_in[: num_ticks * SAMPLES].reshape(num_ticks, SAMPLES)
    rms = np.sqrt(np.mean(tick_wave * tick_wave, axis=1) + 1e-8).astype(np.float32)
    energy = torch.from_numpy(rms)
    snr_col = frames[: num_ticks * 4, -1].reshape(num_ticks, 4).mean(axis=1).astype(np.float32)
    snr = torch.from_numpy(snr_col)
    return EncodedTickCacheItem(hidden=hidden, energy=energy, snr=snr, noisy=noisy)


def render_qwen35_turn_parts(
    tokenizer: Any, example: Phase6Example
) -> tuple[list[int], list[int], list[int], list[int], int | None]:
    marker = "__PHASE6_AUDIO_SLOT__"
    messages: list[dict[str, str]] = [{"role": "system", "content": example.system_prompt}]
    for h in example.history:
        messages.append({"role": h["role"], "content": h["text"]})
    messages.append({"role": "user", "content": f"{marker}{example.script_text}"})

    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prefix_text, remainder = rendered.split(marker, 1)
    user_pos = remainder.find(example.script_text)
    if user_pos == -1:
        raise ValueError("Rendered template missing script_text")
    user_end = user_pos + len(example.script_text)
    prefix_full = prefix_text + remainder[:user_pos]
    suffix_text = remainder[user_end:]

    prefix_ids = list(tokenizer.encode(prefix_full, add_special_tokens=False))
    user_text_ids = list(tokenizer.encode(example.script_text, add_special_tokens=False))
    suffix_ids = list(tokenizer.encode(suffix_text, add_special_tokens=False))
    reply_ids = list(tokenizer.encode(example.target_reply, add_special_tokens=False))
    stop_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(stop_id, list):
        stop_id = int(stop_id[0]) if stop_id else None
    elif stop_id is not None:
        stop_id = int(stop_id)
    return prefix_ids, user_text_ids, suffix_ids, reply_ids, stop_id


def cosine_warmup_scale(
    step: int, total_steps: int, *, warmup_frac: float = 0.05, min_scale: float = 0.1
) -> float:
    if total_steps <= 1:
        return 1.0
    warmup = max(1, int(total_steps * warmup_frac))
    if step <= warmup:
        return float(step) / float(warmup)
    progress = min(1.0, max(0.0, float(step - warmup) / float(max(1, total_steps - warmup))))
    return float(min_scale + 0.5 * (1.0 - min_scale) * (1.0 + math.cos(math.pi * progress)))


class _ShuffledCycle:
    def __init__(self, items: list[PreparedSample], rng: np.random.Generator):
        self.items = list(items)
        self.rng = rng
        self._order: list[int] = []
        self._pos = 0

    def next(self) -> PreparedSample:
        if self._pos >= len(self._order):
            self._order = self.rng.permutation(len(self.items)).tolist()
            self._pos = 0
        sample = self.items[self._order[self._pos]]
        self._pos += 1
        return sample


def parse_upsample_spec(spec: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for token in spec.split(","):
        piece = token.strip()
        if not piece:
            continue
        delivery, raw_mult = piece.split(":", 1)
        mult = int(raw_mult.strip())
        if mult < 1:
            raise ValueError(f"Upsample factor must be >= 1 for {delivery}")
        counts[delivery.strip()] = mult
    return counts


def apply_delivery_upsampling(
    samples: list[PreparedSample], multipliers: dict[str, int]
) -> list[PreparedSample]:
    if not multipliers:
        return list(samples)
    expanded: list[PreparedSample] = []
    for sample in samples:
        mult = multipliers.get(sample.example.delivery, 1)
        expanded.extend([sample] * mult)
    return expanded


def build_pair_partner_map(samples: list[PreparedSample]) -> dict[str, PreparedSample]:
    by_pair: dict[str, list[PreparedSample]] = collections.defaultdict(list)
    for sample in samples:
        if sample.example.pair_id:
            by_pair[sample.example.pair_id].append(sample)
    partners: dict[str, PreparedSample] = {}
    for group in by_pair.values():
        if len(group) == 2:
            partners[group[0].example.example_id] = group[1]
            partners[group[1].example.example_id] = group[0]
    return partners


def augment_ticks(
    ticks: EncodedTickCacheItem | None,
    rng: np.random.Generator,
    *,
    noise_std: float = 0.0,
    tick_drop: float = 0.0,
    gain_jitter: float = 0.0,
) -> EncodedTickCacheItem | None:
    if ticks is None or ticks.noisy or (noise_std <= 0.0 and tick_drop <= 0.0 and gain_jitter <= 0.0):
        return ticks
    h = ticks.hidden.clone()
    e = ticks.energy.clone()
    s = ticks.snr.clone()
    num_ticks = h.size(0)
    if tick_drop > 0.0 and num_ticks > 4:
        keep_mask = rng.random(num_ticks) >= float(tick_drop)
        min_keep = max(4, num_ticks // 2)
        if int(keep_mask.sum()) < min_keep:
            keep_idx = np.sort(rng.choice(num_ticks, size=min_keep, replace=False))
        else:
            keep_idx = np.nonzero(keep_mask)[0]
        idx_t = torch.from_numpy(keep_idx).long()
        h = h.index_select(0, idx_t)
        e = e.index_select(0, idx_t)
        s = s.index_select(0, idx_t)
    if noise_std > 0.0:
        scale = h.std(dim=0, keepdim=True).clamp(min=0.05, max=2.0)
        eps = torch.from_numpy(rng.standard_normal(h.shape).astype(np.float32))
        h = h + float(noise_std) * scale * eps
    if gain_jitter > 0.0:
        g = float(math.exp(rng.uniform(-gain_jitter, gain_jitter)))
        e = e * g
        s = s + float(rng.uniform(-0.5 * gain_jitter, 0.5 * gain_jitter))
    return EncodedTickCacheItem(hidden=h, energy=e, snr=s, noisy=False)


def _with_ticks(sample: PreparedSample, ticks: EncodedTickCacheItem | None) -> PreparedSample:
    return PreparedSample(
        example=sample.example,
        prefix_ids=sample.prefix_ids,
        user_text_ids=sample.user_text_ids,
        suffix_ids=sample.suffix_ids,
        reply_ids=sample.reply_ids,
        stop_id=sample.stop_id,
        ticks=ticks,
    )


def _margin_loss_and_grad(diff: float, smooth_beta: float = 0.0) -> tuple[float, float]:
    if smooth_beta <= 0.0:
        return (diff, 1.0) if diff > 0.0 else (0.0, 0.0)
    x = float(smooth_beta) * float(diff)
    if x >= 0.0:
        ex = math.exp(-x)
        val = (x + math.log1p(ex)) / float(smooth_beta)
        grad = 1.0 / (1.0 + ex)
    else:
        ex = math.exp(x)
        val = math.log1p(ex) / float(smooth_beta)
        grad = ex / (1.0 + ex)
    return val, grad


def compute_bridge_lm_loss(
    lm_model: nn.Module,
    bridge: Qwen35AudioBridge,
    sample: PreparedSample,
    *,
    use_audio: bool = True,
    ratio_weight: float = 0.0,
    aux_head: nn.Module | None = None,
    aux_delivery_idx: int | None = None,
    aux_delivery_weight: float = 0.0,
    aux_label_smoothing: float = 0.0,
) -> tuple[Tensor, dict[str, float]]:
    embed_layer = lm_model.get_input_embeddings()
    device = embed_layer.weight.device
    embed_dtype = embed_layer.weight.dtype

    aux_loss = torch.zeros((), device=device, dtype=torch.float32)
    if use_audio and sample.ticks is not None:
        h = sample.ticks.hidden.unsqueeze(0).to(device=device, dtype=torch.float32)
        e = sample.ticks.energy.unsqueeze(0).to(device=device, dtype=torch.float32)
        s = sample.ticks.snr.unsqueeze(0).to(device=device, dtype=torch.float32)
        noisy_mask = torch.tensor([sample.ticks.noisy], device=device, dtype=torch.bool)
        soft_audio, valid_audio, chunk_out, _ = bridge.encode_chunks(
            h, energy=e, snr=s, noisy_mask=noisy_mask
        )
        num_audio = int(valid_audio[0].sum().item())
        ratio_loss = chunk_out.ratio_loss
        num_ticks = int(h.size(1))
        if (
            aux_head is not None
            and aux_delivery_idx is not None
            and aux_delivery_weight > 0.0
            and not sample.ticks.noisy
            and chunk_out.embeddings.size(1) > 0
        ):
            if bridge.cfg.append_summary_token:
                rep = bridge.projector.summary_hidden(chunk_out.embeddings, chunk_out.valid_chunks)
            else:
                ch = bridge.projector.chunk_hidden(chunk_out.embeddings)
                mask = chunk_out.valid_chunks.unsqueeze(-1).to(dtype=ch.dtype)
                rep = (ch * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
            logits = aux_head(rep)
            target = torch.tensor([aux_delivery_idx], device=device, dtype=torch.long)
            aux_loss = F.cross_entropy(logits, target, label_smoothing=float(aux_label_smoothing))
    else:
        soft_audio = torch.zeros((1, 0, bridge.cfg.llm_dim), device=device, dtype=embed_dtype)
        valid_audio = torch.zeros((1, 0), device=device, dtype=torch.bool)
        num_audio = 0
        ratio_loss = torch.zeros((), device=device, dtype=torch.float32)
        num_ticks = 0

    prompt_ids = build_audio_turn_token_ids(
        sample.prefix_ids,
        sample.user_text_ids,
        sample.suffix_ids,
        num_audio,
        audio_start_id=bridge.cfg.audio_start_id,
        audio_pad_id=bridge.cfg.audio_pad_id,
        audio_end_id=bridge.cfg.audio_end_id,
    )
    full_ids, label_ids = build_sft_example_ids(prompt_ids, sample.reply_ids, stop_token_id=sample.stop_id)
    input_ids = torch.tensor([full_ids], device=device, dtype=torch.long)
    labels = torch.tensor([label_ids], device=device, dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)

    text_embeds = embed_layer(input_ids)
    inputs_embeds = inject_soft_audio_embeddings(
        input_ids,
        text_embeds,
        soft_audio,
        valid_audio,
        audio_pad_id=bridge.cfg.audio_pad_id,
    )
    outputs = lm_model(inputs_embeds=inputs_embeds, attention_mask=attention_mask, labels=labels)
    ce_loss = outputs.loss
    total_loss = (
        ce_loss
        + float(ratio_weight) * ratio_loss.to(device=ce_loss.device, dtype=ce_loss.dtype)
        + float(aux_delivery_weight) * aux_loss.to(device=ce_loss.device, dtype=ce_loss.dtype)
    )
    dur_s = num_ticks * TICK_SECONDS
    metrics = {
        "ce_loss": float(ce_loss.detach().item()),
        "ratio_loss": float(ratio_loss.detach().item()),
        "aux_loss": float(aux_loss.detach().item()),
        "total_loss": float(total_loss.detach().item()),
        "num_audio_tokens": float(num_audio),
        "chunks_per_sec": float(num_audio / dur_s) if dur_s > 0 else 0.0,
    }
    return total_loss, metrics


def backward_paired_2x2_step(
    lm_model: nn.Module,
    bridge: Qwen35AudioBridge,
    sample_a: PreparedSample,
    sample_b: PreparedSample,
    *,
    grad_accum: int,
    ratio_weight: float,
    reply_contrast_weight: float,
    audio_swap_weight: float,
    contrast_margin: float,
    contrast_smooth_beta: float = 0.0,
    aux_head: nn.Module | None = None,
    delivery_to_idx: dict[str, int] | None = None,
    aux_delivery_weight: float = 0.0,
    aux_label_smoothing: float = 0.0,
) -> dict[str, float]:
    ab = PreparedSample(
        example=sample_a.example,
        prefix_ids=sample_a.prefix_ids,
        user_text_ids=sample_a.user_text_ids,
        suffix_ids=sample_a.suffix_ids,
        reply_ids=sample_b.reply_ids,
        stop_id=sample_a.stop_id,
        ticks=sample_a.ticks,
    )
    ba = PreparedSample(
        example=sample_b.example,
        prefix_ids=sample_b.prefix_ids,
        user_text_ids=sample_b.user_text_ids,
        suffix_ids=sample_b.suffix_ids,
        reply_ids=sample_a.reply_ids,
        stop_id=sample_b.stop_id,
        ticks=sample_b.ticks,
    )
    lm_was_train = lm_model.training
    bridge_was_train = bridge.training
    lm_model.eval()
    bridge.eval()
    with torch.no_grad():
        l_aa = compute_bridge_lm_loss(lm_model, bridge, sample_a, use_audio=True)[1]["ce_loss"]
        l_ab = compute_bridge_lm_loss(lm_model, bridge, ab, use_audio=True)[1]["ce_loss"]
        l_bb = compute_bridge_lm_loss(lm_model, bridge, sample_b, use_audio=True)[1]["ce_loss"]
        l_ba = compute_bridge_lm_loss(lm_model, bridge, ba, use_audio=True)[1]["ce_loss"]
    if lm_was_train:
        lm_model.train()
    if bridge_was_train:
        bridge.train()

    h_ra, g_ra = _margin_loss_and_grad(l_aa - l_ab + float(contrast_margin), contrast_smooth_beta)
    h_rb, g_rb = _margin_loss_and_grad(l_bb - l_ba + float(contrast_margin), contrast_smooth_beta)
    h_sa, g_sa = _margin_loss_and_grad(l_aa - l_ba + float(contrast_margin), contrast_smooth_beta)
    h_sb, g_sb = _margin_loss_and_grad(l_bb - l_ab + float(contrast_margin), contrast_smooth_beta)

    w_r = float(reply_contrast_weight)
    w_s = float(audio_swap_weight)
    c_aa = 1.0 + w_r * g_ra + w_s * g_sa
    c_bb = 1.0 + w_r * g_rb + w_s * g_sb
    c_ab = -(w_r * g_ra + w_s * g_sb)
    c_ba = -(w_r * g_rb + w_s * g_sa)
    inv_accum = 1.0 / float(max(1, grad_accum))

    idx_a = delivery_to_idx.get(sample_a.example.delivery) if delivery_to_idx is not None else None
    idx_b = delivery_to_idx.get(sample_b.example.delivery) if delivery_to_idx is not None else None

    loss_aa, m_aa = compute_bridge_lm_loss(
        lm_model,
        bridge,
        sample_a,
        use_audio=True,
        ratio_weight=ratio_weight / c_aa,
        aux_head=aux_head,
        aux_delivery_idx=idx_a,
        aux_delivery_weight=aux_delivery_weight / c_aa,
        aux_label_smoothing=aux_label_smoothing,
    )
    if loss_aa.requires_grad:
        (loss_aa * (c_aa * inv_accum)).backward()
    del loss_aa

    loss_bb, m_bb = compute_bridge_lm_loss(
        lm_model,
        bridge,
        sample_b,
        use_audio=True,
        ratio_weight=ratio_weight / c_bb,
        aux_head=aux_head,
        aux_delivery_idx=idx_b,
        aux_delivery_weight=aux_delivery_weight / c_bb,
        aux_label_smoothing=aux_label_smoothing,
    )
    if loss_bb.requires_grad:
        (loss_bb * (c_bb * inv_accum)).backward()
    del loss_bb

    if abs(c_ab) > 1e-4:
        loss_ab, _ = compute_bridge_lm_loss(lm_model, bridge, ab, use_audio=True, ratio_weight=0.0)
        if loss_ab.requires_grad:
            (loss_ab * (c_ab * inv_accum)).backward()
        del loss_ab

    if abs(c_ba) > 1e-4:
        loss_ba, _ = compute_bridge_lm_loss(lm_model, bridge, ba, use_audio=True, ratio_weight=0.0)
        if loss_ba.requires_grad:
            (loss_ba * (c_ba * inv_accum)).backward()
        del loss_ba

    return {
        "ce_loss": 0.5 * (m_aa["ce_loss"] + m_bb["ce_loss"]),
        "ratio_loss": 0.5 * (m_aa["ratio_loss"] + m_bb["ratio_loss"]),
        "aux_loss": 0.5 * (m_aa["aux_loss"] + m_bb["aux_loss"]),
        "contrast_loss": 0.5 * (h_ra + h_rb),
        "audio_swap_loss": 0.5 * (h_sa + h_sb),
        "total_loss": (
            0.5 * (m_aa["ce_loss"] + m_bb["ce_loss"]) + w_r * 0.5 * (h_ra + h_rb) + w_s * 0.5 * (h_sa + h_sb)
        ),
        "num_audio_tokens": 0.5 * (m_aa["num_audio_tokens"] + m_bb["num_audio_tokens"]),
        "chunks_per_sec": 0.5 * (m_aa["chunks_per_sec"] + m_bb["chunks_per_sec"]),
    }


def _load_qwen_model_and_tokenizer(model_id: str, quant: str):
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
        BitsAndBytesConfig,
    )

    has_native_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    compute_dtype = torch.bfloat16 if has_native_bf16 else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    kwargs: dict[str, Any] = {"device_map": "auto", "torch_dtype": compute_dtype}
    if quant == "4bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    except ValueError:
        model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
    model.config.use_cache = False
    return model, tokenizer


def load_preextracted_tick_cache(path: Path) -> tuple[int, dict[str, EncodedTickCacheItem]]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    width = int(payload["encoder_width"])
    entries: dict[str, EncodedTickCacheItem] = {}
    for key, val in payload["entries"].items():
        entries[str(key)] = EncodedTickCacheItem(
            hidden=val["hidden"].float(),
            energy=val["energy"].float(),
            snr=val["snr"].float(),
            noisy=False,
        )
    return width, entries


def _resolve_ticks_for_row(
    row: Phase6Example,
    *,
    use_audio: bool,
    tick_cache: dict[str, EncodedTickCacheItem],
    runtime: Any | None,
) -> EncodedTickCacheItem | None:
    if not (use_audio and row.needs_audio and row.audio_path):
        return None
    cached = tick_cache.get(row.audio_path)
    if cached is not None:
        return EncodedTickCacheItem(
            hidden=cached.hidden,
            energy=cached.energy,
            snr=cached.snr,
            noisy=(row.evidence == "noisy"),
        )
    if runtime is None:
        raise FileNotFoundError(
            f"Audio path missing from tick cache and no v6 checkpoint provided: {row.audio_path}"
        )
    wav = load_mono_16k(Path(row.audio_path))
    extracted = extract_v6_ticks(runtime, wav, noisy=False)
    tick_cache[row.audio_path] = extracted
    return EncodedTickCacheItem(
        hidden=extracted.hidden,
        energy=extracted.energy,
        snr=extracted.snr,
        noisy=(row.evidence == "noisy"),
    )


def _evaluate_split_3arm(
    lm_model: nn.Module,
    bridge: Qwen35AudioBridge,
    rows: list[Phase6Example],
    tokenizer: Any,
    *,
    use_audio: bool,
    tick_cache: dict[str, EncodedTickCacheItem],
    runtime: Any | None,
    seed: int,
    gen_pairs: int = 0,
    gen_out: Path | None = None,
) -> dict[str, Any]:
    from eval_qwen35_audio import (
        evaluate_pairwise_contrast_nll,
        generate_contrast_samples,
        make_timing_only_ticks,
        speaker_bootstrap_delta,
    )

    prepared: list[PreparedSample] = []
    for row in rows:
        prefix_ids, user_ids, suffix_ids, reply_ids, stop_id = render_qwen35_turn_parts(tokenizer, row)
        ticks = _resolve_ticks_for_row(row, use_audio=use_audio, tick_cache=tick_cache, runtime=runtime)
        prepared.append(PreparedSample(row, prefix_ids, user_ids, suffix_ids, reply_ids, stop_id, ticks))

    timing_prepared = [
        PreparedSample(
            p.example,
            p.prefix_ids,
            p.user_text_ids,
            p.suffix_ids,
            p.reply_ids,
            p.stop_id,
            make_timing_only_ticks(p.ticks),
        )
        for p in prepared
    ]

    shuffled_rows = make_random_shuffled_control(rows, seed=seed)
    shuffled_prepared = [
        PreparedSample(
            r,
            p.prefix_ids,
            p.user_text_ids,
            p.suffix_ids,
            p.reply_ids,
            p.stop_id,
            _resolve_ticks_for_row(r, use_audio=use_audio, tick_cache=tick_cache, runtime=runtime),
        )
        for r, p in zip(shuffled_rows, prepared, strict=True)
    ]

    res_text = evaluate_pairwise_contrast_nll(lm_model, bridge, prepared, use_audio=False)
    res_paired = evaluate_pairwise_contrast_nll(lm_model, bridge, prepared, use_audio=use_audio)
    res_timing = evaluate_pairwise_contrast_nll(lm_model, bridge, timing_prepared, use_audio=use_audio)
    res_shuf = evaluate_pairwise_contrast_nll(lm_model, bridge, shuffled_prepared, use_audio=use_audio)

    gen_summary: dict[str, Any] | None = None
    if gen_pairs > 0:
        generations = generate_contrast_samples(
            lm_model,
            bridge,
            prepared,
            timing_prepared,
            tokenizer,
            max_pairs=gen_pairs,
        )
        if gen_out is not None:
            gen_out.parent.mkdir(parents=True, exist_ok=True)
            gen_out.write_text(json.dumps(generations, indent=2))
        gen_summary = {
            "count": len(generations),
            "paired_patronizing_leaks": sum(1 for g in generations if g["paired_patronizing_leak"]),
            "text_patronizing_leaks": sum(1 for g in generations if g["text_patronizing_leak"]),
            "paired_differs_from_text": sum(
                1 for g in generations if g["paired_reply"] != g["text_only_reply"]
            ),
            "paired_differs_from_timing": sum(
                1 for g in generations if g["paired_reply"] != g["timing_only_reply"]
            ),
        }

    return {
        "n": res_paired["n"],
        "pairs": res_paired["pairs"],
        "speakers": res_paired["speakers"],
        "text_only_acc": res_text["accuracy"],
        "paired_acc": res_paired["accuracy"],
        "timing_only_acc": res_timing["accuracy"],
        "random_shuffled_acc": res_shuf["accuracy"],
        "text_only_pair_both_correct": res_text["pair_both_correct"],
        "paired_pair_both_correct": res_paired["pair_both_correct"],
        "timing_only_pair_both_correct": res_timing["pair_both_correct"],
        "random_shuffled_pair_both_correct": res_shuf["pair_both_correct"],
        "paired_mean_margin": res_paired["mean_margin"],
        "timing_only_mean_margin": res_timing["mean_margin"],
        "mean_chunks_per_sec": res_paired["mean_chunks_per_sec"],
        "paired_minus_text": speaker_bootstrap_delta(
            res_paired["speaker_list"], res_paired["hits"], res_text["hits"]
        ),
        "paired_minus_timing": speaker_bootstrap_delta(
            res_paired["speaker_list"], res_paired["hits"], res_timing["hits"]
        ),
        "paired_minus_shuffled": speaker_bootstrap_delta(
            res_paired["speaker_list"], res_paired["hits"], res_shuf["hits"]
        ),
        "paired_minus_timing_pair_both": speaker_bootstrap_delta(
            res_paired["pair_speaker_list"], res_paired["pair_hits"], res_timing["pair_hits"]
        ),
        "generation_summary": gen_summary,
    }


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    all_rows = load_manifest(args.manifest)
    val_summary = validate_phase6_manifest(
        all_rows,
        check_files=(not args.no_check_files) and (args.tick_cache is None),
        allow_single_split=args.allow_single_split,
    )
    train_rows = [r for r in all_rows if r.split == "train"]
    if args.arm == "random_shuffled":
        train_rows = make_random_shuffled_control(train_rows, seed=args.seed)
    use_audio = args.arm != "text_only"

    tick_cache: dict[str, EncodedTickCacheItem] = {}
    runtime = None
    if args.tick_cache is not None:
        encoder_width, tick_cache = load_preextracted_tick_cache(args.tick_cache)
    elif args.v6_checkpoint is not None:
        from adaptive_s2s.affect_runtime import AffectRuntime

        runtime = AffectRuntime.load(args.v6_checkpoint)
        encoder_width = int(runtime.model.cfg.width)
    else:
        raise ValueError("Provide either --tick-cache or --v6-checkpoint")

    lm_model, tokenizer = _load_qwen_model_and_tokenizer(args.model_id, args.quant)
    llm_dim = resolve_qwen35_hidden_size(lm_model)
    start_id, pad_id, end_id = resolve_audio_token_ids(tokenizer)

    bridge_cfg = BridgeConfig(
        encoder_width=encoder_width,
        llm_dim=llm_dim,
        projector_hidden=args.projector_hidden,
        projector_dropout=args.projector_dropout,
        standardize_input=args.standardize_input,
        append_summary_token=args.append_summary_token,
        chunker_kind=args.chunker,
        uniform_stride=args.stride,
        include_contour=args.chunk_contour,
        hnet_target_ratio=args.hnet_ratio,
        hnet_max_chunk_ticks=args.max_chunk_ticks,
        audio_start_id=start_id,
        audio_pad_id=pad_id,
        audio_end_id=end_id,
    )
    device = lm_model.get_input_embeddings().weight.device
    bridge = Qwen35AudioBridge(bridge_cfg).to(device=device)
    if args.init_hnet_checkpoint is not None:
        if args.chunker != "hnet":
            raise ValueError("--init-hnet-checkpoint requires --chunker hnet")
        hnet_payload = torch.load(args.init_hnet_checkpoint, map_location=str(device), weights_only=True)
        bridge.chunker.load_state_dict(hnet_payload["state_dict"], strict=True)
    loaded_mib = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
    print(
        json.dumps(
            {
                "event": "loaded",
                "model_id": args.model_id,
                "quant": args.quant,
                "embed_dtype": str(lm_model.get_input_embeddings().weight.dtype),
                "encoder_width": encoder_width,
                "llm_dim": llm_dim,
                "train_rows": len(train_rows),
                "peak_mib": round(loaded_mib, 1),
            }
        ),
        flush=True,
    )

    prepared: list[PreparedSample] = []
    for row in train_rows:
        prefix_ids, user_ids, suffix_ids, reply_ids, stop_id = render_qwen35_turn_parts(tokenizer, row)
        ticks = _resolve_ticks_for_row(row, use_audio=use_audio, tick_cache=tick_cache, runtime=runtime)
        prepared.append(PreparedSample(row, prefix_ids, user_ids, suffix_ids, reply_ids, stop_id, ticks))

    if use_audio and args.standardize_input:
        chunk_rows: list[Tensor] = []
        with torch.inference_mode():
            for sample in prepared:
                if sample.ticks is None or sample.ticks.noisy:
                    continue
                h = sample.ticks.hidden.unsqueeze(0).to(device=device, dtype=torch.float32)
                e = sample.ticks.energy.unsqueeze(0).to(device=device, dtype=torch.float32)
                s = sample.ticks.snr.unsqueeze(0).to(device=device, dtype=torch.float32)
                if hasattr(bridge.chunker, "pack"):
                    emb, mask = bridge.chunker.pack(h, energy=e, snr=s)
                else:
                    cout, _ = bridge.chunker(h, energy=e, snr=s, reconstruct=False)
                    emb, mask = cout.embeddings, cout.valid_chunks
                if bool(mask.any().item()):
                    chunk_rows.append(emb[mask].detach().cpu())
        if chunk_rows:
            bridge.projector.fit_stats(torch.cat(chunk_rows, dim=0))
            print(
                json.dumps(
                    {"event": "fitted_input_stats", "chunks": int(sum(r.size(0) for r in chunk_rows))}
                ),
                flush=True,
            )

    for p in lm_model.parameters():
        p.requires_grad_(False)

    ratio_weight = args.ratio_weight if args.chunker == "hnet" else 0.0
    history: list[dict[str, Any]] = []

    upsample_map = parse_upsample_spec(args.upsample_deliveries)
    balanced_prepared = apply_delivery_upsampling(prepared, upsample_map)
    stage1_pool = [s for s in balanced_prepared if s.ticks is not None]
    delivery_vocab = sorted(
        {s.example.delivery for s in prepared if s.ticks is not None and not s.ticks.noisy}
    )
    delivery_to_idx = {name: i for i, name in enumerate(delivery_vocab)}
    aux_head: nn.Linear | None = None
    if use_audio and args.aux_delivery_weight > 0.0 and len(delivery_vocab) >= 2:
        aux_head = nn.Linear(args.projector_hidden, len(delivery_vocab)).to(device=device)

    if use_audio and args.stage1_steps > 0 and stage1_pool:
        stage1_groups: list[dict[str, Any]] = [
            {"params": list(bridge.projector.parameters()), "lr": args.projector_lr}
        ]
        if aux_head is not None:
            stage1_groups.append({"params": list(aux_head.parameters()), "lr": args.projector_lr})
        chunker_params1 = [p for p in bridge.chunker.parameters() if p.requires_grad]
        if chunker_params1:
            stage1_groups.append({"params": chunker_params1, "lr": args.router_lr})
        opt1 = torch.optim.AdamW(stage1_groups, weight_decay=args.weight_decay)
        base_lrs1 = [float(g["lr"]) for g in opt1.param_groups]
        cycle1 = _ShuffledCycle(stage1_pool, rng)
        bridge.train()
        if aux_head is not None:
            aux_head.train()
        opt1.zero_grad()
        started = time.perf_counter()
        for step in range(1, args.stage1_steps + 1):
            raw_sample = cycle1.next()
            aug_ticks = augment_ticks(
                raw_sample.ticks,
                rng,
                noise_std=args.audio_noise_std,
                tick_drop=args.tick_drop_prob,
                gain_jitter=args.gain_jitter,
            )
            sample = _with_ticks(raw_sample, aug_ticks)
            loss, m = compute_bridge_lm_loss(
                lm_model,
                bridge,
                sample,
                use_audio=True,
                ratio_weight=ratio_weight,
                aux_head=aux_head,
                aux_delivery_idx=delivery_to_idx.get(sample.example.delivery),
                aux_delivery_weight=args.aux_delivery_weight,
                aux_label_smoothing=args.aux_label_smoothing,
            )
            if loss.requires_grad:
                (loss / args.grad_accum).backward()
            if step % args.grad_accum == 0 or step == args.stage1_steps:
                scale = cosine_warmup_scale(step, args.stage1_steps)
                for group, base_lr in zip(opt1.param_groups, base_lrs1, strict=True):
                    group["lr"] = base_lr * scale
                stage1_trainable = [p for group in stage1_groups for p in group["params"]]
                torch.nn.utils.clip_grad_norm_(stage1_trainable, 1.0)
                opt1.step()
                opt1.zero_grad()
            if step % args.log_every == 0 or step == args.stage1_steps:
                peak_mib = (
                    torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
                )
                rec = {
                    "stage": 1,
                    "step": step,
                    **m,
                    "sec": round(time.perf_counter() - started, 2),
                    "peak_mib": round(peak_mib, 1),
                }
                history.append(rec)
                print(json.dumps(rec), flush=True)

    lora_targets = resolve_qwen35_lora_targets(lm_model)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if args.stage2_steps > 0:
        from peft import LoraConfig, get_peft_model

        if args.quant == "4bit":
            for param in lm_model.parameters():
                param.requires_grad = False
                if param.ndim == 1 and param.dtype in (torch.float16, torch.bfloat16):
                    param.data = param.data.to(torch.float32)
            if hasattr(lm_model, "gradient_checkpointing_enable"):
                lm_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if hasattr(lm_model, "enable_input_require_grads"):
                lm_model.enable_input_require_grads()
        lora_cfg = LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=lora_targets,
            bias="none",
            task_type="CAUSAL_LM",
        )
        lm_model = get_peft_model(lm_model, lora_cfg)
        param_groups: list[dict[str, Any]] = [
            {"params": [p for p in lm_model.parameters() if p.requires_grad], "lr": args.lora_lr}
        ]
        if use_audio:
            stage2_proj_lr = (
                float(args.stage2_projector_lr)
                if args.stage2_projector_lr is not None
                else args.projector_lr * 0.5
            )
            param_groups.append({"params": list(bridge.projector.parameters()), "lr": stage2_proj_lr})
            if aux_head is not None:
                param_groups.append({"params": list(aux_head.parameters()), "lr": stage2_proj_lr})
            chunker_params = [p for p in bridge.chunker.parameters() if p.requires_grad]
            if chunker_params:
                param_groups.append({"params": chunker_params, "lr": args.router_lr})
        if args.quant == "4bit" and torch.cuda.is_available():
            import bitsandbytes as bnb

            opt2: torch.optim.Optimizer = bnb.optim.PagedAdamW8bit(
                param_groups, weight_decay=args.weight_decay
            )
        else:
            opt2 = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
        base_lrs2 = [float(g["lr"]) for g in opt2.param_groups]
        partners = build_pair_partner_map(prepared)
        if args.paired_contrast:
            seen_pairs: set[str] = set()
            stage2_items: list[PreparedSample] = []
            for s in prepared:
                pid = s.example.pair_id
                if pid and s.example.example_id in partners:
                    if pid in seen_pairs:
                        continue
                    seen_pairs.add(pid)
                    p = partners[s.example.example_id]
                    mult = max(
                        upsample_map.get(s.example.delivery, 1),
                        upsample_map.get(p.example.delivery, 1),
                    )
                    stage2_items.extend([s] * mult)
                else:
                    mult = upsample_map.get(s.example.delivery, 1)
                    stage2_items.extend([s] * mult)
            cycle2 = _ShuffledCycle(stage2_items, rng)
        else:
            cycle2 = _ShuffledCycle(balanced_prepared, rng)
        val_prepared: list[PreparedSample] = []
        if args.val_every > 0:
            for vrow in all_rows:
                if vrow.split == "val":
                    vp, vu, vs, vr, vst = render_qwen35_turn_parts(tokenizer, vrow)
                    vt = _resolve_ticks_for_row(
                        vrow, use_audio=use_audio, tick_cache=tick_cache, runtime=runtime
                    )
                    val_prepared.append(PreparedSample(vrow, vp, vu, vs, vr, vst, vt))
        val_history: list[dict[str, Any]] = []
        best_val_score: float | None = None
        best_val_step: int | None = None
        best_bridge_state: dict[str, Tensor] | None = None
        best_lora_state: dict[str, Tensor] | None = None
        lm_model.train()
        bridge.train()
        if aux_head is not None:
            aux_head.train()
        opt2.zero_grad()
        started = time.perf_counter()
        step = 0
        accum_count = 0
        while step < args.stage2_steps:
            prev_step = step
            raw_sample = cycle2.next()
            partner = partners.get(raw_sample.example.example_id)
            if (
                args.paired_contrast
                and use_audio
                and partner is not None
                and raw_sample.ticks is not None
                and partner.ticks is not None
            ):
                sample_a = _with_ticks(
                    raw_sample,
                    augment_ticks(
                        raw_sample.ticks,
                        rng,
                        noise_std=args.audio_noise_std,
                        tick_drop=args.tick_drop_prob,
                        gain_jitter=args.gain_jitter,
                    ),
                )
                sample_b = _with_ticks(
                    partner,
                    augment_ticks(
                        partner.ticks,
                        rng,
                        noise_std=args.audio_noise_std,
                        tick_drop=args.tick_drop_prob,
                        gain_jitter=args.gain_jitter,
                    ),
                )
                m = backward_paired_2x2_step(
                    lm_model,
                    bridge,
                    sample_a,
                    sample_b,
                    grad_accum=args.grad_accum,
                    ratio_weight=ratio_weight,
                    reply_contrast_weight=args.contrast_weight,
                    audio_swap_weight=args.audio_swap_weight,
                    contrast_margin=args.contrast_margin,
                    contrast_smooth_beta=args.contrast_smooth_beta,
                    aux_head=aux_head,
                    delivery_to_idx=delivery_to_idx,
                    aux_delivery_weight=args.aux_delivery_weight,
                    aux_label_smoothing=args.aux_label_smoothing,
                )
                step = min(args.stage2_steps, step + 2)
                accum_count += 2
            else:
                sample = _with_ticks(
                    raw_sample,
                    augment_ticks(
                        raw_sample.ticks,
                        rng,
                        noise_std=args.audio_noise_std,
                        tick_drop=args.tick_drop_prob,
                        gain_jitter=args.gain_jitter,
                    ),
                )
                loss, m = compute_bridge_lm_loss(
                    lm_model,
                    bridge,
                    sample,
                    use_audio=use_audio,
                    ratio_weight=ratio_weight,
                    aux_head=aux_head,
                    aux_delivery_idx=delivery_to_idx.get(sample.example.delivery),
                    aux_delivery_weight=args.aux_delivery_weight,
                    aux_label_smoothing=args.aux_label_smoothing,
                )
                contrast_val = 0.0
                if (
                    use_audio
                    and args.contrast_weight > 0.0
                    and partner is not None
                    and sample.ticks is not None
                ):
                    alt = PreparedSample(
                        example=sample.example,
                        prefix_ids=sample.prefix_ids,
                        user_text_ids=sample.user_text_ids,
                        suffix_ids=sample.suffix_ids,
                        reply_ids=partner.reply_ids,
                        stop_id=sample.stop_id,
                        ticks=sample.ticks,
                    )
                    alt_loss, _ = compute_bridge_lm_loss(
                        lm_model, bridge, alt, use_audio=True, ratio_weight=0.0
                    )
                    hinge = F.relu(loss - alt_loss + float(args.contrast_margin))
                    contrast_val = float(hinge.detach().item())
                    if contrast_val > 0.0:
                        loss = loss + float(args.contrast_weight) * hinge
                    else:
                        del alt_loss, hinge
                m["contrast_loss"] = contrast_val
                if loss.requires_grad:
                    (loss / args.grad_accum).backward()
                step += 1
                accum_count += 1
            if accum_count >= args.grad_accum or step >= args.stage2_steps:
                scale = cosine_warmup_scale(step, args.stage2_steps)
                for group, base_lr in zip(opt2.param_groups, base_lrs2, strict=True):
                    group["lr"] = base_lr * scale
                trainable_params = [p for group in param_groups for p in group["params"]]
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt2.step()
                opt2.zero_grad()
                accum_count = 0
            if (prev_step // args.log_every) < (step // args.log_every) or step >= args.stage2_steps:
                peak_mib = (
                    torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
                )
                rec = {
                    "stage": 2,
                    "step": step,
                    **m,
                    "sec": round(time.perf_counter() - started, 2),
                    "peak_mib": round(peak_mib, 1),
                }
                history.append(rec)
                print(json.dumps(rec), flush=True)
            if (
                args.val_every > 0
                and val_prepared
                and ((prev_step // args.val_every) < (step // args.val_every) or step >= args.stage2_steps)
            ):
                from eval_qwen35_audio import evaluate_pairwise_contrast_nll

                lm_model.eval()
                bridge.eval()
                val_res = evaluate_pairwise_contrast_nll(lm_model, bridge, val_prepared, use_audio=use_audio)
                val_score = (
                    float(val_res["pair_both_correct"])
                    + 0.5 * float(val_res["accuracy"])
                    + 0.2 * min(float(val_res["mean_margin"]), 1.0)
                )
                eligible = step >= int(args.val_min_step) or step >= args.stage2_steps
                is_best = eligible and (best_val_score is None or val_score > best_val_score)
                if is_best:
                    best_val_score = val_score
                    best_val_step = step
                    best_bridge_state = {k: v.detach().cpu().clone() for k, v in bridge.state_dict().items()}
                    best_lora_state = {
                        k: v.detach().cpu().clone() for k, v in lm_model.named_parameters() if v.requires_grad
                    }
                vrec = {
                    "stage": 2,
                    "event": "val",
                    "step": step,
                    "val_acc": float(val_res["accuracy"]),
                    "val_pair_both": float(val_res["pair_both_correct"]),
                    "val_margin": float(val_res["mean_margin"]),
                    "is_best": is_best,
                }
                val_history.append(vrec)
                print(json.dumps(vrec), flush=True)
                lm_model.train()
                bridge.train()

        if best_bridge_state is not None and best_lora_state is not None:
            bridge.load_state_dict(
                {k: v.to(device=device) for k, v in best_bridge_state.items()}, strict=True
            )
            with torch.no_grad():
                for name, param in lm_model.named_parameters():
                    if name in best_lora_state:
                        param.copy_(best_lora_state[name].to(device=param.device, dtype=param.dtype))
            print(json.dumps({"event": "restored_best_val", "best_val_step": best_val_step}), flush=True)
    else:
        val_history = []
        best_val_step = None

    args.out.mkdir(parents=True, exist_ok=True)
    bridge.save(args.out / "bridge.pt")
    if args.stage2_steps > 0:
        lm_model.save_pretrained(args.out / "lora")

    inline_eval: dict[str, Any] | None = None
    extra_eval: dict[str, Any] | None = None
    if getattr(args, "eval_after", False):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        lm_model.eval()
        bridge.eval()
        eval_split = args.eval_split
        eval_rows = [r for r in all_rows if r.split == eval_split]
        if not eval_rows:
            eval_rows = train_rows
        inline_eval = _evaluate_split_3arm(
            lm_model,
            bridge,
            eval_rows,
            tokenizer,
            use_audio=use_audio,
            tick_cache=tick_cache,
            runtime=runtime,
            seed=args.seed + 1,
            gen_pairs=args.gen_pairs,
            gen_out=args.out / "test_generations.json",
        )
        inline_eval["split"] = eval_split
        print(json.dumps({"inline_eval": inline_eval}, indent=2), flush=True)
        if args.extra_eval_manifest is not None:
            extra_rows = load_manifest(args.extra_eval_manifest)
            extra_eval = _evaluate_split_3arm(
                lm_model,
                bridge,
                extra_rows,
                tokenizer,
                use_audio=use_audio,
                tick_cache=tick_cache,
                runtime=runtime,
                seed=args.seed + 2,
                gen_pairs=args.gen_pairs,
                gen_out=args.out / "extra_generations.json",
            )
            extra_eval["manifest"] = str(args.extra_eval_manifest)
            print(json.dumps({"extra_eval": extra_eval}, indent=2), flush=True)

    result = {
        "model_id": args.model_id,
        "arm": args.arm,
        "chunker": args.chunker,
        "quant": args.quant,
        "encoder_width": encoder_width,
        "llm_dim": llm_dim,
        "lora_targets": lora_targets,
        "manifest_summary": val_summary,
        "inline_eval": inline_eval,
        "extra_eval": extra_eval,
        "best_val_step": best_val_step,
        "val_history": val_history,
        "history": history,
    }
    (args.out / "train_metrics.json").write_text(json.dumps(result, indent=2))
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--v6-checkpoint", type=Path, default=None)
    p.add_argument("--tick-cache", type=Path, default=None)
    p.add_argument("--extra-eval-manifest", type=Path, default=None)
    p.add_argument("--eval-split", choices=("train", "val", "test"), default="test")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arm", choices=("paired", "text_only", "random_shuffled"), default="paired")
    p.add_argument("--chunker", choices=("uniform", "hnet"), default="uniform")
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--chunk-contour", action="store_true")
    p.add_argument("--hnet-ratio", type=float, default=4.0)
    p.add_argument("--max-chunk-ticks", type=int, default=12)
    p.add_argument("--ratio-weight", type=float, default=0.05)
    p.add_argument("--init-hnet-checkpoint", type=Path, default=None)
    p.add_argument("--model-id", default=QWEN35_MODEL_ID)
    p.add_argument("--quant", choices=("4bit", "bf16"), default="4bit")
    p.add_argument("--projector-hidden", type=int, default=1024)
    p.add_argument("--projector-dropout", type=float, default=0.0)
    p.add_argument("--standardize-input", action="store_true")
    p.add_argument("--append-summary-token", action="store_true")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--stage1-steps", type=int, default=100)
    p.add_argument("--stage2-steps", type=int, default=200)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--projector-lr", type=float, default=1e-3)
    p.add_argument("--stage2-projector-lr", type=float, default=None)
    p.add_argument("--router-lr", type=float, default=2e-4)
    p.add_argument("--lora-lr", type=float, default=5e-5)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--val-every", type=int, default=0)
    p.add_argument("--val-min-step", type=int, default=0)
    p.add_argument("--contrast-weight", type=float, default=0.0)
    p.add_argument("--contrast-margin", type=float, default=0.4)
    p.add_argument("--contrast-smooth-beta", type=float, default=0.0)
    p.add_argument("--paired-contrast", action="store_true")
    p.add_argument("--audio-swap-weight", type=float, default=0.0)
    p.add_argument("--aux-delivery-weight", type=float, default=0.0)
    p.add_argument("--aux-label-smoothing", type=float, default=0.0)
    p.add_argument("--audio-noise-std", type=float, default=0.0)
    p.add_argument("--tick-drop-prob", type=float, default=0.0)
    p.add_argument("--gain-jitter", type=float, default=0.0)
    p.add_argument("--upsample-deliveries", default="")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-check-files", action="store_true")
    p.add_argument("--allow-single-split", action="store_true")
    p.add_argument("--eval-after", action="store_true")
    p.add_argument("--gen-pairs", type=int, default=0)
    return p


if __name__ == "__main__":
    run_training(build_arg_parser().parse_args())
