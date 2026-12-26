from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from .qwen_audio_bridge import (
    Qwen35AudioBridge,
    build_audio_turn_token_ids,
    inject_soft_audio_embeddings,
    resolve_audio_token_ids,
)


def render_audio_prompt(
    tokenizer: Any,
    *,
    system_prompt: str,
    history: Sequence[Any],
    user_text: str,
    num_audio_tokens: int,
    audio_ids: tuple[int, int, int] | None = None,
) -> list[int]:
    marker = "__PHASE6_AUDIO_SLOT__"
    reserved = (
        marker,
        "<|audio_pad|>",
        "<|audio_start|>",
        "<|audio_end|>",
        "<|im_start|>",
        "<|im_end|>",
    )
    messages = [{"role": "system", "content": system_prompt}]
    for turn in history:
        role = turn["role"] if isinstance(turn, dict) else turn.role
        text = turn["text"] if isinstance(turn, dict) else turn.text
        if role not in ("assistant", "user"):
            raise ValueError("Invalid audio history role")
        messages.append({"role": role, "content": text})
    messages.append({"role": "user", "content": user_text})
    if any(tag in msg["content"] for tag in reserved for msg in messages):
        raise ValueError("Reserved marker in audio conversation")
    if num_audio_tokens:
        messages[-1]["content"] = marker + user_text
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if not num_audio_tokens:
        return list(tokenizer.encode(rendered, add_special_tokens=False))
    if rendered.count(marker) != 1:
        raise ValueError("Audio slot missing from chat template")
    prefix, suffix = rendered.split(marker)
    start, pad, end = (
        audio_ids if audio_ids is not None else resolve_audio_token_ids(tokenizer)
    )
    return build_audio_turn_token_ids(
        list(tokenizer.encode(prefix, add_special_tokens=False)),
        [],
        list(tokenizer.encode(suffix, add_special_tokens=False)),
        num_audio_tokens,
        audio_start_id=start,
        audio_pad_id=pad,
        audio_end_id=end,
    )


@dataclass
class BufferedReplyResult:
    text: str
    num_audio_tokens: int
    buffered_samples: int
    noisy: bool


class EndpointBufferedQwenAudio:
    def __init__(
        self,
        lm_model: nn.Module,
        tokenizer: Any,
        bridge: Qwen35AudioBridge,
        tick_extractor: Callable[[np.ndarray], tuple[Tensor, Tensor, Tensor]]
        | None = None,
        *,
        system_prompt: str,
        max_new_tokens: int = 96,
        temperature: float = 0.0,
    ):
        self.lm_model = lm_model
        self.tokenizer = tokenizer
        self.bridge = bridge
        self.audio_ids = resolve_audio_token_ids(tokenizer)
        cfg = bridge.cfg
        if self.audio_ids != (cfg.audio_start_id, cfg.audio_pad_id, cfg.audio_end_id):
            raise ValueError("Bridge and tokenizer disagree on audio tokens")
        weight = lm_model.get_input_embeddings().weight
        if weight.size(1) != cfg.llm_dim or max(self.audio_ids) >= weight.size(0):
            raise ValueError("Invalid audio projection for this model")
        self.tick_extractor = tick_extractor
        self.system_prompt = system_prompt
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)
        self._buffer: list[np.ndarray] = []

    def push_audio(self, pcm16k: np.ndarray) -> None:
        if len(pcm16k):
            self._buffer.append(np.asarray(pcm16k, dtype=np.float32).copy())

    def reset_buffer(self) -> None:
        self._buffer.clear()

    def _consume_buffer(self) -> np.ndarray:
        if not self._buffer:
            return np.zeros(0, dtype=np.float32)
        combined = np.concatenate(self._buffer)
        self._buffer.clear()
        return combined

    @torch.inference_mode()
    def finalize_turn(
        self,
        history: Sequence[Any],
        user_text: str,
        *,
        noisy: bool = False,
        use_audio: bool = True,
        stream=None,
    ) -> BufferedReplyResult:
        audio = self._consume_buffer()
        embed_layer = self.lm_model.get_input_embeddings()
        device = embed_layer.weight.device
        dtype = embed_layer.weight.dtype

        if (
            use_audio
            and len(audio)
            and (stream is None or len(audio) >= stream.tick_samples)
        ):
            if stream is not None:
                h, e, s = stream.complete(audio).bridge_ticks()
            elif self.tick_extractor is not None:
                h, e, s = self.tick_extractor(audio)
            else:
                raise ValueError("An affect stream or tick extractor is required")
            reference = self.bridge.projector.fc1.weight
            soft, valid, _, _ = self.bridge.encode_chunks(
                h.unsqueeze(0).to(reference),
                energy=e.unsqueeze(0).to(reference),
                snr=s.unsqueeze(0).to(reference),
                noisy_mask=torch.tensor(
                    [noisy], device=reference.device, dtype=torch.bool
                ),
            )
            num_audio = int(valid[0].sum().item())
        else:
            soft = torch.zeros(
                (1, 0, self.bridge.cfg.llm_dim), device=device, dtype=dtype
            )
            valid = torch.zeros((1, 0), device=device, dtype=torch.bool)
            num_audio = 0

        prompt_ids = render_audio_prompt(
            self.tokenizer,
            system_prompt=self.system_prompt,
            history=history,
            user_text=user_text,
            num_audio_tokens=num_audio,
            audio_ids=self.audio_ids,
        )
        input_ids = torch.tensor([prompt_ids], device=device, dtype=torch.long)
        text_embeds = embed_layer(input_ids)
        inputs_embeds = inject_soft_audio_embeddings(
            input_ids,
            text_embeds,
            soft,
            valid,
            audio_pad_id=self.bridge.cfg.audio_pad_id,
        )
        gen_kwargs: dict[str, Any] = {
            "inputs_embeds": inputs_embeds,
            "attention_mask": torch.ones_like(input_ids),
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.temperature > 0.0,
        }
        if self.temperature > 0.0:
            gen_kwargs["temperature"] = self.temperature
        generated = self.lm_model.generate(**gen_kwargs)
        new_tokens = generated[0].tolist()
        if (
            len(new_tokens) >= len(prompt_ids)
            and new_tokens[: len(prompt_ids)] == prompt_ids
        ):
            new_tokens = new_tokens[len(prompt_ids) :]
        reply_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return BufferedReplyResult(
            text=reply_text,
            num_audio_tokens=num_audio,
            buffered_samples=len(audio),
            noisy=noisy,
        )
