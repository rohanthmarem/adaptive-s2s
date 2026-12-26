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
        tick_extractor: Callable[[np.ndarray], tuple[Tensor, Tensor, Tensor]],
        *,
        system_prompt: str,
        max_new_tokens: int = 96,
        temperature: float = 0.0,
    ):
        self.lm_model = lm_model
        self.tokenizer = tokenizer
        self.bridge = bridge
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

    def _render_parts(self, history: Sequence[Any], user_text: str) -> tuple[list[int], list[int], list[int]]:
        marker = "__PHASE6_AUDIO_SLOT__"
        messages = [{"role": "system", "content": self.system_prompt}]
        for turn in history:
            role = turn["role"] if isinstance(turn, dict) else turn.role
            text = turn["text"] if isinstance(turn, dict) else turn.text
            messages.append({"role": role, "content": text})
        messages.append({"role": "user", "content": f"{marker}{user_text}"})
        rendered = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prefix_text, remainder = rendered.split(marker, 1)
        pos = remainder.find(user_text)
        if pos == -1:
            raise ValueError("Chat template missing user_text")
        prefix_ids = list(self.tokenizer.encode(prefix_text + remainder[:pos], add_special_tokens=False))
        user_ids = list(self.tokenizer.encode(user_text, add_special_tokens=False))
        suffix_ids = list(self.tokenizer.encode(remainder[pos + len(user_text) :], add_special_tokens=False))
        return prefix_ids, user_ids, suffix_ids

    @torch.inference_mode()
    def finalize_turn(
        self,
        history: Sequence[Any],
        user_text: str,
        *,
        noisy: bool = False,
        use_audio: bool = True,
    ) -> BufferedReplyResult:
        audio = self._consume_buffer()
        embed_layer = self.lm_model.get_input_embeddings()
        device = embed_layer.weight.device
        dtype = embed_layer.weight.dtype

        if use_audio and len(audio) > 0:
            h, e, s = self.tick_extractor(audio)
            soft, valid, _, _ = self.bridge.encode_chunks(
                h.unsqueeze(0).to(device=device, dtype=torch.float32),
                energy=e.unsqueeze(0).to(device=device, dtype=torch.float32),
                snr=s.unsqueeze(0).to(device=device, dtype=torch.float32),
                noisy_mask=torch.tensor([noisy], device=device, dtype=torch.bool),
            )
            num_audio = int(valid[0].sum().item())
        else:
            soft = torch.zeros((1, 0, self.bridge.cfg.llm_dim), device=device, dtype=dtype)
            valid = torch.zeros((1, 0), device=device, dtype=torch.bool)
            num_audio = 0

        prefix_ids, user_ids, suffix_ids = self._render_parts(history, user_text)
        prompt_ids = build_audio_turn_token_ids(
            prefix_ids,
            user_ids,
            suffix_ids,
            num_audio,
            audio_start_id=self.bridge.cfg.audio_start_id,
            audio_pad_id=self.bridge.cfg.audio_pad_id,
            audio_end_id=self.bridge.cfg.audio_end_id,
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
        if len(new_tokens) >= len(prompt_ids) and new_tokens[: len(prompt_ids)] == prompt_ids:
            new_tokens = new_tokens[len(prompt_ids) :]
        reply_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return BufferedReplyResult(
            text=reply_text,
            num_audio_tokens=num_audio,
            buffered_samples=len(audio),
            noisy=noisy,
        )
