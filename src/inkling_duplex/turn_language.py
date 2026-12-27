import numpy as np
import torch

from adaptive_s2s.turn_codes import TurnCodec

from .qwen_audio_runtime import render_audio_prompt
from .utterance_bridge import UtteranceBridge


class TurnPrefix:
    def __init__(self, codec: TurnCodec, bridge: UtteranceBridge):
        vocab = codec.table
        groups = vocab.permutation.reshape(codec.blocks, -1)
        vectors = vocab.vectors * vocab.scale[groups][:, None] + vocab.mean[groups][:, None]
        if (
            bridge.cfg.slots != codec.slots
            or bridge.cfg.width != len(vocab.mean)
            or not np.array_equal(bridge.groups.detach().cpu().numpy(), groups)
            or not np.array_equal(bridge.vectors.detach().cpu().numpy(), vectors)
        ):
            raise ValueError("Incompatible acoustic vocabulary and projection")
        self.codec = codec
        self.bridge = bridge.eval().requires_grad_(False)

    def inputs(self, packet: bytes, control: str):
        if control not in ("audio", "zero", "text"):
            raise ValueError("Unknown acoustic control")
        values = self.codec.unpack(packet)
        if control == "text":
            return {"bridge": None, "slots": None, "zero": False}
        return {
            "bridge": self.bridge,
            "slots": torch.as_tensor(values[None], device=self.bridge.vectors.device),
            "zero": control == "zero",
        }


class PromptOverflow(ValueError):
    pass


def reply_tokens(tokenizer, system, text, audio_ids, count, limit):
    if not text.strip() or len(text) > 16 * limit:
        raise ValueError("Empty or oversized transcript")
    raw = tokenizer.encode(text, add_special_tokens=False)
    if not raw or set(raw).intersection(tokenizer.all_special_ids):
        raise ValueError("Expected transcript without control tokens")
    prompt = render_audio_prompt(
        tokenizer,
        system_prompt=system,
        history=[],
        user_text=text,
        num_audio_tokens=count,
        audio_ids=audio_ids,
    )
    if len(prompt) > limit:
        raise PromptOverflow("Transcript exceeds prompt capacity")
    if prompt.count(audio_ids[1]) != count:
        raise ValueError("Unexpected prefix length")
    return torch.tensor([prompt], dtype=torch.long)
