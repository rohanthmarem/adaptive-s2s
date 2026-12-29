from __future__ import annotations

import hashlib
from dataclasses import dataclass

from scripts import decode_d18_shadow_contract as contract
from scripts.decode_d18_capture import TICK, pcm_digest
from scripts.decode_d18_pilot_guard import require


def signature(value, dtype, shape):
    require(str(value.dtype) == dtype and tuple(value.shape) == shape, "projection_layout")
    sha = hashlib.sha256(value.tobytes()).hexdigest()
    return contract.digest((dtype, shape, sha))


@dataclass(frozen=True, slots=True)
class Identity:
    tokenizer: str
    template: str
    stops: tuple[int, ...]
    limit: int
    checkpoint: str
    width: int

    def bind(self, request, wave, *, prompt, slots, embedding, offset, mask, end, clock):
        capture = request.capture
        n = capture.slots
        require(capture.pcm_sha256 == pcm_digest(wave) and len(wave) == capture.wave_samples, "projection_wave")
        require(len(prompt.shape) == 2 and prompt.shape[0] == 1, "prompt")
        length = prompt.shape[1]
        require(0 < offset < offset + n < length, "span")
        identities = {
            "ignored_pcm_tail": pcm_digest(wave[capture.full_ticks * TICK:]),
            "float32_slot": signature(slots, "float32", (1, n, 772)),
            "slot_end": signature(end, "float32", (1, n)),
            "slot_mask": signature(mask, "bool", (1, n)),
            "float16_embedding": signature(embedding, "float16", (1, n, self.width)),
            "prompt_ids": signature(prompt, "int64", (1, length)),
            "slot_clock": signature(clock, "float32", (1, n, 2)),
        }
        constants = {
            "previous_assistant": None,
            "attention_mask": [1] * length,
            "rotary_offset": list(range(length)),
            "adapter": ("ordered", self.checkpoint),
            "stops": self.stops,
            "tokenizer": self.tokenizer,
            "template": self.template,
            "checkpoint": self.checkpoint,
            "embedding_offset": offset,
            "limit": self.limit,
            "bridge_mode": "audio",
        }
        for key, tensor in (("slot", slots), ("embedding", embedding), ("prompt", prompt)):
            constants[key + "_shape"] = tuple(tensor.shape)
            constants[key + "_dtype"] = str(tensor.dtype)
        return contract.Projection.bind(
            request, identities | {key: contract.digest(value) for key, value in constants.items()}
        )


class Projector:
    def __init__(self, plan):
        from inkling_duplex.turn_encoder import TurnEncoder
        from scripts import v6_reply_stream as stream

        self.stream = stream
        stamp = stream.verified()
        self.render, vocab, stops = stream.language(stamp)
        self.weights = stream.checkpoint("ordered")
        require(self.weights.digest == plan["reference_checkpoint_sha256"], "bridge")
        require(stream.PLAN["models"]["ordered"]["job"] == plan["reference_job"], "job")
        require(self.weights.width + 4 == plan["slot_width"] == 772, "width")
        self.source = TurnEncoder(stream.encoder("ordered", stamp))
        self.identity = Identity(
            contract.digest(stamp["tokenizer"]),
            contract.digest((vocab.chat_template, stream.reply.SYSTEM, stream.reply.PLAN["frozen"])),
            tuple(stops), stream.reply.PLAN["decoding"]["max_new_tokens"], self.weights.digest,
            self.weights.bridge.cfg.embedding,
        )

    def __call__(self, request, wave, output):
        import torch

        from inkling_duplex.apple_generation import audio_span

        try:
            with torch.inference_mode():
                self.stream.reply.validate_wave(wave)
                self.stream.reply.plain(request.transcript)
                values = self.stream.slots(output.bridge_ticks(), len(wave), self.weights.width)
                ids, features = self.stream.reply.prepare(
                    self.render, request.transcript, None, self.weights.bridge, values, "audio"
                )
                offset, embedding = audio_span(ids, self.identity.width, **features)
                slots = values.numpy()
                return self.identity.bind(
                    request, wave, prompt=ids.numpy(), slots=slots, embedding=embedding, offset=offset,
                    mask=slots[..., -3] > 0, end=slots[..., -4], clock=slots[..., -4:-2],
                )
        except self.stream.reply.InvalidTurn:
            return None
