import time
from dataclasses import asdict

import numpy as np

TARGETS = {"adaptive": "harm_per_hour", "adaptive-fast": "delay_ms"}


class AcousticDeadline:
    def __init__(self, vad, gate, encode):
        self.vad = vad
        self.gate = gate
        self.encode = encode
        self.tail = np.empty(0, dtype=np.float32)
        self.current = None
        self.decisions = []
        self.timing = []

    @property
    def remaining(self):
        return len(self.tail)

    @classmethod
    def bind(cls, vad, runtime, policy):
        import torch
        from reasoning_gap_adapter import GRAPH_HASH, GapAdapter

        from adaptive_s2s.causal_prosody import (
            CausalAcousticState,
            extract_causal_frames,
        )
        from adaptive_s2s.overlap_encoder import OverlapEncoder

        if (
            policy not in TARGETS
            or not runtime
            or getattr(runtime.units, "encoder_sha", None) != GRAPH_HASH
        ):
            raise ValueError("Endpoint policy requires the matching gamma232 graph")
        acoustic = CausalAcousticState()
        model = OverlapEncoder(runtime.model)

        def encode(samples):
            nonlocal acoustic
            raw, _, acoustic = extract_causal_frames(samples, acoustic)
            encoded = torch.from_numpy(raw.astype(np.float16).astype(np.float32))[None]
            return raw, model.encode(encoded)[0, 0].numpy()

        return cls(vad, GapAdapter("gamma_int8", TARGETS[policy]), encode)

    def feed(self, frame):
        if (
            frame.shape != (512,)
            or frame.dtype != np.float32
            or not np.isfinite(frame).all()
        ):
            raise ValueError("Expected a mono float32 32 ms packet")
        begin = time.perf_counter()
        probability = self.vad.feed(frame)
        self.tail = np.concatenate((self.tail, frame))
        tick = self.gate.next_tick
        if (tick is not None) != (len(self.tail) >= 1280):
            raise ValueError("Inconsistent VAD and acoustic clocks")
        extra = {}
        if tick is not None:
            raw, hidden = self.encode(self.tail[:1280])
            self.tail = self.tail[1280:]
            extra = {"tick": tick, "frames": raw, "hidden": hidden}
        result = self.gate.push(frame, probability=probability, **extra)
        self.current = result
        if any(
            x is not None
            for x in (result.wait_ms, result.cancelled_ms, result.release_ms)
        ):
            self.decisions.append(asdict(result))
        self.timing.append((time.perf_counter() - begin) * 1000)
        return probability

    def deadline(self, voice_end, now):
        update = self.current
        if (
            update is None
            or abs(now * 1000 - update.time_ms) > 1e-5
            or abs(voice_end * 1000 - update.voice_end_ms) > 1e-5
        ):
            raise ValueError("Live turn and continuous endpoint disagree on time")
        if update.deadline_ms is None:
            return None
        return update.deadline_ms / 1000

    def report(self):
        return {
            "decisions": self.decisions,
            "vad_and_encoder_ms": self.timing,
            "remaining": self.remaining,
        }
