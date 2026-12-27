from dataclasses import dataclass

import numpy as np
from reasoning_gap_data import EXPERIMENT, checked, require
from reasoning_gap_online import Endpoint

DEV_HASH = "c57876cef3f15f4ef86c3f5dfe0a1e557050248b41a2cdd5b1f9ede0decae085"
GRAPH_HASH = "4945786501ed495eb39702c1e08961b756b6419ad54031ba4be6eae01f64b644"


@dataclass(frozen=True, slots=True)
class GapUpdate:
    time_ms: int
    voice_end_ms: int
    wait_ms: int | None
    deadline_ms: int | None
    cancelled_ms: int | None
    release_ms: int | None


def as_float(data, shape):
    values = np.asarray(data)
    require(
        values.shape == shape
        and values.dtype.kind == "f"
        and np.isfinite(values).all(),
        f"Expected finite float array of shape {shape}",
    )
    if values.dtype.itemsize > 4:
        require(np.max(np.abs(values)) <= np.finfo(np.float32).max, "Float32 overflow")
    return values.astype(np.float32, copy=False)


class GapAdapter:
    def __init__(
        self, arm="gamma_int8", target="harm_per_hour", *, vad=None, frontend=None
    ):
        require(
            arm in ("gamma_int8", "gamma_int8_cue", "small", "small_cue"),
            "Expected a 320-wide policy",
        )
        require(target in ("harm_per_hour", "delay_ms"), "Unknown endpoint target")
        checked(EXPERIMENT / "gap_development.json", DEV_HASH)
        self.endpoint = Endpoint.from_dev(target, arm)
        require(self.endpoint.policy == arm, "Unmatched development choice")
        self.vad = vad
        self.frontend = frontend
        self.tail = np.empty(0, np.float32)

    @property
    def samples(self):
        return self.endpoint.clock.time * 512

    @property
    def next_tick(self):
        current = self.samples // 1280
        return current + 1 if (self.samples + 512) // 1280 > current else None

    def push(self, pcm, *, probability=None, tick=None, frames=None, hidden=None):
        signal = as_float(pcm, (512,))
        require(
            (probability is None) == (self.vad is not None),
            "Supply exactly one VAD source",
        )
        if probability is not None:
            require(0 <= probability <= 1, "Invalid VAD probability")
        require(tick == self.next_tick, "Missing, premature or stale 80 ms tick index")
        require(
            (hidden is None) == (tick is None), "Supply a state only on completed ticks"
        )
        require(
            (frames is not None) == (tick is not None and self.frontend is None),
            "Supply 4x42 frames or a frontend",
        )
        if tick is not None:
            state = as_float(hidden, (320,))
        if self.frontend is not None:
            buffer = np.concatenate((self.tail, signal))
            if tick is not None:
                frames = self.frontend(buffer[:1280])
                buffer = buffer[1280:]
        packet = None
        if tick is not None:
            raw = as_float(frames, (4, 42))
            require(np.max(np.abs(raw)) <= 65504, "Frame exceeds half precision range")
            packet = (raw.astype(np.float16), state)
        if self.vad is not None:
            probability = self.vad(signal)
            require(0 <= probability <= 1, "Invalid VAD output")
        previous = self.endpoint.pending
        release = self.endpoint.step(float(probability), packet)
        if self.frontend is not None:
            self.tail = buffer
        clock = self.endpoint.clock
        wait = self.endpoint.last_choice
        pending = self.endpoint.pending
        return GapUpdate(
            time_ms=clock.time * 32,
            voice_end_ms=clock.stop * 32,
            wait_ms=wait * 32 if wait is not None else None,
            deadline_ms=pending * 32 if pending is not None else release,
            cancelled_ms=previous * 32
            if previous is not None and clock.stop == clock.time
            else None,
            release_ms=release,
        )
