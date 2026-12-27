import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from reasoning_gap_trigger import FIRST, Detector

ARTIFACT = (
    Path(__file__).resolve().parents[1]
    / "experiments/reasoning/gap_smart_calibration.json"
)
ARTIFACT_SHA = "618291fe65a2ea8f953ee5667624aad95b60e8b39e9ce088307ed1b639764dad"
RATE = 16_000
PACKET = 512
STEP_MS = 32
MAX_AUDIO = 8 * RATE
TIMEOUT = 4
FALLBACK = 19


def window(event):
    onset = (event.start + 1) * PACKET / RATE - PACKET / RATE
    right = int(event.frame * PACKET / RATE * RATE)
    left = max(int(max(0.0, onset - 0.3) * RATE), right - MAX_AUDIO)
    if not 0 <= left < right <= event.frame * PACKET:
        raise ValueError("Invalid Smart audio prefix")
    return left, right


@dataclass(frozen=True, slots=True)
class SmartRule:
    actions: tuple[int, ...]
    weights: tuple[tuple[float, ...], ...]
    price: float

    @classmethod
    def load(cls, path=ARTIFACT):
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != ARTIFACT_SHA:
            raise ValueError("Unexpected Smart calibration")
        spec = json.loads(payload)
        if FIRST != spec["trigger_frames"] or STEP_MS != spec["packet_ms"]:
            raise ValueError("Wrong Smart clock")
        model = spec["model"]
        return cls(
            tuple(spec["wait_frames"]),
            tuple(map(tuple, model["weights"])),
            model["price"],
        )

    def wait(self, probability):
        p = float(probability)
        if not 0 <= p <= 1:
            raise ValueError("Invalid Smart probability")
        x = (
            1.0,
            p,
            math.log((p + 0.001) / (1.001 - p)),
            *(max(0.0, p - t) for t in (0.2, 0.5, 0.8)),
        )
        scores = [
            min(1.0, max(0.0, math.fsum(a * b for a, b in zip(row, x, strict=True))))
            for row in self.weights
        ]
        n = len(self.actions)
        best = max(range(n), key=lambda j: scores[j] - self.price * scores[j + n])
        return self.actions[best]


def estimate(predict, snapshot, timer):
    start = timer()
    probability = float(predict(snapshot))
    return probability, start, timer()


class SmartDeadline:
    @classmethod
    def bind(cls, vad, turn_end, *, executor=None, timer=perf_counter_ns):
        return cls(vad, turn_end.probability, executor=executor, timer=timer)

    def __init__(self, vad, predict, *, executor=None, timer=perf_counter_ns):
        self.rule = SmartRule.load()
        self.vad = vad
        self.predict = predict
        self.timer = timer
        self.owned = executor is None
        self.pool = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="smart-once")
            if self.owned
            else executor
        )
        self.closed = False
        self.job = None
        self.request = None
        self.ring = np.empty(MAX_AUDIO + PACKET, dtype=np.float32)
        self._clear()

    def _clear(self):
        self.clock = Detector()
        self.ring.fill(0.0)
        self.requests = []
        self.decisions = []
        self.timing = []
        self.scheduled = None
        self.current = None
        self.stale = 0

    @property
    def remaining(self):
        return 0

    def _check(self):
        if self.closed:
            raise RuntimeError("Smart deadline is closed")

    def _retire(self):
        if self.job is not None and self.job[0] is self.request:
            self.job[1].cancel()
        self.request = None
        self.scheduled = None

    def reset(self):
        self._check()
        self._retire()
        if hasattr(self.vad, "reset"):
            self.vad.reset()
        self._clear()

    def close(self, *, wait=False):
        if not self.closed:
            if self.request is not None:
                self.request["closed_ms"] = self.clock.time * STEP_MS
                if self.request["status"] == "pending":
                    self.request["status"] = "closed"
            self._retire()
            self.closed = True
            self.ring.fill(0.0)
            if self.owned:
                self.pool.shutdown(wait=wait, cancel_futures=True)

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, *exc):
        self.close()

    def _audio(self, left, right):
        first = left % len(self.ring)
        end = first + right - left
        if end <= len(self.ring):
            return self.ring[first:end].copy()
        return np.concatenate((self.ring[first:], self.ring[: end - len(self.ring)]))

    def _event(self, *, wait=None, cancelled=None, release=None):
        self.decisions.append(
            {
                "time_ms": self.clock.time * STEP_MS,
                "voice_end_ms": self.clock.stop * STEP_MS,
                "wait_ms": wait,
                "deadline_ms": self.current,
                "cancelled_ms": cancelled,
                "release_ms": release,
            }
        )

    def _schedule(self, frames, reason):
        planned = self.clock.stop + frames
        self.scheduled = max(planned, self.clock.time)
        self.current = self.scheduled * STEP_MS
        self.request.update(
            status=reason,
            wait_ms=frames * STEP_MS,
            available_ms=self.clock.time * STEP_MS,
            late_ms=(self.scheduled - planned) * STEP_MS,
        )
        if self.scheduled > self.clock.time:
            self._event(wait=frames * STEP_MS)

    def _discard_finished(self):
        if self.job is not None:
            request, future, _ = self.job
            if (
                request is not self.request or self.scheduled is not None
            ) and future.done():
                self.stale += 1
                self.job = None

    def _begin(self, event):
        left, right = window(event)
        self.request = {
            "trigger_ms": event.frame * STEP_MS,
            "voice_end_ms": event.stop * STEP_MS,
            "left": left,
            "right": right,
            "status": "pending",
            "submitted": False,
        }
        self.requests.append(self.request)
        if self.job is not None:
            self._schedule(FALLBACK, "worker_busy")
            return
        snapshot = self._audio(left, right)
        if not np.any(snapshot):
            self.request["status"] = "no_audio"
            self.request = None
            return
        started = self.timer()
        try:
            work = self.pool.submit(estimate, self.predict, snapshot, self.timer)
        except RuntimeError:
            self._schedule(FALLBACK, "submit_error")
            return
        self.request["submitted"] = True
        self.job = (self.request, work, started)

    def _poll(self):
        if (
            self.job is None
            or self.job[0] is not self.request
            or self.scheduled is not None
        ):
            return
        request, future, started = self.job
        age = self.clock.time - self.clock.stop - FIRST
        expires = started + TIMEOUT * STEP_MS * 1_000_000
        if not future.done():
            if age >= TIMEOUT or self.timer() >= expires:
                future.cancel()
                self._schedule(FALLBACK, "timeout")
            return
        self.job = None
        failure = "CancelledError" if future.cancelled() else future.exception()
        if failure is not None:
            request["error"] = (
                failure if isinstance(failure, str) else type(failure).__name__
            )
            self._schedule(FALLBACK, "worker_error")
            return
        p, begin, end = future.result()
        try:
            frames = self.rule.wait(p)
        except (TypeError, ValueError, OverflowError) as exc:
            request["error"] = type(exc).__name__
            self._schedule(FALLBACK, "worker_error")
            return
        request.update(queue_ms=(begin - started) / 1e6, compute_ms=(end - begin) / 1e6)
        if end > expires or age > TIMEOUT:
            self._schedule(FALLBACK, "timeout")
        else:
            request["probability"] = p
            self._schedule(frames, "smart")

    def feed(self, frame):
        self._check()
        if (
            not isinstance(frame, np.ndarray)
            or frame.shape != (PACKET,)
            or frame.dtype != np.float32
            or not np.isfinite(frame).all()
        ):
            raise ValueError("Expected a finite mono float32 512-sample packet")
        start = self.timer()
        p = float(self.vad.feed(frame))
        active, event = self.clock.step(p)
        now = self.clock.time
        pos = (now - 1) * PACKET % len(self.ring)
        self.ring[pos : pos + PACKET] = frame
        self.current = None
        if active and self.request is not None:
            self.request["cancelled_ms"] = now * STEP_MS
            if self.scheduled is not None:
                self._event(cancelled=self.scheduled * STEP_MS)
            else:
                self.request["status"] = "cancelled"
            self._retire()
        self._discard_finished()
        if event is not None:
            self._begin(event)
        self._poll()
        if self.scheduled is not None:
            self.current = self.scheduled * STEP_MS
            if now == self.scheduled:
                self.request["release_ms"] = self.current
                wait = (
                    self.request["wait_ms"]
                    if self.request["available_ms"] == self.current
                    else None
                )
                self._event(wait=wait, release=self.current)
                self._retire()
        self.timing.append((self.timer() - start) / 1e6)
        return p

    def deadline(self, voice_end, now):
        self._check()
        if (
            self.clock.time == 0
            or not math.isfinite(voice_end)
            or not math.isfinite(now)
            or abs(voice_end * 1000 - self.clock.stop * STEP_MS) > 1e-5
            or abs(now * 1000 - self.clock.time * STEP_MS) > 1e-5
        ):
            raise ValueError("Live turn and Smart deadline disagree on time")
        return None if self.current is None else self.current / 1000

    def report(self):
        return {
            "decisions": [dict(v) for v in self.decisions],
            "vad_and_encoder_ms": list(self.timing),
            "remaining": self.remaining,
            "smart_requests": [dict(v) for v in self.requests],
            "stale_jobs": self.stale,
            "submitted": sum(v["submitted"] for v in self.requests),
            "calibration_sha256": ARTIFACT_SHA,
            "timeout_ms": TIMEOUT * STEP_MS,
            "fallback_ms": FALLBACK * STEP_MS,
        }
