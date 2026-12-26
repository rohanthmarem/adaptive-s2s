from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

from .delivery_model import RATE, SAMPLES
from .types import Word

TICK_MS = SAMPLES * 1000 // RATE
LOCAL_EVENTS = ("laugh", "filled_pause", "overlap", "reparans", "word_end")


class LocalEvents:
    def __init__(self, data: dict, sha: str, units: AcousticUnits):
        if not sha or data["encoder"] != sha or data["lag"] != units.lag or tuple(data["events"]) != LOCAL_EVENTS:
            raise ValueError("Event projection must match the encoder, unit delay and event schema")
        self.start = data["burn_in"]
        if type(self.start) is not int or self.start < 0:
            raise ValueError("Invalid event history")
        self.weight = data["weight"].float()
        self.bias = data["bias"].float()
        if self.weight.shape != (len(LOCAL_EVENTS), units.weight.size(1)) or self.bias.shape != (len(LOCAL_EVENTS),):
            raise ValueError("Invalid event projection shape")
        if not self.weight.isfinite().all() or not self.bias.isfinite().all():
            raise ValueError("Non-finite event projection")

    def scores(self, states: torch.Tensor):
        return F.linear(states.float(), self.weight, self.bias).sigmoid()


@dataclass(frozen=True)
class AcousticToken:
    start_ms: int
    end_ms: int
    available_ms: int
    speech_id: int
    delivery_id: int
    speech_maxprob: float
    delivery_maxprob: float


class AcousticUnits:
    def __init__(self, weight: torch.Tensor, bias: torch.Tensor, lag: int):
        if lag not in (0, 1, 2) or weight.ndim != 2 or weight.size(0) < 4 or weight.size(0) % 2:
            raise ValueError("Expected two equal-sized vocabularies and a valid target delay")
        if bias.shape != (weight.size(0),) or not weight.isfinite().all() or not bias.isfinite().all():
            raise ValueError("Corrupt acoustic projection")
        self.weight = weight.float()
        self.bias = bias.float()
        self.lag = lag
        self.size = weight.size(0) // 2
        self.events: LocalEvents | None = None

    @classmethod
    def load(cls, encoder: Path):
        if encoder.is_dir():
            bundle = torch.load(encoder / "readout.pt", map_location="cpu", weights_only=True)
            return cls.from_bound_projection(encoder / "ticks.onnx", bundle.get("acoustic_units"))
        return cls.from_bound_projection(
            encoder, torch.load(encoder.with_name("units.pt"), map_location="cpu", weights_only=True)
        )

    @classmethod
    def from_bound_projection(cls, encoder: Path, data: dict | None):
        if not data:
            raise ValueError("Encoder bundle does not have an acoustic vocabulary")
        with encoder.open("rb") as f:
            if data.get("encoder_sha") != hashlib.file_digest(f, "sha256").hexdigest():
                raise ValueError("Unit head and encoder must come from the same pretraining or fine-tuning checkpoint")
        units = cls(**data["units"], lag=data["lag"])
        if "local_events" in data:
            units.events = LocalEvents(data["local_events"], data["encoder_sha"], units)
        return units

    def logits(self, hidden: torch.Tensor):
        scores = F.linear(hidden.float(), self.weight, self.bias)
        return scores.unflatten(-1, (2, self.size))

    @torch.inference_mode()
    def decode(self, hidden: torch.Tensor, first_tick: int = 0) -> list[AcousticToken]:
        if hidden.ndim != 2 or first_tick < 0:
            raise ValueError("Expected a single contiguous tick sequence and its zero-based offset")
        skip = max(0, self.lag - first_tick)
        if skip >= len(hidden):
            return []
        probabilities, ids = self.logits(hidden[skip:]).softmax(-1).max(-1)
        result = []
        for t, (pair, p) in enumerate(zip(ids.tolist(), probabilities.tolist(), strict=True), first_tick + skip):
            end = (t + 1 - self.lag) * TICK_MS
            result.append(AcousticToken(end - TICK_MS, end, (t + 1) * TICK_MS, *pair, *p))
        return result

    @torch.inference_mode()
    def timeline(self, hidden: torch.Tensor, words: list[Word]) -> dict:
        tokens = self.decode(hidden)
        positions = matching_words(tokens, words)
        rows = [asdict(t) | {"word_index": i} for t, i in zip(tokens, positions, strict=True)]
        transcript = [{"text": w.text, "start": w.start, "end": w.end} for w in words]
        if self.events is not None:
            start = self.events.start
            scores = self.events.scores(hidden[start + self.lag:]).tolist()
            for row, values in zip(rows[start:], scores, strict=True):
                row["event_scores"] = dict(zip(LOCAL_EVENTS, values, strict=True))
                if row["word_index"] is not None:
                    peaks = transcript[row["word_index"]].setdefault("event_peaks", {})
                    for event, score in row["event_scores"].items():
                        peaks[event] = max(peaks.get(event, 0.0), score)
        return {
            "codes_per_stream": self.size, "tick_ms": TICK_MS, "delay_ms": self.lag * TICK_MS,
            "words": transcript, "tokens": rows,
        }

    def histograms(self, hidden: torch.Tensor, valid: torch.Tensor):
        current = valid[:, self.lag:]
        mask = current & valid[:, :current.size(1)]
        ids = self.logits(hidden[:, self.lag:]).argmax(-1).transpose(1, 2)
        counts = hidden.new_zeros((len(hidden), 2, self.size), dtype=torch.float32)
        counts.scatter_add_(2, ids, mask[:, None].expand_as(ids).float())
        return counts / mask.sum(1).clamp_min(1)[:, None, None]


def matching_words(tokens: list[AcousticToken], words: list[Word]) -> list[int | None]:
    times = [(w.start * 1000, w.end * 1000) for w in words]
    if any(not 0 <= begin <= end < float("inf") for begin, end in times):
        raise ValueError("Invalid ASR word interval")
    spans = sorted(enumerate(times), key=lambda item: item[1][0])
    active, cursor, output = [], 0, []
    previous = -1
    for token in tokens:
        if token.start_ms < previous:
            raise ValueError("Acoustic tokens are out of order")
        previous = token.end_ms
        while cursor < len(spans) and spans[cursor][1][0] < token.end_ms:
            active.append(spans[cursor])
            cursor += 1
        active = [(i, time) for i, time in active if time[1] > token.start_ms]
        intervals = [(min(end, token.end_ms) - max(start, token.start_ms), -i) for i, (start, end) in active]
        amount, index = max(intervals, default=(0, 0))
        output.append(-index if amount > 0 else None)
    return output
