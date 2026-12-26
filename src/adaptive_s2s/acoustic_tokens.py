from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

from .causal_prosody import AFFECT_LABELS
from .delivery_model import RATE, SAMPLES
from .types import Word

TICK_MS = SAMPLES * 1000 // RATE
LOCAL_EVENTS = ("laugh", "filled_pause", "overlap", "reparans", "word_end")


class EventVocabulary:
    def __init__(self, data):
        self.centers = data["centers"].float()
        self.scale = data["scale"].float()
        self.values = data["values"].float()
        shape = (256, len(LOCAL_EVENTS))
        if self.centers.shape != shape or self.scale.shape != shape[1:] or self.values.shape != shape:
            raise ValueError("Expected 256 event vectors")
        if (not self.centers.isfinite().all() or not self.scale.isfinite().all() or not (self.scale > 0).all()
                or not ((self.values >= 0) & (self.values <= 1)).all()):
            raise ValueError("Invalid vocabulary")
        self.bias = -0.5 * self.centers.square().sum(1)

    def encode(self, scores: torch.Tensor):
        if scores.size(-1) != len(LOCAL_EVENTS) or not ((scores >= 0) & (scores <= 1)).all():
            raise ValueError("Expected event probabilities")
        normalized = scores.float().sqrt() / self.scale
        ids = [F.linear(chunk, self.centers, self.bias).argmax(-1).byte()
               for chunk in normalized.reshape(-1, len(LOCAL_EVENTS)).split(4096)]
        return torch.cat(ids).reshape(scores.shape[:-1])

    def decode(self, ids: torch.Tensor):
        if ids.dtype != torch.uint8:
            raise ValueError("Expected one byte per event code")
        return self.values[ids.long()]


def trailing(x: torch.Tensor, width: int):
    if x.ndim != 3 or type(width) is not int or width < 1:
        raise ValueError("Expected batched time series and positive window")
    if width == 1:
        return x
    total = torch.cumsum(x, 1, dtype=torch.float32)
    if x.size(1) > width:
        total[:, width:] -= total[:, :-width].clone()
    count = torch.arange(1, x.size(1) + 1, device=x.device).clamp_max(width)
    return total / count[None, :, None]


class ToneVocabulary:
    context = 32

    def __init__(self, data: dict, sha: str, units: AcousticUnits):
        if not sha or data["encoder_sha"] != sha or data["lag"] != units.lag:
            raise ValueError("Tone codes must use the same encoder and delay as the acoustic units")
        self.weight = data["weight"].float()
        self.bias = data["bias"].float()
        self.values = data["values"].float()
        self.window = data.get("window", 1)
        if type(self.window) is not int or not 1 <= self.window <= 16:
            raise ValueError("Invalid smoothing window for tone codes")
        self.table = data["decoder"].float() if "decoder" in data else None
        if self.table is not None and (self.table.shape != (256, len(AFFECT_LABELS)) or not self.table.isfinite().all()):
            raise ValueError("Expected one finite affect logit vector per tone ID")
        if (self.weight.shape != (256, units.weight.size(1)) or self.bias.shape != (256,)
                or self.values.shape != (256, 14)):
            raise ValueError("Expected 256 tone codes with six CREMA-D and eight RAVDESS coordinates")
        if not all(x.isfinite().all() for x in (self.weight, self.bias, self.values)):
            raise ValueError("Non-finite tone projection")

    def encode(self, hidden: torch.Tensor):
        if self.window > 1:
            if hidden.ndim not in (2, 3):
                raise ValueError("Smoothing requires ordered ticks")
            hidden = trailing(hidden[None] if hidden.ndim == 2 else hidden, self.window).view_as(hidden)
        flat = hidden.reshape(-1, self.weight.size(1))
        ids = [F.linear(chunk.float(), self.weight, self.bias).argmax(-1).byte() for chunk in flat.split(4096)]
        return torch.cat(ids).reshape(hidden.shape[:-1])

    def decode(self, ids: torch.Tensor):
        if ids.dtype != torch.uint8:
            raise ValueError("Expected one byte per tone code")
        return self.values[ids.long()]

    def probabilities(self, ids: torch.Tensor):
        if self.table is None or ids.ndim != 1 or ids.dtype != torch.uint8:
            raise ValueError("A bound decoder and a single stream of tone bytes are required")
        logits = self.table[ids.long()]
        return trailing(logits[None], self.context)[0].softmax(-1)

    def annotate(self, transcript, ids, lag):
        if self.table is None or not transcript:
            return
        probabilities = self.probabilities(ids)
        for word in transcript:
            tick = int((word["end"] * 1000 + 1e-6) // TICK_MS)
            count = min(len(ids), tick - lag)
            available = (count + lag) * TICK_MS
            if count <= 0 or available <= word["start"] * 1000 + 1e-6:
                continue
            word["tone_prefix"] = {
                "count": min(count, self.context),
                "available_ms": available,
                "target_end_ms": count * TICK_MS,
                "probs": dict(zip(AFFECT_LABELS, probabilities[count - 1].tolist(), strict=True)),
            }


class LocalEvents:
    def __init__(self, data: dict, sha: str, units: AcousticUnits):
        if not sha or data["encoder"] != sha or data["lag"] != units.lag or tuple(data["events"]) != LOCAL_EVENTS:
            raise ValueError("Event projection must match the encoder, unit delay and event schema")
        self.start = data["burn_in"]
        self.vocabulary = EventVocabulary(data["vocabulary"]) if "vocabulary" in data else None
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
        self.tone: ToneVocabulary | None = None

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
        if "tone_codes" in data:
            units.tone = ToneVocabulary(data["tone_codes"], data["encoder_sha"], units)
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
        if self.tone is not None:
            ids = self.tone.encode(hidden[self.lag:])
            self.tone.annotate(transcript, ids, self.lag)
            for row, code in zip(rows, ids.tolist(), strict=True):
                row["tone_id"] = code
        if self.events is not None:
            start = self.events.start
            scores = self.events.scores(hidden[start + self.lag:])
            if self.events.vocabulary is not None:
                ids = self.events.vocabulary.encode(scores)
                for row, code in zip(rows[start:], ids.tolist(), strict=True):
                    row["event_id"] = code
            for row, values in zip(rows[start:], scores.tolist(), strict=True):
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
