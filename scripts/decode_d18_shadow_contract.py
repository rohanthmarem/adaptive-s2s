from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from statistics import median

FIELDS = (
    "ignored_pcm_tail", "float32_slot", "slot_end", "slot_mask", "float16_embedding",
    "prompt_ids", "previous_assistant", "attention_mask", "rotary_offset", "adapter", "stops",
    "tokenizer", "template", "checkpoint", "slot_clock", "embedding_offset", "limit", "bridge_mode",
    "slot_shape", "slot_dtype", "embedding_shape", "embedding_dtype", "prompt_shape", "prompt_dtype",
)
ZERO_REASONS = {
    "no_observer", "abstain", "revoked", "changed", "missing", "split", "abandoned", "unfinished",
    "fallback", "invalid_study",
}


def require(valid):
    if not valid:
        raise ValueError("shadow_contract")


def digest(keys):
    return hashlib.sha256(json.dumps(keys, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def fingerprint(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def joined(lines):
    return " ".join(" ".join(lines).split())


@dataclass(frozen=True, slots=True, repr=False)
class Capture:
    session: str
    turn: int
    revision: int
    pcm_sha256: str
    sample_origin: int
    capture_start: int
    last_voiced_stop: int
    endpoint_stop: int
    received: int
    consumed: int
    wave_samples: int
    full_ticks: int
    ignored_tail: int
    slots: int
    slot_width: int
    quiet_frames: int
    rate_hz: int
    frame_samples: int
    tick_samples: int


@dataclass(frozen=True, slots=True, repr=False)
class Request:
    capture: Capture
    transcript: str


@dataclass(frozen=True, slots=True, repr=False)
class Projection:
    request: Request
    fields: tuple[tuple[str, str], ...]

    def __post_init__(self):
        require(isinstance(self.request, Request) and type(self.fields) is tuple
                and tuple(name for name, _ in self.fields) == FIELDS
                and all(fingerprint(value) for _, value in self.fields))

    @classmethod
    def bind(cls, request, identities):
        require(set(identities) == set(FIELDS))
        return cls(request, tuple((key, identities[key]) for key in FIELDS))


@dataclass(frozen=True, slots=True)
class Arm:
    due_ms: float
    asr_return_ms: float
    endpoints: int = 1
    abandoned: bool = False
    unfinished: bool = False
    fallback: bool = False


@dataclass(frozen=True, slots=True)
class Pair:
    stock: Arm
    tap: Arm
    flush_ms: float
    reference_equal: bool = True
    extra_asr_updates: int = 0
    current: bool = True


@dataclass(frozen=True, slots=True)
class Credit:
    reason: str
    capped_ms: float = 0
    upper_ms: float = 0
    raw_ms: float = 0

    def __post_init__(self):
        require(all(math.isfinite(v) and v >= 0 for v in (self.capped_ms, self.upper_ms, self.raw_ms)))
        if self.reason in ZERO_REASONS:
            require(self.capped_ms == self.upper_ms == self.raw_ms == 0)
        else:
            require(self.reason in ("match", "late") and (self.reason == "match") == (self.capped_ms > 0))
            require(self.capped_ms <= min(self.upper_ms, self.raw_ms))


def attach(arm, factory=None):
    require(arm in ("stock", "tap"))
    return factory() if arm == "tap" and factory is not None else None


def compare(observer, pair, reference):
    return Credit("no_observer") if observer is None else observer.compare(pair, reference)


@dataclass(frozen=True, slots=True)
class Panel:
    ordered: str
    sorted_ids: str
    blocks: tuple[str, str]

    @classmethod
    def from_receipt(cls, report):
        require(report["phase"] == report["step"] == "metadata" and report["passed"] is True
                and "stop" not in report and report["catalog_opens"] == 1)
        counts = report["counts"]
        panel, exposure = counts["panel"], counts["exposure"]
        require([counts[k] for k in ("inventory", "gap608", "disjoint", "excluded_witness", "remaining")]
                == [240, 206, 202, 36, 166])
        require(panel["windows"] == 24 and panel["samples"] == 1453056 and panel["packets"] == 2838
                and panel["seconds"] == 90.816 and counts["max_packets_per_arm"] == 3472)
        require(all(exposure[k] == 0 for k in (
            "prior_witness_overlaps", "within_panel_overlaps", "prior_asr_window_overlaps_inherited",
            "timing_fit_or_selection_window_overlaps_inherited",
        )))
        require(all(counts["blocks"][block]["windows"] == 12 for block in ("A", "B")))
        return cls(panel["ordered_ids_sha256"], panel["sorted_ids_sha256"],
                   tuple(counts["blocks"][b]["ordered_ids_sha256"] for b in ("A", "B")))

    def summarize(self, pairs):
        require(len(pairs) == 24)
        ids, outcomes = zip(*pairs, strict=True)
        require(all(fingerprint(key) for key in ids) and len(set(ids)) == 24)
        require(digest(ids) == self.ordered and digest(sorted(ids)) == self.sorted_ids
                and (digest(ids[:12]), digest(ids[12:])) == self.blocks)
        require(all(isinstance(outcome, Credit) for outcome in outcomes))
        credit = median(item.capped_ms for item in outcomes)
        upper = median(item.upper_ms for item in outcomes)
        invalid = any(item.reason == "invalid_study" for item in outcomes)
        return {
            "windows": 24,
            "reasons": dict(Counter(item.reason for item in outcomes)),
            "median_credit_ms": credit, "median_zero_cost_upper_ms": upper,
            "invalid_study": invalid, "upper_allows_50ms": not invalid and upper >= 50,
            "credit_reaches_50ms": not invalid and credit >= 50,
            "promotion": False,
        }
