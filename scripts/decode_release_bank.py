from __future__ import annotations

import hashlib
import re
import struct
from dataclasses import asdict, dataclass

from decode_opening_data import PANELS, SOURCE, read
from decode_release_replay import RATE
from spoken_reasoning import digest

INVENTORY = re.compile(
    r"(?:got it|sounds good|i see|i hear you|oh(?:,? (?:nice|okay|no)|, that's (?:great|exciting|nice|wonderful))|"
    r"that makes sense|no problem|all right|thank you)[,.!?]",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Cached:
    case: str
    speed: float
    samples: int
    sha256: str
    cost_ms: float


def pcm_digest(panel, case):
    source = SOURCE / PANELS[panel] / "current" / case
    audio = source.with_suffix(".wav")
    row = read(source.with_suffix(".json"))
    if digest(audio) != row["pcm_sha256"]:
        raise ValueError("Changed acoustic recording")
    count = row["blocks"][0]["samples"]
    with audio.open("rb") as data:
        if data.read(4) != b"RIFF" or data.read(8)[4:] != b"WAVE":
            raise ValueError("Unexpected waveform container")
        valid = False
        while chunk := data.read(8):
            tag, size = struct.unpack("<4sI", chunk)
            if tag == b"fmt ":
                fmt, channels, rate, _, width, bits = struct.unpack("<HHIIHH", data.read(16))
                valid = (fmt, channels, rate, width, bits) == (3, 1, RATE, 4, 32)
                size -= 16
            if tag == b"data":
                if not valid or size != sum(b["samples"] for b in row["blocks"]) * 4:
                    raise ValueError("Unexpected archived samples")
                raw = data.read(count * 4)
                if len(raw) != count * 4:
                    raise ValueError("Truncated first block")
                return hashlib.sha256(raw).hexdigest()
            data.seek(size + size % 2, 1)
    raise ValueError("No waveform payload")


def bank(development):
    entries = {}
    for item in development:
        for job, cost in zip(item.reference.jobs, item.reference.costs, strict=True):
            if job.commit is None:
                continue
            slot = (job.text, item.speed)
            if slot not in entries and INVENTORY.fullmatch(job.text) and cost.samples <= 2 * RATE:
                entries[slot] = Cached(
                    item.key,
                    item.speed,
                    cost.samples,
                    pcm_digest("development", item.key),
                    round(cost.service * 1000, 3),
                )
            break
    if not 0 < len(entries) <= 16:
        raise ValueError("Development speech bank exceeds the prior cache bound")
    return entries


def ledger(entries):
    return {
        "voice": "af_heart",
        "engine": "KokoroOnnxVoice_Accelerate_4",
        "prior_capacity": 16,
        "slots": len(entries),
        "bytes": sum(v.samples * 4 for v in entries.values()),
        "observed_initial_render_ms": round(sum(v.cost_ms for v in entries.values()), 3),
        "entries": [
            {"phrase_sha256": hashlib.sha256(text.encode()).hexdigest(), **asdict(value)}
            for (text, _), value in entries.items()
        ],
    }
