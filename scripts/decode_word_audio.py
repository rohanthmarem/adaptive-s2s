from __future__ import annotations

import array
import math
import struct
import sys
from dataclasses import dataclass, replace
from hashlib import sha256

from decode_opening_clock import RATE
from decode_opening_data import PANELS, SOURCE
from decode_word_clock import GENERIC, MS
from spoken_reasoning import digest

QUIET_PEAK = 0.001
SEAM_LIMIT = 0.0001
MARGIN = 12 * MS
HEAD = 64 * MS
TAIL = 80 * MS
FLOOR = 120 * MS


@dataclass(frozen=True)
class Quiet:
    head: int = 0
    tail: int = 0
    guard: int = MARGIN
    removed_peak: float = 0
    jump: float = 0
    pause_samples: int = 0
    signature: str = ""
    variants: tuple = ()

    def retained(self, head, tail):
        if head not in (0, self.head) or tail not in (0, self.tail):
            raise ValueError("Unsupported audio edit")
        if not head and not tail:
            return self.signature
        return self.variants[bool(head) + 2 * bool(tail)]


def samples(wav, expected):
    if sys.byteorder != "little":
        raise ValueError("Little endian audio required")
    with wav.open("rb") as stream:
        if stream.read(4) != b"RIFF" or stream.read(8)[4:] != b"WAVE":
            raise ValueError("Unexpected WAV container")
        valid = False
        while chunk := stream.read(8):
            tag, size = struct.unpack("<4sI", chunk)
            if tag == b"fmt ":
                fmt, ch, rate, _, stride, bits = struct.unpack("<HHIIHH", stream.read(16))
                valid = (fmt, ch, rate, stride, bits) == (3, 1, RATE, 4, 32)
                size -= 16
            if tag == b"data":
                if not valid or size != expected * 4:
                    raise ValueError("Unexpected PCM shape")
                pcm = array.array("f")
                pcm.fromfile(stream, expected)
                if not all(map(math.isfinite, pcm)):
                    raise ValueError("Non-finite PCM")
                return pcm
            stream.seek(size + size % 2, 1)
    raise ValueError("No PCM in WAV")


def edge(pcm):
    return next((i for i, s in enumerate(pcm) if abs(s) >= QUIET_PEAK), len(pcm))


def quiet_regions(first, following, phrase):
    initial = edge(first)
    if initial == len(first) or len(first) < 2 * (HEAD + MARGIN):
        return Quiet()
    limit = min(HEAD, initial - MARGIN)
    head = next((n for n in range(limit, 0, -1) if abs(first[n]) < SEAM_LIMIT), 0)
    tail = 0
    pause = 0
    if following and GENERIC.fullmatch(phrase):
        trailing = edge(first[::-1])
        leading = edge(following)
        if leading < len(following) and trailing < len(first):
            pause = trailing + leading
            last = len(first) - MARGIN
            limit = min(TAIL, pause - FLOOR, trailing - 2 * MARGIN)
            if limit > 0:
                tail = next((n for n in range(limit, 0, -1) if abs(first[last - n - 1] - first[last]) < SEAM_LIMIT), 0)
    end = len(first) - MARGIN
    removed = first[:head] + first[end - tail : end]
    peak = max(map(abs, removed), default=0)
    jump = max(abs(first[head]) if head else 0, abs(first[end - tail - 1] - first[end]) if tail else 0)
    if peak >= QUIET_PEAK or jump >= SEAM_LIMIT or tail and pause - tail < FLOOR:
        raise ValueError("Quiet-boundary guard failed")
    return Quiet(head, tail, MARGIN, peak, jump, pause)


def survey(panel, trial):
    folder = "pacedslow4" if panel == "slow" else PANELS["held" if panel == "reuse" else panel]
    wav = SOURCE / folder / trial.observed["arm"] / (trial.key + ".wav")
    if digest(wav) != trial.observed["pcm_sha256"]:
        raise ValueError("Archived WAV digest changed")
    audio = samples(wav, sum(b.samples for b in trial.blocks))
    first = audio[: trial.blocks[0].samples]
    following = (
        audio[len(first) : len(first) + min(trial.blocks[1].samples, RATE // 3)] if len(trial.blocks) > 1 else None
    )
    q = quiet_regions(first, following, trial.head["text"])
    wave = memoryview(audio)
    variants = []
    end = len(first) - q.guard
    for tail in (0, q.tail):
        for head in (0, q.head):
            retained = sha256(wave[head : end - tail])
            retained.update(wave[end:])
            variants.append(retained.hexdigest())
    signature = sha256(audio).hexdigest()
    if variants[0] != signature:
        raise ValueError("First-block offset changed archived PCM")
    return replace(q, signature=signature, variants=tuple(variants))
