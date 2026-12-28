from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from enum import Enum


@dataclass(frozen=True, slots=True)
class ClipKey:
    reply: int
    revision: int
    phrase: int
    sequence: int

    def __post_init__(self):
        if any(type(v) is not int or v < 0 for v in (self.reply, self.revision, self.phrase, self.sequence)):
            raise ValueError("Invalid playback identity")


@dataclass(frozen=True, slots=True)
class CallSpan:
    text: str
    start: int
    end: int

    def __post_init__(self):
        if not isinstance(self.text, str) or not self.text.split():
            raise ValueError("Missing call text")
        if type(self.start) is not int or type(self.end) is not int or not 0 <= self.start < self.end:
            raise ValueError("Expected a positive half-open call span")


class EndSource(Enum):
    INDEPENDENT_ALIGNMENT = "independent_alignment"
    SYNTHETIC_MARKERS = "synthetic_markers"


@dataclass(frozen=True, slots=True)
class VerifiedWordEnds:
    clip: ClipKey
    text: str
    samples: int
    ends: tuple[int, ...]
    source: EndSource

    def __post_init__(self):
        if not isinstance(self.source, EndSource) or not isinstance(self.clip, ClipKey):
            raise ValueError("Independent end evidence and playback identity required")
        if type(self.samples) is not int or not isinstance(self.text, str) or not self.text.split():
            raise ValueError("Invalid aligned clip")
        if type(self.ends) is not tuple or len(self.ends) != len(self.text.split()):
            raise ValueError("Expected a verified end for each original word")
        previous = 0
        for end in self.ends:
            if type(end) is not int or not previous < end <= self.samples:
                raise ValueError("Invalid word end")
            previous = end


@dataclass(frozen=True, slots=True)
class ClipTiming:
    clip: ClipKey
    text: str
    samples: int
    calls: tuple[CallSpan, ...]
    verified: VerifiedWordEnds | None = None

    @classmethod
    def from_calls(
        cls, clip: ClipKey, text: str, samples: int, calls: tuple[CallSpan, ...],
        *, verified: VerifiedWordEnds | None = None, trimmed: int = 0,
    ) -> ClipTiming | None:
        try:
            return cls(clip, text, samples, calls, verified).after_trim(trimmed)
        except ValueError:
            return None

    def __post_init__(self):
        if not isinstance(self.clip, ClipKey) or type(self.samples) is not int or self.samples < 1:
            raise ValueError("Invalid clip")
        if type(self.calls) is not tuple or not self.calls or not isinstance(self.text, str):
            raise ValueError("Expected immutable call spans")
        evidence = self.verified
        if evidence is not None and (
            not isinstance(evidence, VerifiedWordEnds) or evidence.clip != self.clip
            or evidence.text != self.text or evidence.samples != self.samples
        ):
            raise ValueError("Word ends belong to a different clip")
        words = []
        stop = 0
        for call in self.calls:
            if not isinstance(call, CallSpan) or call.start < stop or call.end > self.samples:
                raise ValueError("Overlapping or out-of-range calls")
            first = len(words)
            words.extend(call.text.split())
            if evidence is not None and (
                len(words) > len(evidence.ends) or evidence.ends[first] <= call.start
                or evidence.ends[len(words) - 1] > call.end
            ):
                raise ValueError("Word ends disagree with call spans")
            stop = call.end
        if words != self.text.split():
            raise ValueError("Call words differ from the original phrase")

    def after_trim(self, removed: int) -> ClipTiming:
        if type(removed) is not int or not 0 <= removed < self.calls[0].end:
            raise ValueError("Leading trim crosses a complete call")
        if removed == 0:
            return self
        calls = tuple(CallSpan(c.text, max(0, c.start - removed), c.end - removed) for c in self.calls)
        n = self.samples - removed
        evidence = self.verified
        if evidence is not None:
            evidence = VerifiedWordEnds(
                self.clip, self.text, n, tuple(e - removed for e in evidence.ends), evidence.source
            )
        return ClipTiming(self.clip, self.text, n, calls, evidence)

    def bounds(self, pulled: int) -> tuple[int, int]:
        if type(pulled) is not int or not 0 <= pulled <= self.samples:
            raise ValueError("Cursor outside clip")
        lower = upper = 0
        for call in self.calls:
            if call.start >= pulled:
                break
            upper += len(call.text.split())
            if call.end <= pulled:
                lower = upper
        return lower, upper


def interrupted_word_count(
    text: str, samples: int, pulled: int, *, clip: ClipKey | None = None, timing: ClipTiming | None = None
) -> int:
    if type(samples) is not int or type(pulled) is not int or not 0 <= pulled <= samples:
        raise ValueError("Invalid playback cursor")
    estimate = round(len(text.split()) * pulled / max(1, samples))
    if (
        not isinstance(timing, ClipTiming) or not isinstance(clip, ClipKey) or timing.clip != clip
        or timing.samples != samples or timing.text != text
    ):
        return estimate
    if timing.verified is not None:
        return bisect_right(timing.verified.ends, pulled)
    lower, upper = timing.bounds(pulled)
    return max(lower, min(estimate, upper))
