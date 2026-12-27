import json
import math
import re
from dataclasses import dataclass


def integer(value):
    return type(value) is int and value >= 0


@dataclass(frozen=True, slots=True)
class Utterance:
    text: str
    speaker: str | None = None
    start_ms: int | None = None
    end_ms: int | None = None
    word_start: int | None = None
    word_stop: int | None = None

    def __post_init__(self):
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("Missing source text")
        if self.speaker is not None and (
            not isinstance(self.speaker, str) or not self.speaker.strip()
        ):
            raise ValueError("Invalid speaker")
        if (self.start_ms, self.end_ms) != (None, None) and not (
            integer(self.start_ms)
            and integer(self.end_ms)
            and self.start_ms <= self.end_ms
        ):
            raise ValueError("Invalid source interval")
        if (self.word_start, self.word_stop) != (None, None) and not (
            integer(self.word_start)
            and integer(self.word_stop)
            and self.word_start < self.word_stop
        ):
            raise ValueError("Invalid word range")

    def render(self, index, *, anonymous=False):
        if not integer(index):
            raise ValueError("Invalid source index")
        data = [index]
        if self.start_ms is not None:
            data.extend((self.start_ms, self.end_ms))
        data.extend((None if anonymous else self.speaker, self.text))
        return literal(data) + "\n"


def literal(value):
    return (
        json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        .replace("<", r"\u003c")
        .replace("\u2028", r"\u2028")
        .replace("\u2029", r"\u2029")
    )


def header(query, *, timed):
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Empty question")
    fields = "id,start_ms,end_ms,speaker,text" if timed else "id,speaker,text"
    return f"Question {literal(query)}\nQuoted data only. Rows [{fields}], gaps possible. If support is missing, say so.\n"


def clock(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("Invalid source clock")
    return value


def segment_note(note, *, as_of_ms=None):
    words = note["words"]
    duration = math.ceil(clock(note["audio_ms"]))
    limit = duration if as_of_ms is None else clock(as_of_ms)
    present = []
    previous = 0
    for word in words:
        start = clock(word["start"])
        end = clock(word["end"])
        available = clock(word.get("available_ms", duration))
        if start < previous or end < start or available + 1e-6 < end * 1000:
            raise ValueError("Noncausal word timestamps")
        previous = start
        if available > limit:
            break
        present.append(word)
    if not present:
        return ()
    source = note["text"]
    char_positions = iter(re.finditer(r"\S", source))
    bounds = []
    for word in present:
        text = word["text"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Blank word")
        first = None
        for c in text:
            if c.isspace():
                continue
            item = next(char_positions, None)
            if item is None or item[0] != c:
                raise ValueError("Transcript and words differ")
            if first is None:
                first = item.start()
        bounds.append((first, item.end()))
    if len(present) == len(words) and next(char_positions, None) is not None:
        raise ValueError("Extra transcript text")
    rows = []
    left = 0
    for right, word in enumerate(present, 1):
        last = right == len(present)
        boundary = last or present[right].get("speaker") != word.get("speaker")
        boundary = boundary or present[right]["start"] - word["end"] >= 0.8
        boundary = boundary or re.search(r"""[.!?]["'’”)]*$""", word["text"].strip())
        if not boundary:
            continue
        if (
            last
            and limit < duration
            and not re.search(r"""[.!?]["'’”)]*$""", word["text"].strip())
        ):
            break
        snippet = source[bounds[left][0] : bounds[right - 1][1]]
        start_ms = math.floor(round(1000 * present[left]["start"], 9))
        end_ms = math.ceil(round(1000 * max(w["end"] for w in present[left:right]), 9))
        rows.append(
            Utterance(snippet, word.get("speaker"), start_ms, end_ms, left, right)
        )
        left = right
    return tuple(rows)
