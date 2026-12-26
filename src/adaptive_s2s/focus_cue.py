import hashlib
import json
import re
from numbers import Integral
from pathlib import Path

import numpy as np

from .word_focus import WordFocus, encoder_digest


def peak(codes):
    best, second, index = 0, 0, None
    for i, code in enumerate(codes):
        if not isinstance(code, Integral) or isinstance(code, bool) or not 0 <= code <= 255:
            raise ValueError("Expected byte-sized word codes")
        if code > best:
            index, best, second = i, int(code), best
        elif code > second:
            second = int(code)
    return None if not second else (index, best - second)


def mark(text, words, spans, threshold):
    result = peak(row.get("focus_id", 0) for row in words)
    if result is None or result[1] <= threshold:
        return ""
    position = result[0] + 1
    if not any(s.word_start <= position <= s.word_end and s.evidence == "good" for s in spans):
        return ""
    if " ".join(text.split()) != " ".join(row["text"].strip() for row in words):
        return ""
    word = words[position - 1]["text"].strip(".,!?:;\"“”()").replace("’", "'")
    if len(word) > 40 or not re.fullmatch(r"[A-Za-z]+(?:'[A-Za-z]+)*", word):
        return ""
    return f"emphasis=w{position}({word})"


class FocusCue:
    def __init__(self, head, stamp, threshold):
        if type(threshold) is not int or not 0 <= threshold <= 254:
            raise ValueError("Expected a calibrated word gap")
        self.head = head
        self.encoder_sha = stamp
        self.threshold = threshold

    @classmethod
    def load(cls, path, encoder):
        path = Path(path)
        encoder = Path(encoder)
        record = json.loads(path.read_text())
        projection = path.with_name("focus.npz")
        stamp = encoder_digest(encoder)
        with projection.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        if (record.get("version") != 1 or record.get("encoder") != stamp
                or record.get("projection") != checksum):
            raise ValueError("Word cue profile requires the corresponding encoder and projection")
        return cls(WordFocus.load(projection, encoder), stamp, record.get("min_gap_exclusive"))

    def attach(self, trace, stream, samples):
        if getattr(stream.runtime.units, "encoder_sha", None) != self.encoder_sha:
            raise ValueError("Word cue profile does not match the runtime")
        if not stream.segments:
            return
        trace["audio_ms"] = samples / 16
        hidden = np.concatenate([x[0].detach().cpu().numpy() for x in stream.segments])
        self.head.attach(trace, hidden)

    def render(self, turn, stream, samples):
        trace = getattr(turn, "acoustic_units", None)
        if stream is None or not trace or not trace["words"]:
            return turn.formatted
        self.attach(trace, stream, samples)
        hint = mark(turn.transcript, trace["words"], turn.spans, self.threshold)
        return f"{turn.formatted} {hint}" if hint else turn.formatted
