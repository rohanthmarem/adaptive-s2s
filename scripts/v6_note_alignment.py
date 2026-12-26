import math
import re
from dataclasses import replace

from spoken_reasoning_numbers import integer_words

from adaptive_s2s.types import Transcript
from adaptive_s2s.word_focus import LEXICAL

INTEGER = re.compile(r"(?:0|[1-9][0-9]{0,2}|[1-9][0-9]{0,2}(?:,000|000))")


def lexical(surface):
    token = surface.strip().strip(".,!?;:\"()“”").replace("’", "'").lower()
    if re.search(r"(?:^|\s)[.,][0-9]", surface):
        return []
    if INTEGER.fullmatch(token):
        token = integer_words(int(token.replace(",", "")))
    if any(c.isdigit() for c in token):
        return []
    return LEXICAL.findall(token)


def align(wave, transcript, *, refine=None):
    if not transcript.words:
        return transcript
    if len(wave) <= 15 * 16000:
        return align_segment(wave, transcript, refine)
    words = transcript.words
    result = []
    start = 0
    for stop in range(1, len(words) + 1):
        last = words[stop - 1].end
        if stop < len(words) and words[stop].end - words[start].start <= 14 and words[stop].start - last < .75:
            continue
        left = max(0., words[start].start - .3)
        right = min(last + .3, len(wave) / 16000)
        if start:
            left = max(left, (words[start - 1].end + words[start].start) / 2)
        if stop < len(words):
            right = min(right, (last + words[stop].start) / 2)
        a, b = round(16000 * left), round(16000 * right)
        group = words[start:stop]
        start = stop
        if not 400 <= b - a <= 15 * 16000:
            result.extend(group)
            continue
        shifted = [replace(w, start=w.start - a / 16000, end=w.end - a / 16000) for w in group]
        part = replace(transcript, words=shifted)
        sub = align_segment(wave[a:b], part, refine)
        if part is sub:
            result.extend(group)
        else:
            result.extend(replace(w, start=w.start + a / 16000, end=w.end + a / 16000) for w in sub.words)
    return replace(transcript, words=result) if result != words else transcript


def align_segment(wave, transcript, refine):
    limit = len(wave) / 16000
    normalized, owners = [], []
    for i, word in enumerate(transcript.words):
        pieces = lexical(word.text)
        if not pieces or not 0 <= word.start <= word.end or (word.start + word.end) / 2 > limit:
            return transcript
        span = word.end - word.start
        for j, piece in enumerate(pieces):
            a = word.start + span * j / len(pieces)
            b = word.start + span * (j + 1) / len(pieces)
            if (a + b) / 2 > limit or (normalized and a + b < normalized[-1].start + normalized[-1].end):
                return transcript
            owners.append(i)
            normalized.append(replace(word, text=piece, start=a, end=b))
    if refine is None:
        from adaptive_s2s.delivery_words import refine_times
        refine = refine_times
    spoken = Transcript(" ".join(w.text for w in normalized), normalized, model=transcript.model)
    aligned = refine(wave, spoken).words
    if [w.text for w in aligned] != [w.text for w in normalized]:
        raise ValueError("Word identity changed during CTC alignment")
    if aligned == normalized:
        return transcript
    result = []
    previous = 0.
    for i, w in zip(owners, aligned, strict=True):
        if not previous <= w.start < w.end <= limit or not math.isfinite(w.end):
            raise ValueError("Invalid CTC interval")
        previous = w.end
        if len(result) == i:
            result.append(replace(transcript.words[i], start=w.start, end=w.end))
        else:
            result[-1].end = w.end
    return replace(transcript, words=result)


class PronouncedFocus:
    def __init__(self, head):
        self.head = head

    def attach(self, trace, hidden):
        rows = [{**w, "text": "".join(lexical(w["text"]))} for w in trace["words"]]
        spoken = {**trace, "words": rows}
        self.head.attach(spoken, hidden)
        trace["focus"] = spoken["focus"]
        for original, projected in zip(trace["words"], rows, strict=True):
            original.pop("focus_id", None)
            if "focus_id" in projected:
                original["focus_id"] = projected["focus_id"]
