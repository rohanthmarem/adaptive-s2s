from __future__ import annotations

import random
import re
from collections import defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher

import numpy as np

from scripts.ears_focus_data import TERMINAL, Prompt, fingerprint
from scripts.ears_focus_language import (
    FUNCTION,
    clip_slot,
    correction_slot,
    lexical_scores,
    locate,
    missing_slot,
    positive,
    quoted,
    recover_span,
    tokens,
)

ROLES = (
    "primary", "baseline", "silent", "shuffled", "lexical", "energy", "acoustic",
    "gamma", "timing", "matched_timing", "tick_primary", "tick_matched_timing", "shifted",
)
SEED = 12271035


def generator(*parts):
    return random.Random(fingerprint([SEED, *parts]))


def derange(queries):
    buckets = defaultdict(list)
    for query in queries:
        buckets[query.task].append(query.key)
    result = {}
    for task, keys in buckets.items():
        if len(keys) < 2 or len(set(keys)) != len(keys):
            raise ValueError("Expected distinct within-task donors")
        generator("shuffle", task).shuffle(keys)
        result.update(zip(keys, keys[1:] + keys[:1], strict=True))
    return result


def normalized_codes(values):
    x = np.asarray(values, dtype=float)
    if x.size < 2 or x.min() <= 0 or x.max() > 255:
        return None
    return np.clip((x - np.median(x)) / max(36., np.std(x)), -2.5, 2.5)


def views(clip):
    words = tuple(clip.get("words", ()))
    result = {"lexical": lexical_scores(words)} if words else {}
    for key, values in clip.get("acoustic", {}).items():
        result[key] = np.asarray(values, dtype=float)
    for key, blend in (("gamma", "primary"), ("timing", "matched_timing"),
                       ("tick_gamma", "tick_primary"), ("tick_timing", "tick_matched_timing")):
        cue = normalized_codes(clip.get(key, []))
        if cue is None:
            continue
        result[key] = cue
        support = clip.get("tick_acoustic") if key.startswith("tick_") else result.get("acoustic")
        if support is not None:
            result[blend] = .55 * cue + .45 * np.asarray(support)
    if any(v.shape != (len(words),) or not np.isfinite(v).all() for v in result.values()):
        raise ValueError("Nonfinite or mismatched word evidence")
    return result


def relative(scores, span):
    a, b, _ = span
    target = scores[a:b].max()
    other = np.r_[scores[:a], scores[b:]]
    if not len(other):
        return None
    gap = target - other.max()
    return float(.55 * (target - other.mean()) + .45 * gap), float(gap)


def comparison_anchors(words, spans):
    remainder = [[(word, i) for i, word in enumerate(part) if not a <= i < b]
                 for part, (a, b, _) in zip(words, spans, strict=True)]
    sequences = [[word for word, _ in row] for row in remainder]
    direct = SequenceMatcher(None, *sequences, autojunk=False).get_matching_blocks()
    reverse = SequenceMatcher(None, *sequences[::-1], autojunk=False).get_matching_blocks()
    pairs = {(a + i, b + i) for a, b, n in direct for i in range(n)}
    pairs.intersection_update((a + i, b + i) for b, a, n in reverse for i in range(n))
    return [(remainder[0][i][1], remainder[1][j][1]) for i, j in sorted(pairs)]


def compare(differences, anchors, scores, spans):
    (left, gap1), (right, gap2) = differences
    delta = left - right
    if len(anchors) >= 2:
        background = [scores[0][i] - scores[1][j] for i, j in anchors]
        peaks = [v[a:b].max() for v, (a, b, _) in zip(scores, spans, strict=True)]
        delta = .68 * delta + .32 * (peaks[0] - peaks[1] - np.median(background))
    same_peak = min(gap1, gap2) > .25
    both_background = max(gap1, gap2) < -.65
    margin = .95 if both_background or same_peak else .48
    if abs(delta) <= margin:
        return 0
    return 1 if delta > 0 else 2


def lexical_ending(task, words):
    if not words:
        return None
    if task == "query_or_confirm":
        return words[0] in {"where", "when", "who", "what", "why", "how", "did", "do", "does", "can", "could",
                            "would", "was", "were", "is", "are", "have", "has"} or words[-1] in {"right", "correct"}
    if words[-1] in {"and", "then", "next", "plus"}:
        return True
    if words[-1] in {"it", "done", "all", "finished"}:
        return False
    return None


@dataclass(frozen=True)
class Decision:
    index: int
    fallback: str | None = None


class Decoder:
    def __init__(self, query: Prompt, clips, encoder=None):
        self.query = query
        self.clips = clips
        self.words = [tuple(clip.get("words", ())) for clip in clips]
        self.cues = [views(clip) for clip in clips]
        self.issue = self.prepare(encoder)

    def prepare(self, encoder):
        q = self.query
        if len(self.clips) != q.count:
            return "missing_clip"
        if q.task in TERMINAL:
            return None
        if not all(self.words):
            return "no_recognized_words"
        words = self.words[0]
        if q.task == "emphasis_clip":
            target = quoted(q.question)
            self.spans = [locate(part, target) for part in self.words]
            for i in range(2):
                if not self.spans[i]:
                    self.spans[i] = recover_span(self.words[1 - i], self.words[i], self.spans[1 - i])
            if not all(self.spans):
                return "target_not_located"
            self.anchors = comparison_anchors(self.words, self.spans)
            self.mapping = [clip_slot(option) for option in q.options]
            if set(self.mapping) != {0, 1, 2}:
                return "unmapped_options"
        elif q.task == "stressed_word":
            self.spans = [locate(words, quoted(option)) for option in q.options]
            if not any(self.spans):
                return "no_options_located"
        elif q.task == "correction_slot":
            self.mapping = correction_slot(words, list(map(tokens, q.options)), encoder)
        elif q.task == "focus_fit_context":
            self.mapping = missing_slot(words, [tokens(q.context)])
        elif q.task == "focus_fit":
            self.mapping = missing_slot(words, list(map(tokens, q.options)))
        else:
            raise ValueError("Unregistered task")
        return None

    def fallback(self, reason, pool=None):
        options = list(range(len(self.query.options))) if pool is None else list(pool)
        return Decision(int(generator("fallback", self.query.key).choice(options)), reason)

    def choose(self, values):
        best = np.flatnonzero(np.isclose(values, np.max(values), atol=1e-8, rtol=0))
        return Decision(int(best[0])) if len(best) == 1 else self.fallback("equal_scores", best)

    def binary(self, event):
        labels = [value.casefold().strip(".! ") for value in self.query.options]
        yes = positive(self.query)
        if set(labels) != {"yes", "no"} or yes is None:
            return self.fallback("unmapped_options")
        return Decision(labels.index("yes" if bool(event) == yes else "no"))

    def ending(self, role):
        task = self.query.task
        if role == "lexical":
            result = lexical_ending(task, self.words[0])
            return self.fallback("no_lexical_boundary") if result is None else self.binary(result)
        kind = "question" if task == "query_or_confirm" else "continuation"
        source = {"baseline": "simple", "energy": "energy"}.get(role, kind)
        margin = self.clips[0].get("ending", {}).get(source)
        if margin is None or not np.isfinite(margin):
            return self.fallback("no_terminal_contour")
        return self.binary(margin > 0)

    def predict(self, role):
        if role not in ROLES:
            raise ValueError("Unregistered role")
        if role == "silent":
            return self.fallback("silent")
        if self.issue:
            return self.fallback(self.issue)
        q = self.query
        if q.task in TERMINAL:
            return self.ending(role)
        view = "primary" if role in {"shifted", "shuffled"} else role
        if any(view not in cue for cue in self.cues):
            return self.fallback("missing_word_cue")
        values = [cue[view] for cue in self.cues]
        if role == "shifted":
            if any(len(v) < 2 for v in values):
                return self.fallback("no_shift")
            values = [np.roll(v, generator("shift", q.key, i).randrange(1, len(v))) for i, v in enumerate(values)]
        if q.task == "emphasis_clip":
            differences = [relative(v, span) for v, span in zip(values, self.spans, strict=True)]
            if None in differences:
                return self.fallback("no_comparator")
            anchors = self.anchors if role not in {"baseline", "energy", "lexical"} else ()
            selected = compare(differences, anchors, values, self.spans)
            polarity = re.sub(r'["“][^"”]+["”]', "", q.question.casefold())
            if selected and re.search(r"\b(less|weaker|plainly|lighter)\b", polarity):
                selected = 3 - selected
            return Decision(self.mapping.index(selected))
        scores = values[0]
        if q.task == "stressed_word":
            candidates = np.full(len(q.options), -np.inf)
            for i, span in enumerate(self.spans):
                if span:
                    a, b, certainty = span
                    candidates[i] = scores[a:b].max() - .38 * (1 - certainty)
            return self.choose(candidates)
        content = np.asarray([word not in FUNCTION for word in self.words[0]])
        evidence = scores + .22 * content
        weights = np.exp(3.1 * (evidence - evidence.max()))
        value = self.mapping @ (weights / weights.sum())
        if q.task == "focus_fit_context":
            return self.binary(value > 0.)
        return self.choose(value)
