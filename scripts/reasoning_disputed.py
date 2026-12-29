from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass
from statistics import median

from scripts.reasoning_audio_repair.common import ROOT, check_id, pin, require
from scripts.reasoning_direct_store import read


PROTOCOL = ROOT / "experiments/reasoning/disputed/protocol.json"
PLAN = read(PROTOCOL)
SOURCE = PLAN["source"]
WORK = ROOT / PLAN["isolation"]["workspace"]
DIGITS = "zero one two three four five six seven eight nine".split()
WORD = re.compile(r"(?<![\w'’])[A-Za-z]+(?:'[A-Za-z]+)*(?![\w'’])|(?<!\w)[0-9]+(?!\w)")


@dataclass(frozen=True)
class Utterance:
    role: str
    pcm: str | None
    text: str
    probabilities: tuple[float, ...]


@dataclass(frozen=True)
class Quote:
    turn: int
    start: int
    surface: str
    spoken: str


@dataclass(frozen=True)
class Target:
    turn: int
    pcm: str
    candidates: tuple[Quote, ...]


def row_key(ordinal):
    require(type(ordinal) is int and 0 <= ordinal < SOURCE["rows"], "ordinal")
    return pin([PLAN["study"], SOURCE["sha256"], ordinal])


def pronunciation(word):
    if word.isdecimal():
        return " ".join(DIGITS[int(char)] for char in word)
    return word.lower()


def quote_tokens(text):
    for token in WORD.finditer(text):
        if token.group().isdecimal():
            before = text[max(0, token.start() - 2):token.start()]
            after = text[token.end():token.end() + 2]
            if re.search(r"[-−+/$£€:]$|\d[.,]$", before) or re.match(r"[-−+/%:]|[.,]\d", after):
                continue
        yield token


def quotes(earlier, current):
    budget = PLAN["proposal"]
    heard = " " + " ".join(pronunciation(w.group()) for w in quote_tokens(current)) + " "
    found = {}
    for number in range(len(earlier) - 1, -1, -1):
        source = earlier[number]
        if source.role != "user" or not source.pcm:
            continue
        tokens = list(quote_tokens(source.text))
        for end in range(len(tokens), 0, -1):
            for start in range(max(0, end - 3), end):
                span = tokens[start:end]
                left, right = span[0].start(), span[-1].end()
                surface = source.text[left:right]
                if len(surface) > budget["max_quote_chars"]:
                    continue
                if any(not source.text[a.end():b.start()].isspace() for a, b in zip(span, span[1:])):
                    continue
                if sum(c.isalpha() for c in surface) < 4 and not any(c.isdecimal() for c in surface):
                    continue
                spoken = " ".join(pronunciation(t.group()) for t in span)
                if " " + spoken + " " not in heard:
                    found.setdefault(spoken, Quote(number + 1, left, surface, spoken))
                if len(found) == budget["max_candidates"]:
                    return tuple(found.values())
    return tuple(found.values())


def propose(turns):
    ranked = []
    for i, turn in enumerate(turns):
        if turn.role != "user" or turn.pcm is None:
            continue
        check_id(turn.pcm)
        require(bool(turn.probabilities) == bool(turn.text.strip()), "asr_word_presence")
        require(all(type(p) in (float, int) and math.isfinite(p) and 0 <= p <= 1 for p in turn.probabilities),
                "asr_probability")
        ranked.append((min(turn.probabilities, default=0.0), -i))
    for _, negative_index in sorted(ranked):
        index = -negative_index
        current = turns[index]
        candidates = quotes(turns[:index], current.text)
        if candidates:
            return Target(index + 1, current.pcm, candidates)
    return None


def match_flags(candidates, hits, nonblank_frames, *, audible, aligned):
    require(type(audible) is bool and type(aligned) is bool, "acoustic_state")
    spoken = {quote.spoken for quote in candidates}
    supported = set()
    for text, start, end in hits:
        require(text in spoken and type(start) is int and type(end) is int
                and 0 <= start <= end < len(nonblank_frames), "spotter_output")
        if audible and aligned and any(nonblank_frames[start:end + 1]):
            supported.add(text)
    return tuple(q.spoken in supported for q in candidates)


def evidence(target, greedy, verified, donor):
    if target is None:
        require(greedy is verified is donor is None, "evidence_without_target")
        return dict.fromkeys(PLAN["arms"])
    require(type(greedy) is str and target.candidates and all(0 < q.turn < target.turn for q in target.candidates),
            "target_evidence")
    quotes_only = {"target_turn": target.turn,
                   "earlier_quotes": tuple((q.turn, q.surface) for q in target.candidates)}
    unknown = (False,) * len(target.candidates)

    def with_flags(flags):
        require(len(flags) == len(unknown) and all(type(flag) is bool for flag in flags), "marker_mask")
        return {**quotes_only, "second_asr": greedy, "acoustic_hits": tuple(map(int, flags))}

    return {"history": None, "no_audio": None, "quotes": quotes_only, "greedy": with_flags(unknown),
            "verified": with_flags(verified), "donor": with_flags(unknown if donor is None else donor)}


def components(rows, *, dialogues=None, donors=None):
    require(rows and (dialogues is None or set(dialogues) == set(rows)), "component_coverage")
    parents = {key: key for key in rows}

    def root(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    def join(a, b):
        x, y = sorted([root(a), root(b)])
        parents[y] = x

    owner = {}
    for key, clips in rows.items():
        require(clips, "no_audio")
        for clip in clips:
            join(key, owner.setdefault(("pcm", check_id(clip)), key))
        if dialogues is not None:
            join(key, owner.setdefault(("dialogue", check_id(dialogues[key])), key))
    for recipient, donor in (donors or {}).items():
        require(recipient in rows and donor in rows and recipient != donor, "donor_identity")
        join(recipient, donor)
    return {key: root(key) for key in rows}


def donor_map(groups, target_frames):
    members = defaultdict(list)
    for key, frames in target_frames.items():
        require(key in groups and type(frames) is int and frames > 0, "target_frames")
        members[groups[key]].append(key)
    if len(members) < 2:
        return {}
    order = sorted(members, key=lambda g: (median(target_frames[k] for k in members[g]), g))
    pairs = [order[i:i + 2] for i in range(0, len(order), 2)]
    if len(pairs[-1]) == 1:
        last = pairs.pop()
        pairs[-1].extend(last)
    donors = {}
    for block in pairs:
        for source, destination in zip(block, block[1:] + block[:1]):
            for key in members[source]:
                donors[key] = min(members[destination], key=lambda k: (abs(target_frames[k] - target_frames[key]), k))
    require(set(donors) == set(target_frames) and all(groups[k] != groups[v] for k, v in donors.items()),
            "donor_coverage")
    return donors


def original_order(probs, *, reverse):
    require(len(probs) >= 2 and all(type(p) in (int, float) and math.isfinite(p) and 0 <= p <= 1 for p in probs)
            and abs(math.fsum(probs) - 1) <= 0.001, "invalid_probabilities")
    return tuple(reversed(probs)) if reverse else tuple(probs)


def unique_choice(probs):
    if probs is None:
        return None
    best = max(probs)
    return probs.index(best) if probs.count(best) == 1 else None
