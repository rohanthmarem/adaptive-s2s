from __future__ import annotations

import re
import unicodedata
import zipfile
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

TOKEN = re.compile(r"[^\W_]+(?:'[^\W_]+)*")


def terms(text):
    return frozenset(text.split())


FUNCTION = terms(
    "a an the of to on in into for at by and but as or with from than that which this those these if"
)
AUXILIARY = terms("am are is was were be being been do does did done doing have has had having")
SLOTS = {
    "who": "i we me us you he she him her they them who whom someone somebody anyone anybody nobody person people individual else speaker listener",
    "whose": "my mine your yours his her hers its our ours their theirs whose owner ownership possess possessive belong",
    "speaker": "i me mine my myself speaker",
    "addressee": "you your yours yourself yourselves addressee listener",
    "group": "we us our ours ourselves group together",
    "other": "they them their theirs themselves",
    "which": "this that these those which what one",
    "when": "when time date now today tomorrow yesterday tonight before after then later earlier soon already yet still again always ever never",
    "where": "where here there anywhere somewhere nowhere place location destination",
    "how many": "how many much number amount quantity count few fewer more most less least all every each any some none both neither either several only single zero one two three four five six seven eight nine ten eleven twelve",
    "whether": "do does did whether yes no never not nobody nothing nowhere neither nor deny negative positive true false actually indeed",
    "possibility": "can could may might able possible possibly perhaps ability permission",
    "necessity": "should must need ought required necessary obligation",
    "future": "will would future intend intention plan",
    "past": "did had was were previously past",
    "present": "am are is do does have has currently present",
    "how": "how manner way method",
    "why": "why reason purpose because",
    "degree": "degree extent very quite too so really extremely completely",
}
CLOSED = (
    terms("i we me us you he she it him her they them mine my our ours your yours his hers their theirs its")
    | AUXILIARY
    | FUNCTION
)
SUFFIXES = {
    "noun": (
        ("s", ""),
        ("ses", "s"),
        ("xes", "x"),
        ("zes", "z"),
        ("ches", "ch"),
        ("shes", "sh"),
        ("ies", "y"),
        ("men", "man"),
    ),
    "verb": (
        ("s", ""),
        ("ies", "y"),
        ("es", "e"),
        ("es", ""),
        ("ed", "e"),
        ("ed", ""),
        ("ing", "e"),
        ("ing", ""),
    ),
    "adj": (("er", ""), ("est", ""), ("er", "e"), ("est", "e")),
    "adv": (),
}
CONTRACTIONS = {"won't": "will", "can't": "can", "shan't": "shall"}
SUFFIX_AUX = {"'m": "am", "'re": "are", "'ve": "have", "'ll": "will", "'d": "would"}


def tokens(surface: str) -> tuple[str, ...]:
    text = unicodedata.normalize("NFKC", surface).casefold().replace("’", "'")
    result = []
    for token in TOKEN.findall(text):
        if token.endswith("n't"):
            result.extend((CONTRACTIONS.get(token, token[:-3]), "not"))
        elif token.endswith("'s"):
            result.append(token[:-2])
        else:
            base, _, ending = token.rpartition("'")
            if base and "'" + ending in SUFFIX_AUX:
                result.extend((base, SUFFIX_AUX["'" + ending]))
            else:
                result.append(token)
    return tuple(result)


@dataclass(frozen=True)
class Concepts:
    forms: frozenset[str]
    senses: frozenset[tuple[bytes, int]]
    relations: frozenset[tuple[bytes, int]]
    parents: frozenset[tuple[bytes, int]]
    domains: frozenset[int]
    slots: frozenset[str]


def lookup(index, lemma):
    key = lemma.encode() + b" "
    low, high = 0, len(index)
    while low < high:
        middle = (low + high) // 2
        start = max(low, index.rfind(b"\n", low, middle) + 1)
        end = index.find(b"\n", middle)
        if end < 0:
            end = len(index)
        if index.startswith(key, start):
            fields = index[start:end].split()
            return tuple(map(int, fields[-int(fields[2]) :]))
        if index[start : start + len(key)] < key:
            low = end + 1
        else:
            high = start
    return ()


class WordNet:
    def __init__(self, archive):
        self.concepts = lru_cache(maxsize=16384)(self._concepts)
        self.index = {}
        self.data = {}
        self.exceptions = {}
        with zipfile.ZipFile(archive) as z:
            for pos in SUFFIXES:
                self.index[pos] = z.read(f"oewn2025/index.{pos}")
                self.data[pos] = z.read(f"oewn2025/data.{pos}")
                entries = z.read(f"oewn2025/{pos}.exc").decode().splitlines()
                self.exceptions[pos] = {k: base for k, *base in map(str.split, entries)}

    def lemmas(self, word, pos):
        forms = [word]
        if word in self.exceptions[pos]:
            forms.extend(self.exceptions[pos][word])
        else:
            forms.extend(
                word[: -len(s)] + r for s, r in SUFFIXES[pos] if len(word) > len(s) and word.endswith(s)
            )
        for form in dict.fromkeys(forms):
            offsets = lookup(self.index[pos], form)
            if offsets:
                yield form, offsets

    def _concepts(self, word):
        forms, senses, relations, parents, domains = {word}, set(), set(), set(), set()
        if word not in CLOSED:
            for pos, data in self.data.items():
                for form, offsets in self.lemmas(word, pos):
                    forms.add(form)
                    for offset in offsets[:3]:
                        parts = data[offset : data.index(b"|", offset)].split()
                        senses.add((b"r" if pos == "adv" else pos[0].encode(), offset))
                        domain = int(parts[1])
                        if domain not in {0, 1, 2, 3, 26, 42, 44}:
                            domains.add(domain)
                        first = 4 + 2 * int(parts[3], 16)
                        for i in range(first + 1, first + 1 + 4 * int(parts[first]), 4):
                            kind, target, p = parts[i : i + 3]
                            if kind in (b"!", b"&", b"+", b"@", b"@i", b"^", b"\\"):
                                relation = (p, int(target))
                                relations.add(relation)
                                if kind in (b"@", b"@i"):
                                    parents.add(relation)
        slots = {slot for slot, values in SLOTS.items() if forms.intersection(values.split())}
        if word.isnumeric():
            slots.add("how many")
        return Concepts(*(frozenset(c) for c in (forms, senses, relations, parents, domains, slots)))

    def affinity(self, word, alternative):
        if word == alternative:
            return 1 if word in FUNCTION else 4
        a, b = self.concepts(word), self.concepts(alternative)
        if a.forms & b.forms or a.senses & b.senses:
            return 4
        if a.relations & b.senses or b.relations & a.senses:
            return 3
        if a.slots & b.slots or a.parents & b.parents:
            return 2
        return int(bool(a.domains & b.domains))


def top_occurrences(scores: Sequence[int | None]) -> tuple[int, ...]:
    available = [x for x in scores if x is not None]
    if any(type(x) is not int or not 1 <= x <= 255 for x in available):
        raise ValueError("Expected a v6 focus_id from 1 to 255")
    if len(set(available)) < 2:
        return ()
    peak = max(available)
    return tuple(i for i, x in enumerate(scores) if x == peak)


@dataclass(frozen=True)
class Evidence:
    differences: tuple[int, ...]
    center: bool

    def margin(self, focus: Sequence[int] = ()) -> int:
        n = len(self.differences)
        if not focus:
            return sum(self.differences)
        if len(set(focus)) != len(focus) or any(type(i) is not int or not 0 <= i < n for i in focus):
            raise ValueError("Focus must index unique observed word occurrences")
        foreground = sum(self.differences[i] for i in focus)
        if self.center:
            return n * foreground - len(focus) * sum(self.differences)
        return foreground

    def choose(self, focus: Sequence[int] = ()) -> int | None:
        diff = self.margin(focus)
        return None if diff == 0 else int(diff < 0)


def compare(
    words: Sequence[str], options: tuple[str, str], lexicon: WordNet | None = None, *, center=True
) -> Evidence:
    if (
        isinstance(options, str)
        or len(options) != 2
        or any(not isinstance(o, str) or not o.strip() for o in options)
    ):
        raise ValueError("Expected two readings")
    if isinstance(words, str) or any(not isinstance(w, str) or not w.strip() for w in words):
        raise ValueError("Expected ordered words")
    whole_left, whole_right = map(tokens, options)
    a, b = whole_left, whole_right
    if center:
        left, right = Counter(a), Counter(b)
        a, b = tuple(left - right), tuple(right - left)
    surfaces = tuple(tokens(w) for w in words)
    counts = Counter(surfaces)

    def support(i, candidates, full):
        highest = 0
        repeated = counts[surfaces[i]] > 1
        for w in surfaces[i]:
            for alt in candidates:
                value = lexicon.affinity(w, alt) if lexicon is not None else int(w == alt)
                highest = max(highest, value)
            if center and repeated:
                for j, x in enumerate(full):
                    if x != w:
                        continue
                    neighbor = sum(
                        0 <= i + k < len(surfaces)
                        and 0 <= j + k < len(full)
                        and full[j + k] in surfaces[i + k]
                        for k in (-1, 1)
                    )
                    if neighbor:
                        highest = max(highest, neighbor + (4 if lexicon else 1))
        return highest

    return Evidence(
        tuple(support(i, a, whole_left) - support(i, b, whole_right) for i in range(len(words))), center
    )


def interpret(
    words: Sequence[str],
    focus_ids: Sequence[int | None],
    options: tuple[str, str],
    lexicon: WordNet,
    *,
    gap: int | None = None,
) -> int | None:
    if len(words) != len(focus_ids):
        raise ValueError("Each occurrence needs its own score or None")
    focus = top_occurrences(focus_ids)
    if not focus or (gap is not None and not clears_gap(focus_ids, gap)):
        return None
    return compare(words, options, lexicon).choose(focus)


def clears_gap(focus_ids, gap):
    if type(gap) is not int or not 0 <= gap <= 254:
        raise ValueError("Expected a byte difference")
    ranked = sorted((x for x in focus_ids if x is not None), reverse=True)
    return len(ranked) >= 2 and ranked[0] - ranked[1] > gap
