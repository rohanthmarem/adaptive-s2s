import re
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, replace
from functools import cached_property
from heapq import heapify, heappop, heappush
from math import log, sqrt

if __package__:
    from .reasoning_note_units import Utterance, header, integer, segment_note
else:
    from reasoning_note_units import Utterance, header, integer, segment_note

IGNORE = frozenset(
    """
a about above after again all am an and any are as at be because been before being
below between both but by can could did do does doing down during each few for from
further had has have having he her here hers herself him himself his how i if in
into is it its itself just may me might more most must my myself of off on once
only or other our ours ourselves out over own same she should so some such than
that the their theirs them themselves then there these they this those through
to too under until up very was we were what when where which while who whom why
will with would you your yours yourself yourselves
actually also er erm get got i’d i'm it's kind like oh okay really right something
sort that's uh um well yeah you’re
""".replace("’", "'").split()
)

WORDS = re.compile(r"[^\W_]+(?:'[^\W_]+)?")
BASIC = ("latest", "uniform", "length", "speaker", "keyword", "bm25", "passage")


@dataclass(frozen=True, slots=True)
class Mix:
    direct: float
    speaker: float
    maturity: float
    cost_power: float = 0
    diversity: float = 0


MIXES = {
    "local": Mix(0.40, 0, 8),
    "joint": Mix(0.40, 2, 8),
    "near": Mix(0.18, 2, 8),
    "direct": Mix(0.75, 2, 8),
    "concise": Mix(0.4, 2, 4, 0.3),
    "spread": Mix(0.4, 2, 8, 0.12, 0.35),
}


def words(text):
    return tuple(
        t.removesuffix("'s") for t in WORDS.findall(text.casefold().replace("’", "'"))
    )


def stem(t):
    if t.endswith("ies") and len(t) > 5:
        return t[:-3] + "y"
    if t.endswith("s") and len(t) > 4 and not t.endswith(("is", "us", "ss", "ous")):
        t = t[:-1]
    for suffix in ("ing", "ed"):
        if t.endswith(suffix) and len(t) - len(suffix) >= 4:
            t = t[: -len(suffix)]
            if t[-1] == t[-2] and t[-1] in "dgmnprt":
                t = t[:-1]
            break
    return t


def terms(tokens):
    return tuple(stem(t) for t in tokens if t not in IGNORE and len(t) > 1)


def uniform(n):
    todo = deque([(0, n)])
    while todo:
        start, end = todo.popleft()
        if start < end:
            mid = (start + end) // 2
            yield mid
            todo.extend(((start, mid), (mid + 1, end)))


class Lexicon:
    def __init__(self, docs):
        self.n = len(docs)
        self.postings = defaultdict(list)
        avg = sum(map(len, docs)) / max(1, self.n) or 1
        for i, doc in enumerate(docs):
            k = 1.2 * (0.25 + 0.75 * len(doc) / avg)
            for t, count in Counter(doc).items():
                self.postings[t].append((i, 2.2 * count / (k + count)))

    def idf(self, t):
        return log((self.n + 1) / (len(self.postings.get(t, ())) + 0.5))

    def match(self, query):
        score = [0.0] * self.n
        overlap = [0] * self.n
        for t in dict.fromkeys(query):
            weight = self.idf(t)
            for i, factor in self.postings.get(t, ()):
                score[i] += weight * factor
                overlap[i] += 1
        return score, overlap


class Corpus:
    def __init__(self, units, anonymous=False):
        self.units = tuple(replace(u, speaker=None) if anonymous else u for u in units)
        self.n = len(self.units)
        self.anonymous = anonymous
        self.people = tuple(None if anonymous else u.speaker for u in self.units)
        self.names = {p: words(p) for p in self.people if p}
        raw = [words(u.text) for u in self.units]
        self.length = [len(seq) for seq in raw]
        self.text = [terms(seq) for seq in raw]
        self.lexical = Lexicon(self.text)
        speaker_terms = {p: terms(name) for p, name in self.names.items()}
        self.docs = [
            doc + speaker_terms.get(p, ())
            for doc, p in zip(self.text, self.people, strict=True)
        ]
        self.all = Lexicon(self.docs) if self.names else self.lexical
        self.long = sorted(range(self.n), key=self.length.__getitem__, reverse=True)
        self.width = min(5, self.n)

    @cached_property
    def passages(self):
        k = self.width
        return Lexicon(
            [sum(self.docs[i : i + k], ()) for i in range(max(0, self.n - k + 1))]
            if k
            else []
        )

    def query(self, question):
        return Query(self, question)


class Query:
    def __init__(self, index, question):
        self.index = index
        self.raw = words(question)
        self.terms = terms(self.raw)

    @cached_property
    def speakers(self):
        positions = set()
        names = set()
        for person, label in self.index.names.items():
            if not label or (len(label) == 1 and label[0] in IGNORE):
                continue
            n = len(label)
            for i in range(len(self.raw) - n + 1):
                if self.raw[i : i + n] == label:
                    names.add(person)
                    positions.update(range(i, i + n))
        topic = terms(w for i, w in enumerate(self.raw) if i not in positions)
        return names, topic

    @cached_property
    def matching(self):
        return self.index.all.match(self.terms)

    @cached_property
    def context(self):
        index = self.index
        names, topic = self.speakers
        lex = index.lexical
        direct, _ = lex.match(topic)
        nearby = [0.0] * index.n
        covered = [0.0] * index.n
        tally = 0.0
        for term in dict.fromkeys(topic):
            docs = lex.postings.get(term, ())
            idf = lex.idf(term)
            tally += min(idf, 4)
            support = {}
            for i, _ in docs:
                for j in range(max(0, i - 5), min(index.n, i + 6)):
                    support[j] = max(support.get(j, 0.0), 1 - abs(i - j) / 7)
            for j, strength in support.items():
                nearby[j] += idf * strength
                covered[j] += min(idf, 4)
        confidence = max(covered, default=0) / tally if tally else 0.0
        if names and index.n:
            confidence = (confidence * len(topic) + 1) / (len(topic) + 1)
        return direct, nearby, confidence

    def prior(self, method):
        index = self.index
        match method:
            case "latest":
                return range(index.n - 1, -1, -1)
            case "uniform":
                return uniform(index.n)
            case "length":
                return index.long
            case "speaker":
                return sorted(
                    index.long,
                    key=lambda i: index.people[i] in self.speakers[0],
                    reverse=True,
                )
            case "keyword":
                _, hits = self.matching
                return sorted(
                    index.long,
                    key=lambda i: (hits[i], hits[i] / sqrt(max(1, index.length[i]))),
                    reverse=True,
                )
            case "bm25":
                return sorted(
                    index.long, key=self.matching[0].__getitem__, reverse=True
                )
        raise ValueError("Unknown baseline")

    def utility(self, mix, counts):
        index = self.index
        names, _ = self.speakers
        direct, nearby, _ = self.context
        values = []
        for i, n in enumerate(index.length):
            relevance = mix.direct * direct[i] + (1 - mix.direct) * nearby[i]
            prior = n / (n + mix.maturity)
            role = 1 + mix.speaker * (index.people[i] in names)
            value = (0.05 + relevance) * prior * role
            values.append(value / counts[i] ** mix.cost_power)
        return values

    def cover(self, values, strength, counts, room):
        heap = [(-x, i) for i, x in enumerate(values)]
        heapify(heap)
        terms_here = set(self.speakers[1])
        count = Counter()
        seen = set()
        chosen = []
        while heap and room > 0:
            _, i = heappop(heap)
            if counts[i] > room:
                continue
            signature = self.index.text[i]
            matched = terms_here.intersection(signature)
            novelty = sum(1 / (1 + count[t]) for t in sorted(matched)) / max(
                1, len(matched)
            )
            value = values[i] * (1 - strength * (1 - novelty))
            if signature in seen:
                value *= 0.1
            if heap and (-value, i) > heap[0]:
                heappush(heap, (-value, i))
                continue
            seen.add(signature)
            count.update(matched)
            chosen.append(i)
            room -= counts[i]
        return tuple(sorted(chosen))

    def passage(self, counts, room):
        selected = set()
        scores, _ = self.index.passages.match(self.terms)
        for i in sorted(range(len(scores)), key=scores.__getitem__, reverse=True):
            if scores[i] <= 0:
                break
            additional = set(range(i, i + self.index.width)) - selected
            cost = sum(counts[j] for j in additional)
            if cost <= room:
                selected.update(additional)
                room -= cost
        extra, _ = fill(
            (i for i in self.prior("bm25") if i not in selected), counts, room
        )
        return tuple(sorted(selected.union(extra)))

    def pack(self, method, counts, room):
        if room <= 0 or not counts:
            return ()
        if method == "passage":
            return self.passage(counts, room)
        if method in MIXES:
            mix = MIXES[method]
            values = self.utility(mix, counts)
            if mix.diversity:
                return self.cover(values, mix.diversity, counts, room)
            order = sorted(range(len(values)), key=values.__getitem__, reverse=True)
        else:
            order = self.prior(method)
        return fill(order, counts, room, contiguous=method == "latest")[0]


def fill(order, counts, room, contiguous=False):
    chosen = []
    for i in order:
        if counts[i] <= room:
            chosen.append(i)
            room -= counts[i]
        elif contiguous:
            break
        if not room:
            break
    return tuple(sorted(chosen)), room


@dataclass(frozen=True, slots=True)
class Excerpts:
    status: str
    content: str
    ids: tuple[int, ...]
    sources: tuple[Utterance, ...]
    tokens: int
    confidence: float


class NoteIndex:
    def __init__(self, units, *, token_count, anonymous=False):
        self.index = Corpus(units, anonymous)
        self.timed = bool(self.index.n and self.index.units[0].start_ms is not None)
        if any((u.start_ms is not None) != self.timed for u in self.index.units):
            raise ValueError("Mixed source clocks")
        self.token_count = token_count
        self.lines = tuple(
            u.render(i, anonymous=anonymous) for i, u in enumerate(self.index.units)
        )
        self.costs = tuple(token_count(row) for row in self.lines)
        if any(not integer(c) or c == 0 for c in self.costs):
            raise ValueError("Invalid token count")

    @classmethod
    def from_note(cls, note, *, token_count, as_of_ms=None, anonymous=False):
        return cls(
            segment_note(note, as_of_ms=as_of_ms),
            token_count=token_count,
            anonymous=anonymous,
        )

    def select(self, question, *, budget=512, method="joint", threshold=0.0):
        if (
            not integer(budget)
            or not 0 <= threshold <= 1
            or method not in (*BASIC, *MIXES)
        ):
            raise ValueError("Invalid retrieval configuration")
        intro = header(question, timed=self.timed)
        base = self.token_count(intro)
        if not integer(base) or base < 1:
            raise ValueError("Invalid header cost")
        if base > budget:
            return Excerpts("question_too_long", "", (), (), 0, 0.0)
        if not self.index.n:
            return Excerpts("no_observations", "", (), (), 0, 0.0)
        query = self.index.query(question)
        confidence = query.context[2]
        if confidence < threshold:
            return Excerpts("weak_overlap", "", (), (), 0, confidence)
        selected = query.pack(method, self.costs, budget - base)
        if not selected:
            return Excerpts("no_unit_fits", "", (), (), 0, confidence)
        content = intro + "".join(self.lines[i] for i in selected)
        used = base + sum(self.costs[i] for i in selected)
        if self.token_count(content) != used:
            raise ValueError("Nonadditive tokenizer")
        units = tuple(self.index.units[i] for i in selected)
        return Excerpts("retrieved", content, selected, units, used, confidence)
