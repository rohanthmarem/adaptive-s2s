from dataclasses import dataclass
from fractions import Fraction

from policy_iud.catalog import words


def edits(reference, heard):
    rows = [list(range(len(heard) + 1))]
    for i, expected in enumerate(reference, 1):
        prev = rows[-1]
        row = [i]
        for j, actual in enumerate(heard):
            row.append(min(prev[j] + (expected != actual), prev[j + 1] + 1, row[-1] + 1))
        rows.append(row)
    return rows


def correspondence(reference, heard):
    cost = edits(reference, heard)
    mapping = [None] * len(reference)
    i, j = len(reference), len(heard)
    while i or j:
        if i and j and cost[i][j] == cost[i - 1][j - 1] + (reference[i - 1] != heard[j - 1]):
            i -= 1
            j -= 1
            mapping[i] = j
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return tuple(mapping)


def retrieve(heard, catalog):
    if not heard:
        return None
    ranked = []
    for key, entry in catalog.items():
        ref = entry["words"]
        distance = Fraction(edits(ref, heard)[-1][-1], max(len(ref), len(heard)))
        ranked.append((distance, key))
    ranked.sort()
    if not ranked or ranked[0][0] > Fraction(2, 5) or len(ranked) > 1 and ranked[0][0] == ranked[1][0]:
        return None
    return ranked[0][1]


def between(mapping, start, stop, n):
    left = next((k + 1 for k in reversed(mapping[:start]) if k is not None), 0)
    right = next((k for k in mapping[stop:] if k is not None), n)
    return left, right


def split_edits(entry, tokens):
    common = entry["words"]
    mapping = correspondence(common, tokens)
    result = []
    for i, (start, stop) in enumerate(entry["entities"]):
        next_start = entry["entities"][i + 1][0] if i + 1 < len(entry["entities"]) else len(common)
        before, after = between(mapping, stop, next_start, len(tokens))
        relation = tokens[before:after]
        changed = edits(common[stop:next_start], relation)[-1][-1]
        clause = sum(t in {"that", "which", "who", "whose", "is", "are", "already", "currently"} for t in relation)
        result.append((sum(k is None for k in mapping[start:stop]),
                       sum(tokens[k] != word for k, word in zip(mapping[start:stop], common[start:stop]) if k is not None),
                       changed, clause))
    return result


def edit_boundaries(entry):
    first, second = [split_edits(entry, words(option["plan"])) for option in entry["options"]]
    return [(b[3] - a[3]) + 0.25 * (b[2] - a[2]) for a, b in zip(first, second, strict=True)]


@dataclass(frozen=True)
class Selection:
    key: str
    tokens: tuple
    mapping: tuple
    spans: tuple
    status: str

    @property
    def valid(self):
        return self.status == "ok"


def aligned(key, tokens, mapping, times):
    if not times:
        return Selection(key, tokens, mapping, (), "timing")
    if len(times) != len(tokens) or any(a < 0 or a >= b for a, b in times):
        raise ValueError("Misassigned intervals")
    return Selection(key, tokens, mapping, tuple(times), "ok")


def recognize(text, catalog, align):
    tokens = words(text)
    key = retrieve(tokens, catalog)
    if key is None:
        return Selection("", tokens, (), (), "unresolved" if tokens else "empty")
    mapping = correspondence(catalog[key]["words"], tokens)
    return aligned(key, tokens, mapping, align(tokens))


def reference(key, catalog, times):
    tokens = tuple(catalog[key]["words"])
    return aligned(key, tokens, tuple(range(len(tokens))), times)
