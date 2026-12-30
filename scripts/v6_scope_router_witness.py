from collections import Counter, defaultdict
from itertools import combinations


EXPECTED = {"rows": 4096, "canonical": 2560, "flips": 1536, "cue_pairs": 1280}


def sentences(text):
    if not isinstance(text, str) or not text.endswith(".") or "\n" in text:
        raise ValueError("Expected a complete single-line history")
    parts = tuple(part + "." for part in text[:-1].split(". "))
    if (
        any(not p[:-1] or p[:-1].strip() != p[:-1] or "." in p[:-1] for p in parts)
        or len(set(parts)) != len(parts)
    ):
        raise ValueError("Ambiguous or duplicate sentences")
    return parts


def graph(rows, labels):
    if not rows or len(rows) != len(labels) or len(set(rows)) != len(rows):
        raise ValueError("Missing or duplicate training inputs")
    nodes = {}
    keys = []
    for (slots, request, cue), target in zip(rows, labels, strict=True):
        if (
            len(set(slots)) != len(slots) or not slots or not all(slots) or not request
            or type(cue) is not int or cue not in (0, 1) or type(target) is not bool
        ):
            raise ValueError("Expected distinct whole sentences and binary train rows")
        key = (tuple(sorted(slots)), request, cue)
        if nodes.setdefault(key, target) != target:
            raise ValueError("Order permutations carry different targets")
        keys.append(key)

    buckets = defaultdict(list)
    for key in nodes:
        ordered, request, cue = key
        for j, changed in enumerate(ordered):
            signature = ordered[:j] + ordered[j + 1:], request, cue
            buckets[signature].append((key, changed))

    support = defaultdict(set)
    edges = set()
    for bucket in buckets.values():
        for (left, before), (right, after) in combinations(bucket, 2):
            if nodes[left] == nodes[right]:
                continue
            support[left].add(before)
            support[right].add(after)
            edges.add((left, right))
    if not all(len(support[key]) == 1 for key in nodes):
        raise ValueError("Missing or ambiguous action-changing witness")
    for slots, request, code in nodes:
        other = (slots, request, 1 - code)
        if other not in nodes or support[slots, request, code] != support[other]:
            raise ValueError("Missing or inconsistent support across cue twins")
    indices = [key[0].index(next(iter(support[key]))) for key in keys]
    stats = {
        "rows": len(keys), "canonical": len(nodes), "flips": len(edges),
        "cue_pairs": len(nodes) // 2,
    }
    return indices, edges, stats


def audit(rows, target, shuffled):
    selected, edges, result = graph(rows, target)
    control, other, check = graph(rows, shuffled)
    if result != EXPECTED or selected != control or edges != other or check != result:
        raise ValueError(f"Unregistered support graph or changed control witnesses {result} {check}")
    if (
        Counter(target) != {False: 2048, True: 2048}
        or Counter(shuffled) != Counter(target)
        or sum(a != b for a, b in zip(target, shuffled, strict=True)) != 1536
    ):
        raise ValueError("Unexpected scope polarity control")
    return selected, result
