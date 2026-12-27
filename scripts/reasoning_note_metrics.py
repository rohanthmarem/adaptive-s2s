import itertools
import random
from collections import Counter, defaultdict
from statistics import fmean

from reasoning_note_archive import require
from reasoning_note_retrieve import terms, words


class Table:
    def __init__(self):
        self.counts = Counter()
        self.totals = defaultdict(Counter)

    def add(self, key, item):
        self.totals[key].update(item)
        self.counts[key] += 1

    def summary(self):
        return {
            key: {name: value / self.counts[key] for name, value in stats.items()}
            for key, stats in self.totals.items()
        }


def reference_f1(gold, chosen):
    return (
        2 * len(gold.intersection(chosen)) / (len(gold) + len(chosen))
        if gold or chosen
        else 0.0
    )


def ratio(a, b):
    return a / b if b else 0.0


def metrics(gold, selection, costs, question, budget, mode, visible):
    selected = set(selection)
    require(
        len(selected) == len(selection)
        and list(selection) == sorted(selected)
        and all(0 <= i < visible for i in selected),
        "Invalid indices",
    )
    core = {i for i in gold.core if i < visible}
    hits = core & selected
    weighted = costs["text"]
    counts = costs[mode]
    intro = costs["header"][question]
    cost = sum(counts[i] for i in selected)
    require(not selected or intro + cost <= budget, "Budget violation")
    raw = sum(weighted[i] for i in selected)
    matched = sum(weighted[i] for i in hits)
    fit = 0
    remaining = budget - intro
    for charge in sorted(counts[i] for i in core):
        if charge > remaining:
            break
        remaining -= charge
        fit += 1
    facets = [facet for facet in gold.facets if min(facet) < visible]
    return {
        "f1": reference_f1(core, selected),
        "recall": ratio(len(hits), len(core)),
        "precision": ratio(len(hits), len(selected)),
        "hit": int(bool(hits)),
        "complete": int(bool(core) and hits == core),
        "feasible": int(fit == len(core) and bool(core)),
        "recall_ceiling": ratio(fit, len(core)),
        "facet": ratio(sum(bool(f & selected) for f in facets), len(facets)),
        "token_recall": ratio(matched, sum(weighted[i] for i in core)),
        "token_precision": ratio(matched, raw),
        "inclusive_precision": ratio(
            len((core | gold.peripheral) & selected), len(selected)
        ),
        "returned": int(bool(selected)),
        "unit_count": len(selected),
        "total_tokens": intro + cost if selected else 0,
        "quoted_tokens": raw,
        "line_overhead": cost - raw,
        "query_tokens": costs["query"][question] if selected else 0,
        "instructions": intro - costs["query"][question] if selected else 0,
    }


def hard_pairs(questions, labels):
    lexical = {
        i: frozenset(terms(words(q)))
        for i, (q, label) in enumerate(zip(questions, labels, strict=True))
        if label.core and label.kind == "specific" and not label.unmatched
    }
    pairs = set()
    for i, tokens in lexical.items():
        neighbors = {
            j: ratio(len(tokens & other), len(tokens | other))
            for j, other in lexical.items()
            if i != j and labels[i].core.isdisjoint(labels[j].core)
        }
        if neighbors:
            j = max(neighbors, key=neighbors.__getitem__)
            pairs.add(tuple(sorted((i, j))))
    return sorted(pairs)


def contrast(a, b, ids_a, ids_b):
    first = reference_f1(a.core, ids_a)
    second = reference_f1(b.core, ids_b)
    swap_first = reference_f1(a.core, ids_b)
    swap_second = reference_f1(b.core, ids_a)
    return {
        "f1": (first + second) / 2,
        "swapped_f1": (swap_first + swap_second) / 2,
        "both_prefer_own": int(first > swap_first and second > swap_second),
        "both_hit": int(first > 0 and second > 0),
        "same_selection": int(tuple(ids_a) == tuple(ids_b)),
    }


def winners(summary, choices):
    return max(choices, key=lambda arm: (summary[arm]["f1"], summary[arm]["recall"]))


def gate_curve(rows):
    def point(t):
        kept = []
        scores = []
        for meeting in rows:
            kept.append(fmean(conf >= t for conf, _ in meeting))
            scores.append(fmean(f if conf >= t else 0 for conf, f in meeting))
        return {"threshold": t, "coverage": fmean(kept), "f1": fmean(scores)}

    points = [point(i / 20) for i in range(21)]
    return max(
        p["threshold"]
        for p in points
        if p["f1"] >= 0.9 * points[0]["f1"] and p["coverage"] >= 0.90
    ), points


def interval(draws):
    seq = sorted(draws)
    return [seq[round(q * (len(seq) - 1))] for q in (0.025, 0.975)]


def groups_ci(differences, assignment):
    rows = defaultdict(list)
    for key, value in sorted(differences.items()):
        rows[assignment[key]].append(value)
    blocks = tuple((sum(v), len(v)) for _, v in sorted(rows.items()))
    n = len(blocks)
    require(2 <= n <= 12, "Sign test intended for grouped validation and test only")

    def mean(sample):
        return sum(blocks[i][0] for i in sample) / sum(blocks[i][1] for i in sample)

    rng = random.Random(42119)
    samples = [mean(rng.choices(range(n), k=n)) for _ in range(8192)]
    leave = [mean([j for j in range(n) if j != i]) for i in range(n)]
    exact = [
        sum(s * block[0] for s, block in zip(sign, blocks, strict=True))
        / len(differences)
        for sign in itertools.product((-1, 1), repeat=n)
    ]
    gain = fmean(differences.values())
    return {
        "delta": gain,
        "paired95": interval(samples),
        "leave_group_out": [min(leave), max(leave)],
        "two_sided_sign_flip": fmean(abs(t) >= abs(gain) - 1e-12 for t in exact),
        "clusters": n,
        "positive_clusters": sum(t > 0 for t, _ in blocks),
        "positive_meetings": sum(t > 0 for t in differences.values()),
    }
