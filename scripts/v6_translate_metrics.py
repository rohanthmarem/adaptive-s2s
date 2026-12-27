import random
import re
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from math import isfinite
from statistics import fmean

from scripts import v6_prosem as ps
from scripts import v6_translate_corpus as corpus


SPEC = corpus.PLAN["measure"]
EPSILON = corpus.PLAN["decoding"]["margin"]
WH = {"how", "what", "when", "where", "who", "whom", "whose", "why", "which"}
AUX = {
    "am", "are", "is", "was", "were", "do", "does", "did", "has", "have", "had", "can",
    "could", "should", "would", "will", "may", "might", "must", "shall", "won", "don",
    "doesn", "didn", "aren", "isn", "wasn", "weren", "wouldn", "haven", "hasn", "shouldn",
}


def words(text):
    return re.findall(r"[^\W_]+", text.casefold())


@lru_cache(maxsize=2048)
def grams(text, words_only):
    chars = "".join(words(text)) if words_only else "".join(text.casefold().split())
    return tuple(
        Counter(chars[i:i+n] for i in range(len(chars)-n+1))
        for n in range(1, min(len(chars), 6) + 1)
    )


def chrf(candidate, reference, words_only=False):
    precision, recall = [], []
    for guess, gold in zip(grams(candidate, words_only), grams(reference, words_only)):
        overlap = (guess & gold).total()
        precision.append(overlap / guess.total())
        recall.append(overlap / gold.total())
    if not precision or not any(precision):
        return 0.0
    p, r = fmean(precision), fmean(recall)
    return 5 * p * r / (4 * p + r)


def first_intent(text):
    tokens = words(text)
    if not tokens:
        return None
    if tokens[0] in WH:
        return "wh"
    return "yn" if tokens[0] in AUX else None


def comparison(matrix, i, j, assignment):
    a, b = assignment[i], assignment[j]
    x = float(matrix[i][a]) - float(matrix[i][b])
    y = float(matrix[j][b]) - float(matrix[j][a])
    return {
        "global": x > EPSILON and y > EPSILON,
        "opposite": x < -EPSILON and y < -EPSILON,
        "direction": x + y > EPSILON,
        "ties": abs(x + y) <= EPSILON,
    }


def top_one(scores, target, size):
    return all(
        float(scores[target]) - float(scores[i]) > EPSILON
        for i in range(size) if i != target
    )


def grade(rows, translations, logp, limits):
    candidates = corpus.options(rows)
    assignment = corpus.assignment(rows)
    quality, lexical = [], []
    phrases = defaultdict(list)
    free = Counter()
    likelihood = Counter()
    own, retention = [], []
    for i, (row, text, scores, limited) in enumerate(zip(rows, translations, logp, limits, strict=True)):
        if len(scores) != 4 or not all(map(isfinite, scores)):
            raise ValueError("Expected finite reference log likelihoods")
        phrases[row.text].append(i)
        options = candidates[i]
        quality.append([chrf(text, ref) for ref in options])
        lexical.append([chrf(text, ref, True) for ref in options])
        own.append(quality[-1][assignment[i]])
        free["empty"] += not text.strip()
        free["limit"] += int(limited)
        free["exact"] += text.strip() == row.english
        free["top"] += top_one(quality[-1], assignment[i], len(options))
        likelihood["top"] += top_one(scores, assignment[i], len(options))
        shared = set.intersection(*(set(words(t)) for t in options))
        if shared:
            retention.append(len(shared.intersection(words(text))) / len(shared))
    decisions = []
    for indices in phrases.values():
        for i, j in combinations(indices, 2):
            a, b = rows[i], rows[j]
            if a.predicate != b.predicate or a.label == b.label:
                raise ValueError("Mismatched phrase pairing")
            contrast = comparison(quality, i, j, assignment)
            forced = comparison(logp, i, j, assignment)
            free.update(contrast)
            likelihood.update(forced)
            lexical_global = comparison(lexical, i, j, assignment)["global"]
            free["words_global"] += lexical_global
            free["identical"] += a.english == b.english
            free["different"] += translations[i] != translations[j]
            labels = ps.LABELS[a.label], ps.LABELS[b.label]
            if set(labels) == {"wh", "yn"}:
                free["wh_yn"] += 1
                free["wh_yn_first"] += labels == (first_intent(translations[i]), first_intent(translations[j]))
                free["wh_yn_global"] += contrast["global"]
                likelihood["wh_yn_global"] += forced["global"]
            decisions.append({
                "predicate": a.predicate, "key": (a.number, b.number), **contrast,
                "likelihood": forced["global"], "words": lexical_global,
            })
    measures = {
        "rows": len(rows), "pairs": len(decisions), "phrases": len(phrases),
        "free": {
            **free, "mean_chrf": fmean(own), "shared_rows": len(retention),
            "shared_recall": fmean(retention) if retention else None,
        },
        "likelihood": dict(likelihood),
    }
    return measures, decisions


def compare(left, right, draws=SPEC["draws"]):
    counts = defaultdict(Counter)
    columns = ("global", "direction", "likelihood", "words")
    totals = {col: Counter() for col in columns}
    for row, other in zip(left, right, strict=True):
        if (row["predicate"], row["key"]) != (other["predicate"], other["key"]):
            raise ValueError("Translation pairs must align")
        group = counts[row["predicate"]]
        group["size"] += 1
        for name in columns:
            delta = int(row[name]) - int(other[name])
            group[name] += delta
            totals[name]["wins"] += delta > 0
            totals[name]["losses"] += delta < 0
    if not counts or not draws:
        raise ValueError("Expected nonempty paired observations and bootstrap draws")
    groups = list(counts.values())
    rng = random.Random(SPEC["seed"])
    runs = {col: [] for col in columns}
    for _ in range(draws):
        sample = rng.choices(groups, k=len(groups))
        size = sum(g["size"] for g in sample)
        for col in columns:
            runs[col].append(sum(g[col] for g in sample) / size)
    report = {"predicates": len(groups), "pairs": len(left)}
    for col in columns:
        ranked = sorted(runs[col])
        report[col] = {
            **totals[col], "delta": sum(g[col] for g in groups) / len(left),
            "better_predicates": sum(g[col] > 0 for g in groups),
            "worse_predicates": sum(g[col] < 0 for g in groups),
            "ci": [ranked[int((draws - 1) * q)] for q in (.025, .975)],
        }
    return report
