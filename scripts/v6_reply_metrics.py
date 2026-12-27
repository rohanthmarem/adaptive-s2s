from collections import Counter, defaultdict
from math import comb
from statistics import fmean

import numpy as np

from scripts import v6_reply_corpus as corpus
from scripts.v6_translate_metrics import chrf, words

CONFIG = corpus.PLAN["evaluation"]
MARGIN = corpus.PLAN["decoding"]["margin"]
METRICS = ("both", "direction", "free", "free_direction", "residual", "same")
COUNTS = (
    *METRICS,
    "opposite",
    "free_opposite",
    "tie",
    "hits",
    "first_hit",
    "second_hit",
    "equal_count",
    "within_one",
    "quieter",
)


def preference(values, i, j, a, b):
    first = float(values[i, a]) - float(values[i, b])
    second = float(values[j, b]) - float(values[j, a])
    return first, second


def grade(panel, texts, scores, baseline, counts, levels):
    clips = panel["clips"]
    if not (len(clips) == len(texts) == len(scores) == len(baseline) == len(counts) == len(levels)):
        raise ValueError("Reply outputs do not match the held panel")
    if (
        scores.ndim != 2
        or baseline.shape != scores.shape
        or not np.isfinite([scores, baseline]).all()
    ):
        raise ValueError("Invalid crossed reply scores")
    choices = [panel["choices"][x["script_id"]] for x in clips]
    if any(len(c) != scores.shape[1] for c in choices):
        raise ValueError("Incomplete reference inventory")
    index = [refs.index(x["target_reply"]) for x, refs in zip(clips, choices, strict=True)]
    lexical = np.array(
        [[chrf(text, s) for s in refs] for text, refs in zip(texts, choices, strict=True)]
    )
    residual = scores.astype(np.float64) - baseline
    normalized = [tuple(words(s)) for s in texts]

    def pair(ij):
        i, j = ij
        a, b = index[i], index[j]
        x, y = clips[i], clips[j]
        if choices[i] != choices[j] or x["speaker"] != y["speaker"] or a == b:
            raise ValueError("Expected different replies and matched language within each speaker")
        v, w = preference(scores, i, j, a, b)
        p, q = preference(residual, i, j, a, b)
        f, g = preference(lexical, i, j, a, b)
        return {
            "actor": x["speaker"],
            "script": x["script_id"],
            "key": (i, j),
            "delivery": y["delivery"],
            "hits": int(v > MARGIN) + int(w > MARGIN),
            "first_hit": v > MARGIN,
            "second_hit": w > MARGIN,
            "both": v > MARGIN and w > MARGIN,
            "opposite": v < -MARGIN and w < -MARGIN,
            "tie": abs(v + w) <= MARGIN,
            "direction": v + w > MARGIN,
            "mean_margin": (v + w) / 2,
            "residual": p > MARGIN and q > MARGIN,
            "free": f > MARGIN and g > MARGIN,
            "free_opposite": f < -MARGIN and g < -MARGIN,
            "free_direction": f + g > MARGIN,
            "same": normalized[i] == normalized[j],
            "equal_count": int(counts[i]) == int(counts[j]),
            "within_one": abs(int(counts[i]) - int(counts[j])) <= 1,
            "quieter": float(levels[i]) > float(levels[j]),
        }

    return {
        "primary": list(map(pair, panel["pairs"])),
        "expressive": list(map(pair, panel["expressive_pairs"])),
        "unique": {
            "clips": len(clips),
            "chrf": fmean(float(lexical[i, j]) for i, j in enumerate(index)),
            "empty": sum(not text.strip() for text in texts),
            "exact": sum(text == x["target_reply"] for text, x in zip(texts, clips, strict=True)),
            "distinct_words_sequences": len(set(normalized)),
            "most_repeated": max(Counter(normalized).values()),
            "top_choice": sum(
                int(float(row[j]) - float(np.delete(row, j).max()) > MARGIN)
                for row, j in zip(scores, index, strict=True)
            ),
        },
    }


def summary(rows):
    return {
        "actors": len({r["actor"] for r in rows}),
        "pairs": len(rows),
        "mean_margin": fmean(r["mean_margin"] for r in rows) if rows else None,
        **{key: sum(int(r[key]) for r in rows) for key in COUNTS},
    }


def aggregate(details):
    rows = details["primary"]
    result = {
        "primary": summary(rows),
        "expressive": summary(details["expressive"]),
        "unique": details["unique"],
        "timing": {
            key: summary([r for r in rows if r[key]])
            for key in ("equal_count", "within_one", "quieter")
        },
    }
    for field in ("delivery", "script"):
        result[field] = {
            value: summary([r for r in rows if r[field] == value])
            for value in sorted({r[field] for r in rows})
        }
    return result


def sign_test(gains, losses):
    total = gains + losses
    return min(1.0, 2 * sum(comb(total, i) for i in range(min(gains, losses) + 1)) / (2**total))


def compare(left, right, draws=CONFIG["draws"]):
    grouped = defaultdict(Counter)
    if len(left) != len(right) or not left or draws <= 0:
        raise ValueError("Missing or mismatched observations")
    wins = Counter()
    losses = Counter()
    for x, y in zip(left, right, strict=True):
        if any(x[field] != y[field] for field in ("actor", "script", "delivery", "key")):
            raise ValueError("Reply pairs must align")
        item = grouped[x["actor"]]
        item["n"] += 1
        for key in METRICS:
            delta = int(x[key]) - int(y[key])
            item[key] += delta
            wins[key] += delta > 0
            losses[key] += delta < 0
    names = sorted(grouped)
    counts = np.array([grouped[name]["n"] for name in names], dtype=np.int64)
    rng = np.random.default_rng(CONFIG["seed"])
    selected = rng.integers(len(names), size=(draws, len(names)))
    totals = counts[selected].sum(1)
    result = {"pairs": len(left), "actors": len(names)}
    for key in METRICS:
        deltas = np.array([grouped[name][key] for name in names], dtype=np.int64)
        sims = deltas[selected].sum(1) / totals
        positive = int((deltas > 0).sum())
        negative = int((deltas < 0).sum())
        result[key] = {
            "wins": wins[key],
            "losses": losses[key],
            "delta": float(deltas.sum() / len(left)),
            "actor_mean": float((deltas / counts).mean()),
            "interval": np.quantile(sims, [0.025, 0.975]).tolist(),
            "positive_actors": positive,
            "negative_actors": negative,
            "p_actor_sign": sign_test(positive, negative),
        }
    return result


def contrasts(results):
    comparisons = [("paired", name) for name in ("shuffled", *CONFIG["baselines"])]
    comparisons += [
        ("wide", "continued"),
        ("wide", "wide_shuffled"),
        ("wide", "paired"),
        ("continued", "paired"),
    ]
    table = {}
    for a, b in comparisons:
        left, right = results[a], results[b]
        item = {k: compare(left[k], right[k]) for k in ("primary", "expressive")}
        if (a, b) == ("paired", "shuffled"):
            item["without_script"] = {}
            for s in sorted({r["script"] for r in left["primary"]}):
                subset = [
                    [r for r in block["primary"] if r["script"] != s] for block in (left, right)
                ]
                item["without_script"][s] = compare(*subset)
        table[a + "_vs_" + b] = item
    return table


def gate(comparisons, results):
    primary = comparisons["paired_vs_shuffled"]["primary"]["both"]
    timing = comparisons["paired_vs_timing"]["primary"]["both"]
    conditions = {
        "five_points": primary["delta"] >= 0.05,
        "shuffled": primary["interval"][0] > 0,
        "timing": timing["interval"][0] > 0,
        "text": comparisons["paired_vs_text"]["primary"]["both"]["delta"] > 0,
        "init": comparisons["paired_vs_init"]["primary"]["both"]["delta"] > 0,
        "scripts": all(
            row["both"] >= results["shuffled"]["script"][key]["both"]
            for key, row in results["paired"]["script"].items()
        ),
    }
    return {"passed": all(conditions.values()), "conditions": conditions}
