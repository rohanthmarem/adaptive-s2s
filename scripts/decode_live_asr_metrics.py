from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from itertools import product

import decode_live_asr_panel as panel
import numpy as np
from decode_word_note_align import match

SPEC = panel.read(panel.PROTOCOL)
SR = panel.SR
TIMING = ("ready", "wall", "cpu", "flush", "tail", "max_backlog")
SLICES = {
    "wer": ("edits", "ref"),
    "edge": ("both", "ref"),
    "short": ("short_hits", "short"),
    "filler": ("filler_hits", "fillers"),
    "exact": ("exact", "n"),
}


def tokens(text):
    raw = unicodedata.normalize("NFKC", text).casefold()
    return re.findall("[a-z0-9]+", re.sub("['‘’‐‑-]", "", raw))


def score(row, decoded):
    ref = [w for w, _, _ in row["words"]]
    gold = [tokens(w) for w in ref]
    if any(len(t) != 1 for t in gold):
        raise ValueError("Reference normalization changed word count")
    truth = [t[0] for t in gold]
    heard = tokens(decoded.text)
    spans = [(token, a, b) for text, a, b in decoded.words for token in tokens(text)]
    if spans and [s[0] for s in spans] != heard:
        raise ValueError("Computed the wrong live word stream")
    pairing = match(truth, heard)
    short = {
        i for i, (_, a, b) in enumerate(row["words"]) if (b - a) * 1000 <= SR * SPEC["score"]["short_ms"]
    }
    filled = {i for i, w in enumerate(truth) if w in panel.FILLERS}
    found = {i for i, _ in pairing.pairs}
    length = row["stop"] - row["start"]

    def valid(a, b):
        return math.isfinite(a) and math.isfinite(b) and 0 <= a < b and b * SR <= length + 0.5

    errors = []
    both = 0
    if spans:
        for i, j in pairing.pairs:
            _, a, b = row["words"][i]
            _, x, y = spans[j]
            if not valid(x, y):
                continue
            err = (abs(x * SR - a) * 1000 / SR, abs(y * SR - b) * 1000 / SR)
            errors.extend(err)
            both += int(max(err) <= SPEC["score"]["edge_ms"] + 500 / SR)
    return {
        "n": 1,
        "ref": len(truth),
        "hyp": len(heard),
        "edits": pairing.distance,
        "both": both,
        "alignment_count": len(errors) // 2,
        "edge_error_sum_ms": round(sum(errors), 5),
        "matched": len(found),
        "ambiguous": pairing.reference.count("ambiguous"),
        "exact": int(truth == heard),
        "empty": int(not heard),
        "missing_clock": int(bool(heard) and not spans),
        "invalid_intervals": sum(not valid(a, b) for _, a, b in spans),
        "short": len(short),
        "short_hits": len(short & found),
        "fillers": len(filled),
        "filler_hits": len(filled & found),
        "filler_predictions": sum(w in panel.FILLERS for w in heard),
    }


def rate(n, d):
    return n / d if d else None


def distribution(values):
    med, p95 = np.percentile(values, [50, 95])
    return {"median": float(med), "p95": float(p95), "max": max(values), "total": round(sum(values), 6)}


def summary(rows):
    c = Counter()
    for row in rows:
        c.update(row["counts"])
    metrics = {k: rate(c[num], c[den]) for k, (num, den) in SLICES.items()}
    metrics["filler_precision"] = rate(c["filler_hits"], c["filler_predictions"])
    metrics["valid_matched_mae_ms"] = rate(c["edge_error_sum_ms"], 2 * c["alignment_count"])
    metrics["edge_precision"] = rate(c["both"], c["hyp"])
    time = {k: distribution([row["ms"][k] for row in rows]) for k in TIMING}
    return {
        "counts": dict(c),
        "rates": metrics,
        "ms": time,
        "cpu_per_wall": rate(time["cpu"]["total"], time["wall"]["total"]),
    }


def cluster_quantiles(values, team, draws):
    order = np.argsort(values)
    ordered = np.asarray(values)[order]
    ids = np.asarray(team)[order]
    n = draws.shape[1]
    weights = np.sum(draws[:, :, None] == np.arange(n), axis=1)
    output = []
    for start in range(0, len(weights), 256):
        ends = np.cumsum(weights[start : start + 256, ids], axis=1)
        ranks = (ends[:, -1, None] - 1) * np.array([0.5, 0.95])
        lower = np.floor(ranks).astype(int)
        upper = np.ceil(ranks).astype(int)
        lo = ordered[np.sum(ends[:, None, :] <= lower[:, :, None], axis=2)]
        hi = ordered[np.sum(ends[:, None, :] <= upper[:, :, None], axis=2)]
        output.append(lo + (hi - lo) * (ranks - lower))
    return np.concatenate(output)


def paired(reference, alternative):
    if [(r["team"], r["id"]) for r in reference] != [(r["team"], r["id"]) for r in alternative]:
        raise ValueError("Unpaired observations")
    groups = sorted({r["team"] for r in reference})
    team = np.asarray([groups.index(r["team"]) for r in reference])
    n = len(groups)
    if not 1 <= n <= 10:
        raise ValueError("Unexpected speaker clusters")
    draws = np.random.default_rng(panel.SEED).integers(n, size=(10000, n))
    signs = np.array(list(product((-1, 1), repeat=n)))
    stats = {}
    for key, (num, den) in SLICES.items():
        if any(a["counts"][den] != b["counts"][den] for a, b in zip(reference, alternative, strict=True)):
            raise ValueError("Changed denominator")
        count = np.bincount(team, weights=[r["counts"][den] for r in reference])
        d = np.bincount(
            team,
            weights=[
                b["counts"][num] - a["counts"][num] for a, b in zip(reference, alternative, strict=True)
            ],
        )
        if not count.sum():
            stats[key] = None
            continue
        support = count[draws].sum(1)
        keep = support > 0
        samples = d[draws].sum(1)[keep] / support[keep]
        stats[key] = {
            "delta": float(d.sum() / count.sum()),
            "clusters": int((count > 0).sum()),
            "positive": int((d > 0).sum()),
            "negative": int((d < 0).sum()),
            "p": float(np.mean(np.abs(signs @ d) >= abs(d.sum()))),
            "ci95": np.percentile(samples, [2.5, 97.5]).tolist(),
            "valid_draws": len(samples),
        }
    elapsed = np.array([r["ms"]["ready"] for r in reference])
    other = np.array([r["ms"]["ready"] for r in alternative])
    base = cluster_quantiles(elapsed, team, draws)
    compared = cluster_quantiles(other, team, draws)
    stats["median_speedup_ci95"] = np.percentile(base[:, 0] / compared[:, 0], [2.5, 97.5]).tolist()
    stats["p95_change_ci95_ms"] = np.percentile(compared[:, 1] - base[:, 1], [2.5, 97.5]).tolist()
    stats["paired_saved_ms"] = distribution((elapsed - other).tolist())
    stats["faster"] = int((elapsed > other).sum())
    stats["unchanged_text"] = sum(
        a["text_digest"] == b["text_digest"] for a, b in zip(reference, alternative, strict=True)
    )
    stats["unchanged_output"] = sum(
        a["output_digest"] == b["output_digest"] for a, b in zip(reference, alternative, strict=True)
    )
    return stats


def gate(current, candidate, native):
    a, b = (x["main"] for x in (current, candidate))
    brief_a, brief_b = (x["brief"]["rates"] for x in (current, candidate))
    target = SPEC["selection"]["development_screen"]
    direct = a["ms"]["ready"]
    default = native["main"]["ms"]["ready"]
    speed = b["ms"]["ready"]
    ratio = direct["median"] / speed["median"]
    against_default = default["median"] / speed["median"]
    comparisons = {
        "wer": b["rates"]["wer"] <= a["rates"]["wer"],
        "edge": b["rates"]["edge"] >= a["rates"]["edge"],
        "short": b["rates"]["short"] >= a["rates"]["short"],
        "filler": b["rates"]["filler"] >= a["rates"]["filler"],
        "median": ratio >= target["min_live_median_speedup"],
        "p95": speed["p95"] <= direct["p95"] * target["max_live_p95_ratio"],
    }
    brief_ok = brief_b["wer"] <= brief_a["wer"] and brief_b["exact"] >= brief_a["exact"]
    clocks_ok = all(
        candidate[k]["counts"]["missing_clock"] <= current[k]["counts"]["missing_clock"]
        for k in ("main", "brief")
    )
    passed = all(comparisons.values())
    return {
        "tests": comparisons,
        "screen": passed,
        "brief": brief_ok,
        "clock": clocks_ok,
        "general": passed and brief_ok and clocks_ok,
        "speedup": ratio,
        "default_speedup": against_default,
        "default_speed": against_default >= 2 and speed["p95"] <= default["p95"],
    }


def compare(records):
    systems = {}
    for arm, rows in records.items():
        systems[arm] = {}
        for section in ("main", "brief"):
            selected = [r for r in rows if (r["kind"] == "brief") == (section == "brief")]
            systems[arm][section] = summary(selected)
            if arm != "live":
                baseline = [r for r in records["live"] if (r["kind"] == "brief") == (section == "brief")]
                systems[arm][section]["vs_live"] = paired(baseline, selected)
                if arm != "default" and section == "main":
                    control = [r for r in records["default"] if r["kind"] != "brief"]
                    systems[arm][section]["vs_default"] = paired(control, selected)
    tests = {
        arm: gate(systems["live"], result, systems["default"])
        for arm, result in systems.items()
        if arm not in ("live", "default")
    }
    choices = [name for name, x in tests.items() if x["screen"]]

    def rank(arm):
        s = systems[arm]["main"]
        return arm == "feed", s["rates"]["wer"], s["ms"]["ready"]["median"], arm

    return {"systems": systems, "gates": tests, "selected": min(choices, key=rank) if choices else None}
