from pathlib import Path

import numpy as np

from scripts import v6_prominence_published as published
from scripts import v6_prominence_score as bench
from scripts import v6_prominence_train as trial
from scripts import v6_prominence_units as audit
from scripts.v6_cache import cached, digest
from scripts.v6_prosem import checked, committed, write_json

RESULT = published.PLAN.with_name("prominence_comparison.json")


def moments(y, p, people):
    cols = np.column_stack([np.ones(len(y)), y, p, y * y, p * p, y * p])
    return np.stack([cols[people == u].sum(0) for u in np.unique(people)])


def correlations(m):
    n, y, p, yy, pp, yp = np.asarray(m).T
    scale = np.sqrt(np.maximum(0, n * yy - y * y) * np.maximum(0, n * pp - p * p))
    return np.divide(n * yp - y * p, scale, out=np.full_like(scale, np.nan), where=scale > 0)


def paired(y, p, q, people):
    if y.ndim != 1 or not len(y) or any(t.shape != y.shape for t in (p, q, people)):
        raise ValueError("Mismatched utterances")
    y, p, q = (np.asarray(t, dtype=np.float64) for t in (y, p, q))
    a, b = moments(y, p, people), moments(y, q, people)
    cfg = published.SPEC["score"]
    boot = np.random.default_rng(cfg["seed"]).integers(len(a), size=(cfg["n"], len(a)))
    totals = correlations(a[boot].sum(1)) - correlations(b[boot].sum(1))
    valid = totals[np.isfinite(totals)]
    diff = correlations(a) - correlations(b)
    return {
        "readers": len(a),
        "wins": int((diff > 0).sum()),
        "losses": int((diff < 0).sum()),
        "valid": len(valid),
        "delta": float(correlations(a.sum(0)) - correlations(b.sum(0))),
        "delta95": np.quantile(valid, cfg["ci"]).tolist(),
    }


def predictions():
    lock = committed(published.LOCK)
    rec = checked(published.LOCK, lock)
    if (
        rec["inputs"]["runner"] != committed(Path("scripts/v6_prominence_published.py"))
        or rec["inputs"]["manifest"] != committed(published.PLAN)
        or not cached(published.PRIVATE, rec["inputs"])
        or digest(published.PRIVATE) != rec["sha"]
    ):
        raise ValueError("Forecast panel changed")
    with np.load(published.PRIVATE) as f:
        values = dict(f)
    return lock, values


def compare():
    seal, ref = predictions()
    cfg = published.SPEC
    if (
        committed(bench.RESULT) != cfg["seals"]["original"]
        or committed(trial.PREDICTIONS) != cfg["seals"]["prediction"]
        or committed(audit.RESULT) != cfg["seals"]["unit_audit"]
    ):
        raise ValueError("Missing previous controls")
    existing = checked(bench.RESULT, cfg["seals"]["original"])
    panel = checked(trial.PREDICTIONS, cfg["seals"]["prediction"])
    _, table, groups, ids = trial.verified()
    if (
        ids != panel["sources"]
        or committed(Path("scripts/v6_prominence_score.py")) != existing["grader"]
        or set(cfg["controls"]) != set(trial.ARMS)
    ):
        raise ValueError("Wrong panel versions")
    responses, _, summary = audit.inventory(table, groups)
    sizes, people, authors, targets, listeners = trial.cohort(table, groups)
    test = authors == "test"
    lengths = sizes[test]
    y = targets[np.repeat(test, sizes)]
    who = np.repeat(people[test], lengths)
    ratings = listeners[test]

    def score(p):
        return {
            "words": bench.summarize(y, p, lengths, ratings),
            "all_responses": audit.metrics(responses, p),
            "vs_release": paired(y, p, ref["spoken"], who),
        }

    lexical = ref["positions"]
    full = np.empty(len(lexical))
    full[lexical] = ref["spoken"]
    full[~lexical] = ref["nonspeech"]
    values = np.zeros_like(full)
    values[lexical] = responses
    reports = {
        "published": score(ref["spoken"]),
        "published_without_gaps": score(ref["without_silence"]),
    }
    for arm in trial.ARMS:
        vals = bench.collect(arm, ids, panel["models"][arm], sizes, people, authors)[
            "author_aligned"
        ]
        reports[arm] = score(vals.mean(axis=0))
        if (
            abs(
                reports[arm]["words"]["pearson"]
                - existing["arms"][arm]["author_aligned"]["pearson"]
            )
            > 1e-9
        ):
            raise ValueError("Wrong prediction order")
    return {
        "release": seal,
        "grader": committed(Path("scripts/v6_prominence_compare.py")),
        "test": summary,
        "spoken": reports,
        "published_all_including_gaps": audit.metrics(values, full),
        "mean_gap_forecast": float(ref["nonspeech"].mean()),
        "only_reference_model_scored_gaps": True,
        "matched_words": True,
        "authors_reproduction": False,
        "no_training_split_claim": True,
        "exploratory": True,
    }


if __name__ == "__main__":
    result = compare()
    write_json(RESULT, result)
    print(digest(RESULT), result["published_all_including_gaps"])
    for k, v in result["spoken"].items():
        print(
            k,
            round(v["words"]["pearson"], 6),
            round(v["words"]["bce"], 6),
            v["vs_release"]["delta95"],
        )
