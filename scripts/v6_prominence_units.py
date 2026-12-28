import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts import v6_libri_data as source
from scripts import v6_prominence_score as score
from scripts import v6_prominence_train as trial
from scripts.v6_cache import digest
from scripts.v6_prosem import checked, committed, write_json

PLAN = trial.PLAN.with_name("prominence_units_plan.json")
SPEC = json.loads(PLAN.read_bytes())
RESULT = PLAN.with_name("prominence_units.json")


def gaps(words, duration):
    times = np.asarray([w[1:] for w in words], float)
    if not (
        len(words)
        and np.isfinite(times).all()
        and np.isfinite(duration)
        and duration > 0
        and times[0, 0] >= 0
        and (times[:, 0] < times[:, 1]).all()
        and times[-1, 1] <= duration + SPEC["gaps"]["duration_tolerance_s"]
        and (times[:-1, 1] <= times[1:, 0] + 1e-6).all()
    ):
        raise ValueError("Bad word boundaries")
    outer = np.array([times[0, 0], duration - times[-1, 1]])
    between = times[1:, 0] - times[:-1, 1]
    return outer[outer > 1 / 24000], between[between > 1 / 24000]


def responses(workers):
    raw = defaultdict(list)
    for r in workers.values():
        for item in r["annotations"]:
            raw[item["stem"]].append(item["score"])
    result = {}
    for stem, rows in raw.items():
        data = np.asarray(rows, dtype=np.float64)
        if data.ndim != 2 or not np.isin(data, [0, 1]).all():
            raise ValueError("Bad response")
        result[stem] = (len(data), data.mean(axis=0))
    return result


def metrics(y, p, n=0, q=0.0):
    if (
        y.shape != p.shape
        or y.ndim != 1
        or not 0 <= q <= 1
        or not isinstance(n, int)
        or n < 0
        or not ((0 <= y) & (y <= 1) & (0 <= p) & (p <= 1)).all()
    ):
        raise ValueError("Invalid policy")
    x = np.concatenate((y, np.zeros(n)))
    z = np.concatenate((p, np.full(n, q)))
    t = np.clip(z, 1e-12, 1 - 1e-12)
    return {
        "count": len(x),
        "bce": float(-np.mean(x * np.log(t) + (1 - x) * np.log1p(-t))),
        "pearson": score.metrics.pearson(x, z),
    }


def inventory(table, groups):
    answers = responses(json.loads(source.ensure("annotations.json", False).read_bytes()))
    audio = json.loads((source.WORK / "samples.json").read_bytes())["rows"]
    ids = [s for stems in groups.values() for s in stems if table[s]["split"] == "test"]
    if set(answers) != set(table) or len(ids) != score.GATE["author_split"]["test"]:
        raise ValueError("Test cohort changed")
    y = np.concatenate([answers[s][1] for s in ids])
    pairs = [gaps(table[s]["words"], audio[s]["samples"] / 24000) for s in ids]
    edges, interior = (np.concatenate(c) for c in zip(*pairs, strict=True))
    counts = {}
    for ms in SPEC["gaps"]["thresholds_ms"]:
        ne = int((edges > ms / 1000 + 1e-9).sum())
        nm = int((interior > ms / 1000 + 1e-9).sum())
        counts[str(ms)] = {"edge": ne, "internal": nm, "total": ne + nm}
    return (
        y,
        counts,
        {
            "test_turns": len(ids),
            "words": len(y),
            "submissions": sum(answers[s][0] for s in ids),
            "unique_listener_turns": sum(table[s]["listeners"] for s in ids),
        },
    )


def run():
    meta = {
        "spec": committed(PLAN),
        "audit": committed(Path("scripts/v6_prominence_units.py")),
        "original": committed(score.RESULT),
        "scoring": committed(Path("scripts/v6_prominence_score.py")),
        "forecasts": committed(trial.PREDICTIONS),
    }
    if meta["original"] != SPEC["baseline"] or meta["forecasts"] != SPEC["predictions"]:
        raise ValueError("Expected original panel")
    previous = checked(score.RESULT, meta["original"])
    panel = checked(trial.PREDICTIONS, meta["forecasts"])
    _, table, groups, ids = trial.verified()
    if (
        ids != panel["sources"]
        or previous["grader"] != meta["scoring"]
        or previous["predictions"] != meta["forecasts"]
    ):
        raise ValueError("Source mismatch")
    raw, counts, report = inventory(table, groups)
    lengths, people, authors, votes, _ = trial.cohort(table, groups)
    original = votes[np.repeat(authors == "test", lengths)]
    report["different_targets"] = int((abs(original - raw) > 1e-10).sum())
    rows = {}
    for arm in trial.ARMS:
        data = score.collect(arm, ids, panel["models"][arm], lengths, people, authors)
        p = data["author_aligned"].mean(axis=0)
        unique = metrics(original, p)
        pinned = previous["arms"][arm]["author_aligned"]
        if any(abs(unique[k] - pinned[k]) > 1e-10 for k in ("pearson", "bce")):
            raise ValueError("Original score changed")
        rows[arm] = {
            "original": unique,
            "all_responses": metrics(raw, p),
            "hypothetical": {
                ms: {str(q): metrics(raw, p, row["total"], q) for q in SPEC["gaps"]["forecasts"]}
                for ms, row in counts.items()
            },
        }
    return {
        "evidence": meta,
        "cohort": report,
        "gaps_ms_strictly_greater": counts,
        "arms": rows,
        "scope": SPEC["claims"],
    }


if __name__ == "__main__":
    result = run()
    write_json(RESULT, result)
    print(result["cohort"], result["gaps_ms_strictly_greater"], digest(RESULT))
