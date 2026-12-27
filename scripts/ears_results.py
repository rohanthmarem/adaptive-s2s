import json
import subprocess

import numpy as np

from scripts import ears_protocol as ep
from scripts.v6_cache import digest


def answers(rows):
    import pyarrow.parquet as pq

    index = {}
    for name in ep.PLAN["source"]:
        data = pq.ParquetFile(ep.path(name)).read(
            columns=["answer_index"], use_threads=False
        )
        for i, value in enumerate(data.column(0).to_pylist()):
            index[name, i] = value
    labels = [index[q.key] for q in rows]
    if len(index) != len(labels) or any(
        type(value) is not int or not 0 <= value < len(q.options)
        for q, value in zip(rows, labels, strict=True)
    ):
        raise ValueError("Invalid reference")
    return labels


def interval(delta, group, draws=ep.PLAN["ci"]["draws"]):
    rng = np.random.default_rng(ep.PLAN["ci"]["seed"])
    sums = np.bincount(group, weights=delta)
    sizes = np.bincount(group)
    n = len(sizes)
    out = np.empty(draws)
    for start in range(0, draws, 128):
        block = out[start : start + 128]
        sample = rng.integers(n, size=(len(block), n))
        block[:] = sums[sample].sum(axis=1) / sizes[sample].sum(axis=1)
    return np.percentile(out, ep.PLAN["ci"]["percentiles"]).tolist()


def measure(rows, truth, values):
    groups = ep.clusters(rows)
    hits = {
        key: (np.asarray(data) == truth).astype(int) for key, data in values.items()
    }
    results = {
        "n": len(rows),
        "groups": len(set(groups)),
        "chance": float(np.mean([1 / len(q.options) for q in rows])),
        "arms": {
            key: {"correct": int(h.sum()), "accuracy": float(h.mean())}
            for key, h in hits.items()
        },
        "primary_minus": {},
    }
    for key in hits.keys() - {"primary"}:
        change = hits["primary"] - hits[key]
        results["primary_minus"][key] = {
            "delta": float(change.mean()),
            "ci95": interval(change, groups),
            "improved": int((change > 0).sum()),
            "lost": int((change < 0).sum()),
        }
    return results


def combine(rows, values, arms):
    combined = {}
    for arm in arms:
        mapped = {}
        for part, guesses in values.items():
            for q, vote in zip(ep.subset(rows, part), guesses[arm], strict=True):
                mapped[q.key] = vote
        combined[arm] = [mapped[q.key] for q in rows]
    return combined


def disaggregate(rows, truth, values, key):
    output = {}
    for label in sorted({key(q) for q in rows}):
        idx = [i for i, q in enumerate(rows) if key(q) == label]
        output[label] = measure(
            [rows[i] for i in idx],
            [truth[i] for i in idx],
            {name: [x[i] for i in idx] for name, x in values.items()},
        )
    return output


def run():
    receipt = json.loads(ep.SEAL.read_bytes())
    rows = ep.inventory()
    roles = {k: list(v["sha256"]) for k, v in receipt["parts"].items()}
    current, values = ep.verify(rows, roles)
    if current != receipt:
        raise ValueError("Prediction lock no longer matches")
    sealed = subprocess.check_output(["git", "show", f"HEAD:{ep.SEAL.as_posix()}"])
    if sealed != ep.SEAL.read_bytes():
        raise ValueError("Commit the sealed predictions before scoring")
    combined = combine(rows, values, ep.PLAN["paired"])
    truth = answers(rows)
    y = dict(zip((q.key for q in rows), truth, strict=True))
    results = {
        "lock": digest(ep.SEAL),
        "all": measure(rows, truth, combined),
        "sets": disaggregate(rows, truth, combined, lambda q: q.name),
        "parts": {},
    }
    for label, data in values.items():
        chosen = ep.subset(rows, label)
        targets = [y[q.key] for q in chosen]
        results["parts"][label] = {
            "summary": measure(chosen, targets, data),
            "tasks": disaggregate(chosen, targets, data, lambda q: q.task),
        }
    ep.write(ep.BASE / "delivery_results.json", results)
    print(results["all"])


if __name__ == "__main__":
    run()
