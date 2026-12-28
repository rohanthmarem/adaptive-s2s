from pathlib import Path

import numpy as np

from scripts import v6_libri_score as metrics
from scripts import v6_prominence_train as trial
from scripts.v6_cache import digest
from scripts.v6_prosem import checked, committed, write_json

GATE = trial.cache.SPEC["evaluation"]
RESULT = trial.PLAN.with_name("prominence_test.json")


class Panel:
    def __init__(self, lengths, seeds):
        self.lengths = np.asarray(lengths)
        self.values = np.full((seeds, int(self.lengths.sum())), np.nan)

    def fill(self, which, values):
        if which.shape != self.lengths.shape or which.dtype.kind != "b" or not which.any():
            raise ValueError("Invalid panel subset")
        slots = np.repeat(which, self.lengths)
        if (
            values.shape != (len(self.values), int(slots.sum()))
            or not ((values >= 0) & (values <= 1)).all()
            or not np.isnan(self.values[:, slots]).all()
        ):
            raise ValueError("Overlapping or incomplete fold predictions")
        self.values[:, slots] = values

    def complete(self):
        if not np.isfinite(self.values).all():
            raise ValueError("Missing held-out forecasts")
        return self.values.copy()


def decision(contrasts, author_corr):
    if set(contrasts) != set(GATE["references"]):
        raise ValueError("Missing registered baseline")
    limits = GATE["thresholds"]
    checks = {
        k: v["delta"] >= limits["minimum_pearson_gain"]
        and v["delta95"][0] > limits["lower95above"]
        and v["wins"] >= limits["minimum_wins"]
        for k, v in contrasts.items()
    }
    paper = author_corr > GATE["paper_pearson"]
    return {
        "controls": checks,
        "paper_point_estimate": paper,
        "pass": all(checks.values()) and paper,
    }


def paired(candidate, reference):
    if candidate.keys() != reference.keys() or not candidate:
        raise ValueError("Unpaired readers")
    names = sorted(candidate)
    x = np.array([candidate[k] for k in names])
    y = np.array([reference[k] for k in names])
    d = x - y
    if not np.isfinite(d).all():
        raise ValueError("Missing reader statistic")
    boot = GATE["bootstrap"]
    rows = np.random.default_rng(boot["seed"]).integers(
        len(names), size=(boot["draws"], len(names))
    )

    def interval(a):
        return np.quantile(a[rows].mean(1), [0.025, 0.975]).tolist()

    return {
        "readers": len(names),
        "wins": int((d > 0).sum()),
        "losses": int((d < 0).sum()),
        "mean": float(x.mean()),
        "reference": float(y.mean()),
        "delta": float(d.mean()),
        "ci95": interval(x),
        "delta95": interval(d),
    }


def summarize(y, p, lengths, listeners):
    measured = metrics.metrics(y, p, lengths, listeners)
    q = np.clip(p.astype(np.float64), 1e-12, 1 - 1e-12)
    return measured | {"bce": float(-np.mean(y * np.log(q) + (1 - y) * np.log1p(-q)))}


def collect(arm, identity, files, lengths, people, authors):
    seen = set()
    fits = {}
    for path, stamp in trial.conditions(arm, identity):
        record = trial.read(path, stamp)
        item = files[path.stem]
        if (
            item["selection"] != digest(path.with_suffix(".json"))
            or item["predictions"] != record["sha"]
            or item["head"] != record["inputs"]["weights"]
            or item["epoch"] != record["inputs"]["epoch"]
            or item["dev"] != max(record["inputs"]["trace"])
        ):
            raise ValueError("Prediction lock changed")
        with np.load(path) as z:
            if set(z.files) != {"aligned", "rotated"}:
                raise ValueError("Missing test condition")
            if any(z[k].shape != (item["words"],) for k in z.files):
                raise ValueError("Changed held-out dimensions")
            fits[stamp["regime"], stamp["seed"]] = {k: z[k] for k in z.files}
        seen.add(path.stem)
    if seen != files.keys():
        raise ValueError("Unexpected trial list")
    out = {}
    for kind in ("aligned", "rotated"):
        panel = Panel(lengths, len(trial.SEEDS))
        for regime in trial.REGIMES:
            use = trial.partition(people, authors, regime) == "test"
            estimates = np.stack([fits[regime, s][kind] for s in trial.SEEDS])
            if regime == "authors":
                author = Panel(lengths[use], len(trial.SEEDS))
                author.fill(np.ones(use.sum(), bool), estimates)
                out["author_" + kind] = author.complete()
            else:
                panel.fill(use, estimates)
        out[kind] = panel.complete()
    return out


def evaluate(y, values, lengths, people, listeners):
    pred = values.mean(0)
    summary = summarize(y, pred, lengths, listeners)
    summary["listeners"] = {}
    for count in sorted(set(listeners)):
        subset = listeners == count
        selected = np.repeat(subset, lengths)
        summary["listeners"][str(count)] = summarize(
            y[selected], pred[selected], lengths[subset], listeners[subset]
        )
    readers = {}
    seed_scores = []
    for who in np.unique(people):
        utterances = people == who
        mask = np.repeat(utterances, lengths)
        vals = values[:, mask]
        row = summarize(y[mask], pred[mask], lengths[utterances], listeners[utterances])
        readers[str(who)] = {
            k: row[k]
            for k in ("words", "turns", "pearson", "within_pearson", "bce", "top1_hit", "top1_mass")
        }
        seed_scores.append([metrics.pearson(y[mask], p) for p in vals])
    summary["readers"] = readers
    summary["macro_pearson"] = float(np.mean([r["pearson"] for r in readers.values()]))
    summary["seeds"] = {
        str(s): {
            "macro_pearson": float(np.mean(np.array(seed_scores)[:, i])),
            "pearson": metrics.pearson(y, values[i]),
        }
        for i, s in enumerate(trial.SEEDS)
    }
    return summary


def calculate():
    pin = committed(trial.PREDICTIONS)
    predictions = checked(trial.PREDICTIONS, pin)
    _, table, groups, ids = trial.verified()
    if (
        ids != predictions["sources"]
        or set(trial.ARMS) != predictions["models"].keys()
        or predictions["folds"] != trial.folds({r: len(s) for r, s in groups.items()})
    ):
        raise ValueError("Unregistered forecast panel")
    lengths, people, authors, y, listeners = trial.cohort(table, groups)
    results = {}
    for arm in trial.ARMS:
        data = collect(arm, ids, predictions["models"][arm], lengths, people, authors)
        results[arm] = {}
        for key, scores in data.items():
            utterances = (
                authors == "test" if key.startswith("author_") else np.ones(len(people), bool)
            )
            words = np.repeat(utterances, lengths)
            results[arm][key] = evaluate(
                y[words], scores, lengths[utterances], people[utterances], listeners[utterances]
            )

    def readers(arm, field="pearson", kind="aligned"):
        return {reader: row[field] for reader, row in results[arm][kind]["readers"].items()}

    candidate = GATE["candidate"]
    gaps = {}
    for field in ("pearson", "within_pearson", "bce", "top1_hit", "top1_mass"):
        scores = readers(candidate, field)
        gaps[field] = {k: paired(scores, readers(k, field)) for k in trial.ARMS if k != candidate}
        gaps[field]["shifted"] = paired(scores, readers(candidate, field, "rotated"))
    against = {k: gaps["pearson"][k] for k in GATE["references"]}
    comparisons = {arm: paired(readers(arm), readers("raw")) for arm in trial.ARMS if arm != "raw"}
    return {
        "predictions": pin,
        "grader": committed(Path("scripts/v6_prominence_score.py")),
        "arms": results,
        "paired": gaps,
        "vs_raw": comparisons,
        "gate": decision(against, results[candidate]["author_aligned"]["pearson"]),
        "deployment": False,
        "reader_held_out_from_probe_only": True,
        "earlier_benchmark_exposure": True,
        "context": "entire_turn_reference_times_no_lexical_input",
        "paper_scope": "numerical_reference_no_matched_prediction_or_training_claim",
    }


if __name__ == "__main__":
    result = calculate()
    write_json(RESULT, result)
    for arm, d in result["arms"].items():
        print(
            arm,
            *(
                round(x, 5)
                for x in (
                    d["aligned"]["macro_pearson"],
                    d["rotated"]["macro_pearson"],
                    d["aligned"]["top1_hit"],
                    d["author_aligned"]["pearson"],
                    d["author_aligned"]["bce"],
                )
            ),
        )
    print(digest(RESULT), result["gate"])
