import argparse
import json
from pathlib import Path

import numpy as np

from scripts import v6_language_data as data
from scripts.v6_cache import cached, digest


def stats(y, pred, speakers):
    labels, groups = np.unique(y), np.unique(speakers)
    if (
        y.shape != pred.shape
        or speakers.shape != y.shape
        or not np.isin(pred, labels).all()
    ):
        raise ValueError("Invalid predictions")
    tab = np.zeros((len(labels), len(labels)), dtype=np.int64)
    np.add.at(tab, (np.searchsorted(labels, y), np.searchsorted(labels, pred)), 1)
    count = tab.sum(1)
    return {
        "WA": float(np.mean(y == pred)),
        "UA": float(np.mean(tab.diagonal() / count)),
        "WF1": float(
            np.average(2 * tab.diagonal() / (count + tab.sum(0)), weights=count)
        ),
        "macro_speaker_WA": float(
            np.mean([(y == pred)[speakers == s].mean() for s in groups])
        ),
    }


def paired(gains, speakers):
    spec = data.SPEC["uncertainty"]
    groups = np.unique(speakers)
    sums = np.array([gains[speakers == s].sum() for s in groups])
    sizes = np.array([(speakers == s).sum() for s in groups])
    n = len(sizes)
    ix = np.random.default_rng(spec["seed"]).integers(
        n, size=(spec["paired_bootstrap"], n)
    )
    draws = sums[ix].sum(1) / sizes[ix].sum(1)
    reduced = (sums.sum() - sums) / (sizes.sum() - sizes)
    return {
        "delta": float(np.mean(gains)),
        "ci": np.quantile(draws, [0.025, 0.975]).tolist(),
        "macro_speaker": float(np.mean(sums / sizes)),
        "drop_one_range": [float(reduced.min()), float(reduced.max())],
        "wins": int((sums > 1e-8).sum()),
        "losses": int((sums < -1e-8).sum()),
        "ties": int((abs(sums) <= 1e-8).sum()),
    }


def check(payload, splits, classes, n_target=None):
    held = payload["held"]
    fits = payload["fit"]
    probs = payload["probs"]
    shape = (
        (len(held), classes) if n_target is None else (len(splits), n_target, classes)
    )
    if not np.array_equal(
        held, np.concatenate([test for train, dev, test in splits])
    ) or fits.shape != (len(splits), 4):
        raise ValueError("Changed evaluation split")
    for (epoch, score, dv, te), (train, dev, test) in zip(fits, splits, strict=True):
        if not (
            1 <= epoch <= data.SPEC["readout"]["epochs"]
            and 0 <= score <= dv == len(dev)
            and te == len(test)
        ):
            raise ValueError("Invalid selection record")
    if (
        probs.shape != shape
        or (probs < 0).any()
        or (probs > 1).any()
        or not np.allclose(probs.sum(-1), 1, atol=1e-6, rtol=0)
    ):
        raise ValueError("Invalid posterior")


def read_output(name, arm, mode):
    from scripts import v6_language_fit as fit

    _source, pair, groups, labels, keep, classes, meta = fit.prepare(name, arm, mode)
    y = labels.numpy()
    n_target = None
    if pair:
        target = data.read(fit.paired_target(name))
        n_target = len(pair[1])
        y = np.array([x[-1] for x in target])[pair[1].numpy()]
        actors = np.array([x[1] for x in target])[pair[1].numpy()]
    else:
        actors = groups
    reports, votes, pred = [], [], []
    for seed in data.SPEC["folds"]["seeds"]:
        path = fit.outputs(name, arm, mode, seed)
        if not cached(path, meta | {"seed": seed}):
            raise ValueError(f"Missing or stale split output {path}")
        splits = [
            tuple(keep[ids] for ids in parts)
            for parts in data.folds(groups[keep], seed, "speaker" if pair else mode)
        ]
        with np.load(path) as payload:
            check(payload, splits, classes, n_target)
            p = payload["probs"]
            record = {
                "seed": seed,
                "sha": digest(path),
                "median_epoch": float(np.median(payload["fit"][:, 0])),
            }
            if pair:
                votes.append(p.mean(0, dtype=np.float64))
                guess = votes[-1].argmax(-1)
            else:
                guess = p.argmax(-1)[payload["held"].argsort()]
                record["unweighted_fold_WA"] = float(
                    np.mean([(guess[h] == y[h]).mean() for t, d, h in splits])
                )
            reports.append(record | stats(y, guess, actors))
            pred.append(guess)
    report = {
        "source": meta,
        "clips": len(y),
        "speakers": len(np.unique(actors)),
        "repeats": reports,
    }
    if pair:
        prediction = np.mean(votes, axis=0).argmax(1)
        report["ensemble"] = stats(y, prediction, actors)
        hits = (prediction == y).astype(float)
    else:
        report["overall"] = {
            k: float(np.mean([r[k] for r in reports])) for k in data.SPEC["metrics"]
        }
        hits = np.mean(np.array(pred) == y[None, :], axis=0)
    return report, hits, actors


def summarize(name, arms, mode):
    parts, correctness = {}, {}
    groups = None
    for arm in arms:
        parts[arm], hits, observed = read_output(name, arm, mode)
        if groups is not None and not np.array_equal(observed, groups):
            raise ValueError("Evaluation speakers changed")
        groups = observed
        correctness[arm] = hits
    contrasts = {}
    for a, b in data.SPEC["primary_contrasts"]:
        if a in correctness and b in correctness:
            contrasts[f"{a}_vs_{b}"] = paired(correctness[a] - correctness[b], groups)
    return {"models": parts, "contrasts": contrasts}


def report(arms, corpora, modes):
    return {
        "plan": digest(data.PLAN),
        "audit": digest(Path(__file__)),
        "corpora": {
            name: {m: summarize(name, arms, m) for m in modes} for name in corpora
        },
    }


def main():
    from scripts import v6_language_features as features
    from scripts.v6_language_fit import MODES

    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["status", "parents", "expanded"])
    parser.add_argument("--arms", nargs="+", choices=features.ARMS)
    parser.add_argument("--modes", nargs="+", choices=MODES)
    parser.add_argument("--corpora", nargs="+", choices=list(data.SPEC["archives"]))
    args = parser.parse_args()
    if args.stage == "status":
        print(
            json.dumps(
                report(
                    args.arms or features.ARMS,
                    args.corpora or list(data.SPEC["archives"]),
                    args.modes or MODES,
                ),
                indent=2,
            )
        )
        return
    if args.arms or args.modes or args.corpora:
        parser.error("Subsets only allowed in status")
    arms = [
        a
        for a in features.ARMS
        if args.stage == "expanded" or a not in ("continued", "wide")
    ]
    results = report(arms, list(data.SPEC["archives"]), MODES)
    if args.stage == "expanded":
        evidence = [
            d["speaker"]["contrasts"]["wide_vs_continued"]
            for d in results["corpora"].values()
        ]
        results["passes_width_gate"] = all(
            r["delta"] >= data.SPEC["minimum_wide_gain"] and r["ci"][0] > 0
            for r in evidence
        )
    output = data.PLAN.with_name(f"multilingual_{args.stage}.json")
    payload = json.dumps(results, indent=2, allow_nan=False) + "\n"
    if output.exists() and output.read_text() != payload:
        raise ValueError("Recorded score changed")
    if not output.exists():
        output.write_text(payload)
    print(output, digest(output))


if __name__ == "__main__":
    main()
