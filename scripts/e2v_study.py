import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from e2v_causal import agreed, causal_data
from e2v_distill import ARMS, SEEDS, infer
from e2v_features import ROOT, V5, datasets, digest, load_features
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from train_v5_ranking import _fit_convex_axis_weight

from adaptive_s2s.causal_prosody import RANKING_AXES, load_causal_student

SPLITS = ("train", "validation", "test")
CORPORA = ("ravdess", "cremad")
DRAWS = 10000


def save(name, obj):
    (ROOT / f"{name}.json").write_text(json.dumps(obj, indent=2, allow_nan=False))


def split_indices(rows):
    return tuple(np.flatnonzero([r["split"] == split for r in rows]) for split in SPLITS)


def counts(rows):
    return {
        split: {"n": len(idx), "speakers": len({rows[i]["speaker"] for i in idx})}
        for split, idx in zip(SPLITS, split_indices(rows), strict=True)
    }


def interval(values):
    return np.quantile(values, [0.025, 0.975]).tolist()


def bootstrap(rows, hits, seed=20261226):
    speakers, cluster = np.unique([r["speaker"] for r in rows], return_inverse=True)
    samples = np.random.default_rng(seed).integers(len(speakers), size=(DRAWS, len(speakers)))
    sizes = np.bincount(cluster)
    n = sizes[samples].sum(1)
    draws, metrics = {}, {}
    for key, x in hits.items():
        assert len(rows) == len(x) and np.isfinite(x).all()
        correct = np.bincount(cluster, weights=x)
        draws[key] = correct[samples].sum(1) / n
        metrics[key] = {
            "correct": float(x.sum()),
            "accuracy": float(x.mean()),
            "ci95": interval(draws[key]),
            "by_speaker": {s: [float(h), int(k)] for s, h, k in zip(speakers, correct, sizes, strict=True)},
        }
    return {"n": len(rows), "speakers": len(speakers), "models": metrics}, draws


def contrast(report, draws, a, b):
    diff = report["models"][a]["accuracy"] - report["models"][b]["accuracy"]
    report.setdefault("differences", {})[f"{a}_minus_{b}"] = {
        "delta": diff,
        "ci95": interval(draws[a] - draws[b]),
    }


def probe(x, y, train, val, test):
    scaler = StandardScaler().fit(x[train])
    xt, xv = scaler.transform(x[train]), scaler.transform(x[val])
    results = []
    for c in (0.0001, 0.001, 0.01, 0.1, 1, 10):
        reg = {"alpha": 1 / c} if "alpha" in LogisticRegression().get_params() else {"C": c}
        head = LogisticRegression(**reg, max_iter=1500, tol=1e-6).fit(xt, y[train])
        assert head.n_iter_.max() < head.max_iter
        loss = log_loss(y[val], head.predict_proba(xv))
        results.append((loss, c, head))
    loss, c, head = min(results)
    return head.predict(scaler.transform(x[test])), {"C": c, "val_log_loss": float(loss)}


def recognition(clips):
    keys = [r["path"] for r in clips]
    causal, logits = causal_data("affect", keys)
    features = {"emotion2vec": load_features("affect", keys), "causal": causal}
    y = np.array([r["label_idx"] for r in clips])
    reference = {}
    for mode in ("default", "fitted"):
        records = json.loads((ROOT / f"v5_{mode}.json").read_text())
        reference[mode] = {r["id"]: r["pred_tone"] for r in records}
    results, predictions = {}, {}
    for corpus in CORPORA:
        idx = np.flatnonzero([r["corpus"] == corpus for r in clips])
        rows = [clips[i] for i in idx]
        train, val, test = [idx[indices] for indices in split_indices(rows)]
        pred, tuning = {}, {}
        for name, x in features.items():
            pred[name], tuning[name] = probe(x, y, train, val, test)
        test_rows = [clips[i] for i in test]
        pred["v5_raw"] = logits[test, : rows[0]["n_classes"]].argmax(1)
        hits = {name: (arr == y[test]).astype(float) for name, arr in pred.items()}
        for mode, by_id in reference.items():
            hits[f"v5_{mode}"] = np.array([by_id[r["id"]] == r["label"] for r in test_rows], float)
        predictions[corpus] = {
            "ids": [r["id"] for r in test_rows],
            "labels": y[test].tolist(),
            "predictions": {k: v.tolist() for k, v in pred.items()},
        }
        subsets = {corpus: np.ones(len(test_rows), bool)}
        if corpus == "cremad":
            subsets["cremad_agreed"] = np.array([agreed(r) for r in test_rows])
        for name, keep in subsets.items():
            subset = [r for r, use in zip(test_rows, keep, strict=True) if use]
            report, draws = bootstrap(subset, {k: x[keep] for k, x in hits.items()})
            for k, arr in pred.items():
                report["models"][k]["balanced_accuracy"] = float(
                    balanced_accuracy_score(y[test][keep], arr[keep])
                )
            for mode, by_id in reference.items():
                report["models"][f"v5_{mode}"]["abstained"] = sum(not by_id[r["id"]] for r in subset)
            for k in ("causal", "v5_fitted", "v5_default", "v5_raw"):
                contrast(report, draws, "emotion2vec", k)
            results[name] = report | {"fit_counts": counts(rows), "tuning": tuning}
    save("recognition", results)
    save("recognition_predictions", predictions)


def rank_hits(labels, scores):
    labels = np.asarray(labels)
    assert np.isin(labels, ("A", "B")).all()
    return np.where(np.abs(scores) < 1e-12, 0.5, (scores > 0) == (labels == "A"))


def directions(pairs, turns):
    row = {key: i for i, key in enumerate(turns)}
    return np.array([[row[p["corpus"], p["meeting"], *span] for span in p["spans"]] for p in pairs])


def rank_design(vectors, indices, train, reduce):
    fit = np.unique(indices[train])
    x = StandardScaler().fit(vectors[fit]).transform(vectors)
    if reduce:
        reducer = PCA(n_components=128, svd_solver="full").fit(x[fit])
        x = reducer.transform(x)
    return x[indices].astype(np.float32)


def rank_fit(x, labels, train, val, test):
    va = val[np.isin(labels[val], ("A", "B"))]
    candidates = []
    for reg in (0.005, 0.02, 0.05, 0.12, 0.25, 0.5, 1.0, 5.0, 20.0):
        for tie in (0.0, 0.15):
            w = _fit_convex_axis_weight(x[train, 0], x[train, 1], labels[train], reg, tie)
            scores = (x[va, 0] - x[va, 1]) @ w
            auc = roc_auc_score(labels[va] == "A", scores)
            candidates.append((float(auc), reg, tie, w))
    auc, reg, tie, w = max(candidates, key=lambda c: c[0])
    return (x[test, 0] - x[test, 1]) @ w, {"val_auc": auc, "l2": reg, "tie_weight": tie, "width": len(w)}


def speaker_rows(rows):
    cam = {"SBC044_s0", "SBC059_s0"}
    return [r | {"speaker": "SBC_0151"} if r["speaker"] in cam else r for r in rows]


def earlier_ami_training():
    files = [Path("data/conversation") / folder / "manifest.json" for folder in ("", "ami_scenario")]
    return {
        s
        for path in files
        for r in json.loads(path.read_text())
        if r["split"] == "train"
        for s in r["speakers"].values()
    }


def rank_report(rows, axis, predictions, selected):
    rows = [r for r, keep in zip(rows, selected, strict=True) if keep]
    predictions = {k: v[selected] for k, v in predictions.items()}
    y = np.array([r[axis] for r in rows])
    hits = {k: rank_hits(y, v) for k, v in predictions.items()}
    report, draws = bootstrap(speaker_rows(rows), hits)
    for name, v in predictions.items():
        report["models"][name]["auc"] = float(roc_auc_score(y == "A", v))
    for name in ("causal", "v5"):
        contrast(report, draws, "emotion2vec", name)
        contrast(report, draws, "emotion2vec_full", name)
    return report


def ranking(pairs, turns):
    train, val, test = split_indices(pairs)
    ids = directions(pairs, turns)
    e2v = load_features("turns", turns)
    causal, _ = causal_data("turns", turns)
    designs = {
        "emotion2vec": rank_design(e2v, ids, train, True),
        "causal": rank_design(causal, ids, train, True),
        "emotion2vec_full": rank_design(e2v, ids, train, False),
    }
    scores = {"ids": [pairs[i]["pair_id"] for i in test]}
    with np.load(ROOT / "v5_rank.npz") as f:
        assert np.array_equal(f["ids"], scores["ids"])
        v5 = f["diff"]
    exposed = earlier_ami_training()
    unseen = np.array([pairs[i]["speaker"] not in exposed for i in test])
    results = {
        "splits": counts(pairs),
        "unique_turns": len(turns),
        "prior_ami_training": dict(Counter(pairs[i]["speaker"] for i in test[~unseen])),
        "test_speaker_merge": {"SBC_0151": ["SBC044_s0", "SBC059_s0"]},
    }
    for j, axis in enumerate(RANKING_AXES):
        labels = np.array([p[axis] for p in pairs])
        pred, tuning = {}, {}
        for name, x in designs.items():
            pred[name], tuning[name] = rank_fit(x, labels, train, val, test)
        pred["v5"] = v5[:, j]
        scores[axis] = {k: v.tolist() for k, v in pred.items()}
        keep = np.isin(labels[test], ("A", "B"))
        rows = [pairs[i] for i in test]
        report = rank_report(rows, axis, pred, keep)
        report["excluding_prior_ami_training"] = rank_report(rows, axis, pred, keep & unseen)
        report["tuning"] = tuning
        report["labels"] = {
            s: dict(Counter(labels[idx])) for s, idx in zip(SPLITS, (train, val, test), strict=True)
        }
        results[axis] = report
    save("ranking", results)
    save("ranking_predictions", scores)


def distillation(clips):
    keys = [r["path"] for r in clips]
    stem, mask = causal_data("affect", keys, True)
    _, _, test = split_indices(clips)
    test_rows = [clips[i] for i in test]
    data = stem, mask, torch.tensor([r["n_classes"] for r in clips])
    labels = np.array([r["label_idx"] for r in test_rows])
    preds = {"v5_raw": []} | {arm: [] for arm in ARMS}
    for name, group in preds.items():
        for seed in SEEDS if name in ARMS else [None]:
            path = V5 if seed is None else ROOT / f"{name}_{seed}.pt"
            model, _, _ = load_causal_student(path)
            group.append(infer(model, data, torch.from_numpy(test)).argmax(1).numpy())
    hits = {k: np.array(v) == labels for k, v in preds.items()}
    reports, resamples = {}, {}
    for i, corpus in enumerate((*CORPORA, "cremad_agreed")):
        keep = np.array(
            [
                r["corpus"] == corpus or (corpus == "cremad_agreed" and r["corpus"] == "cremad" and agreed(r))
                for r in test_rows
            ]
        )
        rows = [r for r, use in zip(test_rows, keep, strict=True) if use]
        mean_hits = {k: v[:, keep].mean(0) for k, v in hits.items()}
        report, draws = bootstrap(rows, mean_hits, 20261226 + i)
        for k, v in hits.items():
            report["models"][k]["per_seed"] = v[:, keep].mean(1).tolist()
        contrast(report, draws, "distilled", "control")
        contrast(report, draws, "distilled", "v5_raw")
        resamples[corpus] = draws
        reports[corpus] = report
    aggregate = {"models": {}}
    draws = {}
    for k in hits:
        values = np.mean([reports[c]["models"][k]["per_seed"] for c in CORPORA], axis=0)
        draws[k] = np.mean([resamples[c][k] for c in CORPORA], axis=0)
        aggregate["models"][k] = {
            "accuracy": float(values.mean()),
            "per_seed": values.tolist(),
            "ci95": interval(draws[k]),
        }
    contrast(aggregate, draws, "distilled", "control")
    contrast(aggregate, draws, "distilled", "v5_raw")
    reports["equal_corpus_mean"] = aggregate
    save("distillation", {"seeds": SEEDS, "counts": counts(clips), **reports})
    save(
        "distillation_predictions",
        {
            "ids": [r["id"] for r in test_rows],
            "labels": labels.tolist(),
            "seeds": SEEDS,
            "predictions": {k: np.array(v).tolist() for k, v in preds.items()},
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=["recognition", "ranking", "distillation", "all"], default="all", nargs="?"
    )
    stage = parser.parse_args().stage
    torch.set_num_threads(2)
    clips, pairs, turns = datasets()
    for name, run, args in [
        ("recognition", recognition, (clips,)),
        ("ranking", ranking, (pairs, turns)),
        ("distillation", distillation, (clips,)),
    ]:
        if stage in (name, "all"):
            run(*args)
            print(name, digest(ROOT / f"{name}.json"), flush=True)
