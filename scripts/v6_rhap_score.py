import json
import re
from pathlib import Path

import numpy as np

from scripts import v6_rhap_words as rw
from scripts.v6_cache import digest
from scripts.v6_rhap_words import SPEC, fe, rh


def target(words):
    return np.array([w.targets[2] for w in words], dtype=bool)


def audit(words, scores):
    y = target(words)
    keep = np.array(
        [re.fullmatch(r"euh+", fe.canonical(w.text)) is None for w in words]
    )
    ids = np.array(list(fe.pairs(words)), dtype=int).reshape(-1, 2)
    a, b = ids.T
    duration = np.array([fe.length(w) for w in words])
    ratio = np.maximum(duration[a], duration[b]) / np.minimum(duration[a], duration[b])
    close = ratio <= 1.25
    out = {
        "n": len(y),
        "h": int(y.sum()),
        "not_euh": int(keep.sum()),
        "h_not_euh": int(y[keep].sum()),
        "pairs": len(a),
        "close": int(close.sum()),
        "all": {},
        "exclude_euh": {},
        "matched": {},
        "within_25": {},
        "confident": {},
    }
    for name, value in scores.items():
        if value.shape != y.shape or not np.all((value >= 0) & (value <= 1)):
            raise ValueError("Need one finite probability per word")
        out["all"][name] = fe.ap(y, value)
        out["exclude_euh"][name] = fe.ap(y[keep], value[keep])
        predicted = value >= SPEC["fit"]["precision_threshold"]
        out["confident"][name] = [int(y[predicted].sum()), int(predicted.sum())]
        correct = 0.5 + 0.5 * np.sign(value[a] - value[b])
        if len(a):
            out["matched"][name] = float(correct.mean())
        if close.any():
            out["within_25"][name] = float(correct[close].mean())
    return out


def alerts(rows, name):
    hits, total = np.sum([r["confident"][name] for r in rows], axis=0).tolist()
    positives = sum(r["h"] for r in rows)
    return {
        "alerts": total,
        "correct": hits,
        "precision": hits / total if total else None,
        "coverage": total / sum(r["n"] for r in rows),
        "recall": hits / positives if positives else None,
    }


def compare(rows, metric, name, reference):
    pairs = [
        (r[metric][name], r[metric][reference])
        for r in rows
        if r[metric].get(reference) is not None
    ]
    if not pairs:
        return {"recordings": 0}
    x, y = np.array(pairs, dtype=float).T
    change = x - y
    if not np.isfinite(change).all():
        raise ValueError("Incomplete paired metric")
    rng = np.random.default_rng(SPEC["seed"])
    draw = rng.choice(change, size=(SPEC["draws"], len(change))).mean(1)
    return {
        "recordings": len(change),
        "mean": float(x.mean()),
        "reference": reference,
        "reference_mean": float(y.mean()),
        "wins": int((change > 0).sum()),
        "delta": float(change.mean()),
        "ci95": np.quantile(draw, [0.025, 0.975]).tolist(),
    }


def combine(base, hidden, rotate):
    if hidden is None:
        if rotate:
            raise ValueError("Rotation requires acoustic features")
        return base
    if rotate:
        hidden = np.roll(hidden, len(hidden) // 2, axis=0)
    return np.column_stack([base, hidden]) if base is not None else hidden


def load():
    train, test = {}, {}
    for name, group, _, grid in rw.sources():
        ticks, _, _ = load_arm(name, rw.MODELS[0])
        words, _ = rh.tokens(rh.parse(grid.decode()), (ticks - fe.LAG) * fe.STEP)
        split = train if group in SPEC["train"] else test
        split[name] = words
    return train, test


def load_arm(name, arm):
    identity = digest(rw.DESIGN) + digest(Path(rw.__file__)) + fe.SPEC["models"][arm]
    return rw.read(rw.WORK / arm / (name + ".npz"), identity)


def rows_for(words, arm):
    records = {}
    for name, tokens in words.items():
        _, hidden, raw = load_arm(name, arm if arm != "raw" else rw.MODELS[0])
        records[name] = raw if arm == "raw" else hidden
        if len(records[name]) != len(tokens):
            raise ValueError("Inconsistent word count")
    return records


def train_model(x, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    opts = SPEC["fit"]
    head = LogisticRegression(
        C=opts["C"], max_iter=opts["max_iter"], random_state=SPEC["seed"]
    )
    scaler = StandardScaler().fit(x)
    head.fit(scaler.transform(x, copy=False), y)
    model = make_pipeline(scaler, head)
    if max(head.n_iter_) >= opts["max_iter"]:
        raise ValueError("Unconverged word probe")
    return model


def predict(train, test, features, acoustic, name, predictions):
    def matrix(key, rotate=False):
        return combine(features.get(key), acoustic.get(key), rotate)

    train_y = np.concatenate([target(words) for words in train.values()])
    sample = matrix(next(iter(train)))
    x = np.empty((len(train_y), sample.shape[1]), dtype=sample.dtype)
    offset = 0
    for key in train:
        rows = matrix(key)
        x[offset : offset + len(rows)] = rows
        offset += len(rows)
    if offset != len(x):
        raise ValueError("Incomplete training matrix")
    model = train_model(x, train_y)
    del x
    for key in test:
        for rotate in [False, True] if acoustic else [False]:
            tag = name + ("_rotated" if rotate else "")
            predictions[key][tag] = model.predict_proba(matrix(key, rotate))[:, 1]
    print(name, flush=True)


def score():
    train, test = load()
    predictions = {k: {} for k in test}
    visible = rw.crossfit(train, test)
    controls = {
        "timing": {k: v[0] for k, v in visible.items()},
        "text_timing": {k: np.column_stack(v) for k, v in visible.items()},
    }
    for control, data in controls.items():
        predict(train, test, data, {}, control, predictions)
    for arm in ["raw", *rw.MODELS]:
        acoustic = rows_for(train | test, arm)
        predict(train, test, {}, acoustic, arm, predictions)
        for control, data in controls.items():
            predict(train, test, data, acoustic, control + "_plus_" + arm, predictions)
        del acoustic
    rows = [audit(words, predictions[k]) for k, words in test.items()]
    primary = SPEC["primary"]
    names = list(rows[0]["all"])
    metrics = ("all", "exclude_euh", "matched", "within_25")
    result = {
        "protocol": digest(rw.DESIGN),
        "features": digest(Path(rw.__file__)),
        "scorer": digest(Path(__file__)),
        "train": {
            "recordings": len(train),
            "words": sum(map(len, train.values())),
            "h": sum(int(target(v).sum()) for v in train.values()),
        },
        "eval": {
            k: sum(r[k] for r in rows)
            for k in ("n", "h", "not_euh", "h_not_euh", "pairs", "close")
        },
        "primary": compare(rows, "all", primary, SPEC["baseline"]),
        "by_recording_vs_timing": {
            metric: {arm: compare(rows, metric, arm, SPEC["baseline"]) for arm in names}
            for metric in metrics
        },
        "controls": {
            metric: {
                arm: {
                    ref: compare(rows, metric, arm, ref)
                    for ref in (
                        prefix,
                        prefix + "_plus_v5",
                        prefix + "_plus_raw",
                        arm + "_rotated",
                    )
                }
                for prefix in controls
                for arm in [prefix + "_plus_" + rw.MODELS[-1]]
            }
            for metric in metrics
        },
        "threshold": {name: alerts(rows, name) for name in names},
    }
    (rw.WORK / "report.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(result["primary"])


if __name__ == "__main__":
    score()
