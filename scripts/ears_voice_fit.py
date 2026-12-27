import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import softmax

from scripts import ears_voice_data as data
from scripts import ears_voice_features as features
from scripts.v6_cache import cached, digest, save

MOODS = ["sad", "happy", "disgusted", "angry", "fearful", "neutral", "surprised"]
REGULARIZER = 0.65
TEMPERATURE = 0.115
THRESHOLD = 0.19
ROOT = data.ROOT / "readout"


@dataclass(frozen=True)
class Probe:
    mean: np.ndarray
    scale: np.ndarray
    weight: np.ndarray

    def logits(self, x):
        return (x - self.mean) / self.scale @ self.weight

    def posterior(self, x):
        return softmax(self.logits(x) / TEMPERATURE, axis=-1)


def fit(x, y, classes, group=None):
    x = np.asarray(x, dtype=np.float64)
    if group is None:
        group = np.zeros(len(y), dtype=int)
    _, codes = np.unique(group, return_inverse=True)
    labels = y + classes * codes
    counts = np.bincount(labels)
    if np.any(counts == 0) or len(counts) != classes * (codes.max() + 1):
        raise ValueError("Missing source class")
    weights = 1 / counts[labels]
    weights /= weights.sum()
    mean = weights @ x
    scale = np.sqrt(weights @ ((x - mean) ** 2))
    scale[scale < 1e-7] = 1
    z = (x - mean) / scale
    targets = np.eye(classes)[y] - 1 / classes
    lhs = z.T * weights
    beta = np.linalg.solve(lhs @ z + REGULARIZER * np.eye(z.shape[1]), lhs @ targets)
    return Probe(mean, scale, beta)


def held_actor(x, y, speakers):
    scores = np.empty((len(y), len(data.STYLES)))
    for name in np.unique(speakers):
        test = speakers == name
        probe = fit(x[~test], y[~test], scores.shape[1])
        scores[test] = probe.posterior(x[test])
    return scores


def relation(first, second, k):
    delta = first[k] - second[k]
    if abs(delta) < THRESHOLD:
        return "same"
    return "first" if delta > 0 else "second"


def compare_styles(probs, y, speakers):
    n = len(data.STYLES)
    if len(y) % n or not np.array_equal(y, np.tile(np.arange(n), len(y) // n)):
        raise ValueError("Unmatched styles")
    baseline = data.STYLES.index("default")
    ok, tied = [], []
    for name in np.unique(speakers):
        keep = speakers == name
        if (
            keep.sum() < 2 * n
            or not np.all(np.diff(keep.nonzero()[0]) == 1)
            or keep.sum() % n
        ):
            raise ValueError("Insufficient complete readings per actor")
        clips = probs[keep].reshape(-1, n, n)
        for a, b in zip(clips, np.roll(clips, 1, axis=0), strict=True):
            for k in range(n):
                if k == baseline:
                    continue
                for asked in [k, baseline]:
                    other = baseline if asked == k else k
                    ok.append(relation(a[asked], a[other], asked) == "first")
                    for style in (k, baseline):
                        tied.append(relation(a[style], b[style], asked) == "same")
    return {
        key: {"correct": int(sum(flags)), "n": len(flags)}
        for key, flags in (("within_actor", ok), ("repeat_style", tied))
    }


def bank(name, arm):
    rows, _, lengths = data.unpack(data.ROOT, name, data.signature(name))
    target, key = features.locations(name, arm)
    if not cached(target, key):
        raise ValueError(f"Stale or missing features {target}")
    with np.load(target) as z:
        if not np.array_equal(z["lengths"], lengths):
            raise ValueError("Unexpected observation clock")
        x = z["features"].astype(np.float64)
        events = z["events"]
        aux = z["measure"]
    if (
        x.shape[0] != len(rows)
        or events.shape != (len(rows), 2)
        or aux.shape != (len(rows), len(features.Cues._fields))
    ):
        raise ValueError("Incompatible representation")
    return rows, x, events, aux


def styles(arm):
    rows, x, _, _ = bank("expresso", arm)
    speakers = np.array([r["speaker"] for r in rows])
    y = np.array([data.STYLES.index(r["label"]) for r in rows])
    p = held_actor(x, y, speakers)
    scores = compare_styles(p, y, speakers)
    scores["matched_seven"] = {"correct": int((p.argmax(1) == y).sum()), "n": len(y)}
    return fit(x, y, len(data.STYLES)), scores


def actor_readouts(arm):
    targets, inputs, groups = [], [], []
    for i, name in enumerate(data.REFERENCE["additional_sources"]):
        rows, x, _, _ = bank(name, arm)
        y = np.array(
            [
                MOODS.index(r["label"] if r["label"] != "calm" else "neutral")
                for r in rows
            ]
        )
        targets.append(y)
        inputs.append(x)
        groups.append(np.full(len(y), i))
        if name == "ravdess":
            include = np.array([r["label"] != "neutral" for r in rows])
            strong = np.array([int(r["strong"]) for r in rows])
            effort = fit(x[include], strong[include], 2)
    readings = fit(
        np.concatenate(inputs),
        np.concatenate(targets),
        len(MOODS),
        np.concatenate(groups),
    )
    transfer = {}
    for i, name in enumerate(data.REFERENCE["additional_sources"]):
        dev = np.concatenate(groups) != i
        probe = fit(
            np.concatenate(inputs)[dev],
            np.concatenate(targets)[dev],
            len(MOODS),
            np.concatenate(groups)[dev],
        )
        prediction = probe.logits(inputs[i]).argmax(1)
        transfer[name] = {
            "correct": int((prediction == targets[i]).sum()),
            "n": len(prediction),
        }
    return readings, effort, transfer


def locations(arm):
    inputs = {}
    for name in data.SOURCES:
        path, metadata = features.locations(name, arm)
        if not cached(path, metadata):
            raise ValueError(f"Invalid features {name}")
        inputs[name] = digest(path)
    return ROOT / (arm + ".npz"), {"features": inputs, "fit": digest(Path(__file__))}


def train(arm):
    path, meta = locations(arm)
    if cached(path, meta):
        print(arm, "cached", flush=True)
        return
    style, style_scores = styles(arm)
    mood, effort, transfer = actor_readouts(arm)
    audit = {"expressions": style_scores, "transfer": transfer}
    report = np.frombuffer(json.dumps(audit, sort_keys=True).encode(), np.uint8)
    arrays = {"report": report}
    for key, item in zip(
        ["style", "mood", "effort"], [style, mood, effort], strict=True
    ):
        arrays.update({f"{key}_{field}": array for field, array in vars(item).items()})
    save(path, meta, arrays)
    print(arm, audit, flush=True)


def load(arm):
    path, meta = locations(arm)
    if not cached(path, meta):
        raise ValueError("Unverified readout")
    with np.load(path) as contents:
        probes = [
            Probe(**{k: contents[f"{task}_{k}"] for k in Probe.__annotations__})
            for task in ("style", "mood", "effort")
        ]
        return probes, json.loads(contents["report"].tobytes())


if __name__ == "__main__":
    for arm in features.ARMS:
        train(arm)
