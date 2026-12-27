from dataclasses import dataclass

import numpy as np

from policy_iud import check
from policy_iud.respond import choose
from policy_iud.ridge import EPS, digest, folds, pairs


@dataclass(frozen=True)
class Readout:
    blocks: dict

    @classmethod
    def load(cls, path, checksum, name):
        check(path, checksum)
        prefix = name + "__"
        blocks = {}
        with np.load(path, allow_pickle=False) as archive:
            for key in archive.files:
                if key.startswith(prefix):
                    block = key[len(prefix):]
                    weights = archive[key]
                    scale = archive["scale__" + block]
                    if (
                        weights.ndim != 1 or not weights.size or weights.shape != scale.shape
                        or (scale < 1e-5).any() or not np.isfinite(weights).all() or not np.isfinite(scale).all()
                    ):
                        raise ValueError("Invalid action policy")
                    blocks[block] = (weights, scale)
        if not blocks:
            raise ValueError("Unknown fitted readout")
        return cls(blocks)

    def margin(self, features):
        result = 0.
        for key, (coefficient, scale) in self.blocks.items():
            row = np.asarray(features[key], dtype=float)
            if row.shape != scale.shape or not np.isfinite(row).all():
                raise ValueError("Expected one finite signed feature vector per block")
            result += float(np.sum(np.clip(row / scale, -6, 6) * coefficient))
        return result

    def answer(self, entry, features, mode="confirm", **constraints):
        if entry is None or features is None:
            return None, ""
        return choose(entry, self.margin(features), mode, **constraints)


def train_scales(selection, data, ids, labels, seed, model):
    order = selection["order"]
    if len(order) != len(labels) or set(order) != set(labels):
        raise ValueError("Training identities differ")
    table = pairs(order, labels)
    locations = {k: i for i, k in enumerate(ids)}
    positions = np.array([locations[k] for k in order])
    gold = np.array([labels[k]["word_id"] for k in order])
    valid = (data["status"][positions] == "ok") & (data["keys"][positions] == gold)

    def recompute(indices, key):
        values = data[key][positions[indices]].astype(float)
        return digest(np.maximum(np.sqrt(np.mean(values * values, axis=0)), 1e-5))

    for fold, (training, held) in zip(selection["crossed_folds"], folds(table, seed), strict=True):
        expected = training.usable(valid).indices()
        if (
            expected.tolist() != fold["train"] or held.indices().tolist() != fold["held"]
            or set(training.speaker) & set(held.speaker) or set(training.family) & set(held.family)
        ):
            raise ValueError("Speaker or family reused")
        for key, fingerprint in fold["scales"].items():
            if recompute(expected, key) != fingerprint:
                raise ValueError("Fold scaling used unexpected rows")
    indices = table.usable(valid).indices()
    for key, scale in model.items():
        if key.startswith("scale__") and recompute(indices, key[7:]) != digest(scale):
            raise ValueError("Deployment scaling used unexpected rows")


def independently_check(readout, data, margins):
    count = 0
    for i, expected in enumerate(margins):
        features = {name: data[name][i] for name in readout.blocks}
        actual = readout.margin(features)
        if abs(actual - expected) > 1e-10 or (actual < -EPS) != (expected < -EPS):
            raise ValueError("Single-recording evaluation changed the action")
        reflected = readout.margin({name: -x for name, x in features.items()})
        if abs(actual + reflected) > 1e-10:
            raise ValueError("Action scores depend on the candidate presentation order")
        count += 1
    return count
