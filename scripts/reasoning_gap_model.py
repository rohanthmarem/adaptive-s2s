from dataclasses import dataclass

import numpy as np
from reasoning_gap_data import ACTIONS, PLAN, require

TRAINING = PLAN["training"]
GRID = TRAINING["gain_weights_powers_of_two"]
WEIGHTS = np.exp2(np.arange(GRID["from"], GRID["to"] + GRID["step"] / 2, GRID["step"]))
ARMS = tuple(TRAINING["arms"])
FITS = tuple(key for key in ARMS if key != "fixed" and not key.startswith("gamma_int8"))


@dataclass(slots=True)
class Moments:
    widths: tuple
    gram: np.ndarray
    cross: np.ndarray
    mass: float = 0.0

    @classmethod
    def empty(cls, widths, outputs):
        dim = sum(widths) + 1
        return cls(widths, np.zeros((dim, dim)), np.zeros((dim, outputs)))

    def add(self, blocks, target, weight):
        require(
            tuple(b.shape[1] for b in blocks) == self.widths
            and target.ndim == 2
            and target.shape[1] == self.cross.shape[1]
            and weight > 0,
            "Malformed ridge sample",
        )
        x = np.column_stack((*blocks, np.ones(len(target))))
        self.gram += (x.T @ x) * weight
        self.cross += (x.T @ target) * weight
        self.mass += len(target) * weight

    def fit(self, exclude=None):
        gram, cross, mass = self.gram, self.cross, self.mass
        if exclude is not None:
            gram = gram - exclude.gram
            cross = cross - exclude.cross
            mass -= exclude.mass
        require(mass > 0, "Empty training partition")
        gram, cross = gram / mass, cross / mass
        mean, base = gram[-1, :-1], cross[-1]
        cov = gram[:-1, :-1] - np.outer(mean, mean)
        spread = np.sqrt(
            np.maximum(1e-8, cov.diagonal()) * np.repeat(self.widths, self.widths)
        )
        cov /= spread[:, None]
        cov /= spread[None, :]
        cov.flat[:: len(cov) + 1] += TRAINING["ridge"]
        xy = (cross[:-1] - np.outer(mean, base)) / spread[:, None]
        coef = np.linalg.solve(cov, xy) / spread[:, None]
        weights = np.vstack([coef, base - mean @ coef])
        require(np.isfinite(weights).all(), "Non-finite solution")
        return weights


def predict(blocks, weights):
    x = np.column_stack(blocks).astype(np.float64, copy=False)
    return x @ weights[:-1] + weights[-1]


def required(arm):
    columns = ["vad"]
    if arm != "vad":
        columns.append("raw")
    name = arm.removesuffix("_cue")
    if name not in ("raw", "vad"):
        columns.append(name)
    if arm.endswith("_cue") and name == "raw":
        columns.append("small")
    return tuple(columns)


def blocks(values, arm, cue=None):
    result = [values[k] for k in required(arm)]
    if arm.endswith("_cue"):
        if arm == "raw_cue":
            result.pop()
        require(cue is not None and cue.shape == (len(result[0]), 1), "Missing cue")
        result.append(np.column_stack((cue, np.maximum(cue - 0.5, 0))))
    return tuple(result)


def choose(output, prices=WEIGHTS):
    require(
        output.ndim == 2
        and output.shape[1] == len(ACTIONS) * 2
        and np.isfinite(output).all(),
        "Invalid predicted utility components",
    )
    cost, gain = np.split(output, 2, axis=1)
    actions = np.array(ACTIONS, dtype=np.int16)
    return np.column_stack(
        [actions[np.argmax(gain * weight - cost, axis=1)] for weight in prices]
    )


def choices(values, models):
    panels = {
        "fixed": np.broadcast_to(
            np.asarray(ACTIONS, dtype=np.int16), (len(values["vad"]), len(ACTIONS))
        )
    }
    for arm in ARMS[1:]:
        base = arm.replace("gamma_int8", "small")
        cue = None
        if arm.endswith("_cue"):
            source = "gamma_int8" if arm.startswith("gamma_int8") else "small"
            cue = predict((values[source],), models["cue"])
        panels[arm] = choose(predict(blocks(values, arm, cue), models[base]))
    return panels
