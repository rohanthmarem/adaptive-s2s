import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from adaptive_s2s.tick_packets import TickPackets, cuts, pack

PLAN_PATH = Path("experiments/encoder_v6/packet_plan.json")
PLAN = json.loads(PLAN_PATH.read_bytes())
TUNE = PLAN["tuning"]
LEARNED = ("learned", "acoustic")
STRIDE = {"dense": 1, "uniform2": 2, "uniform4": 4, "uniform4_late": 4, "lagged": 4}


@dataclass(frozen=True)
class Signal:
    name: str
    hidden: np.ndarray
    energy: np.ndarray
    probabilities: np.ndarray

    def __post_init__(self):
        n = len(self.hidden)
        if (
            not self.name
            or self.hidden.ndim != 2
            or not self.hidden.size
            or not np.isfinite(self.hidden).all()
            or self.energy.shape != (n,)
            or self.probabilities.shape != (n, 2)
            or not np.isfinite(self.energy).all()
            or not np.isfinite(self.probabilities).all()
            or (self.probabilities < 0).any()
            or (self.probabilities > 1).any()
        ):
            raise ValueError("Incomplete tick signals")


def signals(data):
    x = data.hidden.astype(np.float32)
    norm = np.maximum(np.linalg.norm(x, axis=1), 1e-8)
    cosine = np.einsum("ij,ij->i", x[1:], x[:-1]) / (norm[1:] * norm[:-1])
    change = np.abs(np.diff(data.probabilities, axis=0)).max(axis=1)
    return {
        "energy": np.pad(np.abs(np.diff(data.energy)), (1, 0)),
        "cosine": np.pad(1 - np.clip(cosine, -1, 1), (1, 0)),
        "cue_change": np.pad(change, (1, 0)),
        "cue_mass": data.probabilities.max(axis=1),
    }


def thresholds(train):
    samples = {name: [] for name in TUNE["threshold_methods"]}
    for data in train:
        for key, values in signals(data).items():
            samples[key].append(values[1::8].copy())
    result = {}
    for name, parts in samples.items():
        if not parts:
            raise ValueError("Missing training data")
        array = np.concatenate(parts)
        if not len(array) or not np.isfinite(array).all():
            raise ValueError("Invalid training distribution")
        result[name] = np.quantile(
            array, TUNE["quantiles"], method=TUNE["quantile_method"]
        ).tolist()
    return result


def jitter_flags(n, recording):
    code = hashlib.sha256(recording.encode()).hexdigest()[:8]
    rng = np.random.default_rng(TUNE["seed"] ^ int(code, 16))
    starts = np.arange(2, n, 4)
    chosen = starts + rng.integers(0, 4, size=len(starts))
    hit = np.zeros(n, bool)
    hit[chosen[chosen < n]] = True
    return hit


def candidate(data, method, *, threshold=None, router=None, salience=None):
    n = len(data.hidden)
    if method in STRIDE:
        step = STRIDE[method]
        ends = np.append(np.arange(step, n, step, dtype=np.int64), n)
        p = pack(data.hidden, ends, delayed=method == "uniform4_late")
        if method != "lagged":
            return p
        shifted = np.zeros_like(p.vectors)
        shifted[8:] = p.vectors[:-8]
        return TickPackets(shifted, p.lengths, p.released)
    if method in TUNE["threshold_methods"] and threshold is not None and np.isfinite(threshold):
        values = signals(data)[method] if salience is None else salience
        hit = values >= threshold
    elif method in LEARNED and router is not None:
        hit = router(data.hidden)
    elif method == "jitter":
        hit = jitter_flags(n, data.name)
    elif method == "offset":
        hit = np.zeros(n, dtype=bool)
    else:
        raise ValueError(f"Missing or invalid cut policy for {method}")
    if np.shape(hit) != (n,):
        raise ValueError("Cut signals do not cover every tick")
    return pack(data.hidden, cuts(hit), delayed=True)


def clocks(data, packets):
    n = len(data.hidden)
    wait = np.repeat(packets.released, packets.lengths) - np.arange(n)
    if packets.lengths.max() > 7 or wait.max() > 7 or wait.min() < 0:
        raise ValueError("Packet timing outside the registered range")
    error = packets.decode() - data.hidden
    return {
        "ticks": n,
        "packets": len(packets.vectors),
        "bytes": packets.vectors.nbytes + packets.lengths.nbytes,
        "widths": np.bincount(packets.lengths, minlength=8)[1:].tolist(),
        "release_ticks": np.bincount(wait, minlength=8).tolist(),
        "mse": float(np.square(error, out=error).mean(dtype=np.float64)),
    }


def gate_passed(uniform, lagged):
    first, second = uniform["by_team"], lagged["by_team"]
    if len(first) != 5 or first.keys() != second.keys():
        raise ValueError("Incomplete team comparison")
    return bool(
        uniform["macro"] >= 0.4
        and all(np.mean(first[k]) > np.mean(second[k]) for k in first)
    )
