from __future__ import annotations

import hashlib

import numpy as np

from scripts.v6_reasoning_acts_panel import protocol


def _schema(values, layout, count):
    if set(values) != set(layout):
        raise ValueError("Unexpected fields")
    for key, (dtype, *shape) in layout.items():
        value = values[key]
        if (
            type(value) is not np.ndarray or value.dtype != np.dtype(dtype)
            or value.shape != (count, *shape) or not np.isfinite(value).all()
        ):
            raise ValueError(f"Invalid {key} array")


def _keys(rows):
    keys = [row.tobytes() for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Repeated recording id")
    return keys


def _triplet_mask(valid, rows):
    if (
        type(valid) is not np.ndarray or valid.shape != (rows.size,) or valid.dtype != np.bool_
        or not (valid[rows] == valid[rows[:, :1]]).all()
    ):
        raise ValueError("Expected a triplet-wide mask")


def digest(values):
    h = hashlib.sha256()
    for key in sorted(values):
        value = np.ascontiguousarray(values[key])
        h.update(repr((key, value.dtype.str, value.shape)).encode())
        h.update(memoryview(value).cast("B"))
    return h.hexdigest()


class Recordings:
    def __init__(self, split, bank):
        spec = protocol()
        layout = spec["split"][split]
        self.count = layout["rows"]
        _schema(bank, spec["audio"]["bank"], self.count)
        self.keys = _keys(bank["id"])
        self.actor = bank["actor"]
        self.phrase = bank["phrase"]
        self.valid = bank["valid"]
        self.bank = bank
        self.start, self.stop = layout["start"], layout["stop"]
        self.phrases = np.asarray(layout["pairs"], np.int64).ravel()
        self.rows = np.asarray(sorted(range(self.count), key=lambda i: (
            self.actor[i], self.phrase[i], self.keys[i]
        )), np.int64).reshape(-1, 3)
        actors = np.repeat(np.arange(self.start, self.stop), len(self.phrases))
        phrases = np.tile(self.phrases, self.stop - self.start)
        if (
            len(self.rows) != layout["triplets"]
            or not (self.actor[self.rows] == actors[:, None]).all()
            or not (self.phrase[self.rows] == phrases[:, None]).all()
        ):
            raise ValueError("Incomplete or incorrect recording grid")
        _triplet_mask(self.valid, self.rows)
        if any(bank[k][~self.valid].any() for k in ("prosody", "logits", "views")):
            raise ValueError("Incomplete triplets must be zeroed")
        self.sequence = np.zeros((self.count, 32), np.uint8)
        for i in np.flatnonzero(self.valid):
            self.sequence[i] = np.frombuffer(hashlib.sha256(bank["views"][i].tobytes()).digest(), np.uint8)
        if len({bytes(row) for row in self.sequence[self.valid]}) != int(self.valid.sum()):
            raise ValueError("Repeated acoustic sequence")

    def reject_overlap(self, train_id, train_sequence):
        if set(self.keys).intersection(_keys(train_id)):
            raise ValueError("Reused training recording")
        known = {bytes(x) for x in train_sequence if x.any()}
        if known.intersection(bytes(x) for x in self.sequence[self.valid]):
            raise ValueError("Reused training acoustic sequence")

    def join(self, labels):
        _schema(labels, protocol()["audio"]["targets"], self.count)
        index = dict(zip(_keys(labels["id"]), labels["act"], strict=True))
        if set(index) != set(self.keys):
            raise ValueError("Target ids do not match the capture")
        acts = np.asarray([index[key] for key in self.keys], np.int64)
        if not (np.sort(acts[self.rows], axis=1) == np.arange(3)).all():
            raise ValueError("Expected one recording per speech act")
        return acts

    def native_complete(self, native):
        _triplet_mask(native, self.rows)
        return native & self.valid

    def donors(self, seed=None):
        donors = np.empty(self.count, np.int64)
        if seed is None:
            donors[self.rows] = np.roll(self.rows, -1, axis=1)
        else:
            rng = np.random.Generator(np.random.PCG64(seed))
            donors[self.rows] = rng.permuted(self.rows, axis=1)
        return donors

    def cheap(self, route):
        if route == "light":
            return self.bank["prosody"]
        if route != "full":
            raise ValueError("Unknown act classifier")
        return np.concatenate([
            self.bank[k].reshape(self.count, -1) for k in ("views", "logits", "prosody")
        ], axis=1)

    def tokens(self, arm, posterior):
        if arm not in protocol()["adapter"]["fits"]:
            raise ValueError("Unknown adapter branch")
        out = np.zeros((self.count, 3, 980), np.float32)
        if arm in ("continuous", "shuffled", "terminal", "views"):
            x = self.bank["views"].reshape(self.count, 3, 960)
            out[:, :, :960] = x[:, 2:3]
            if arm != "terminal":
                out[:, 1:, :960] = np.diff(x, axis=1)
        if arm in ("continuous", "shuffled", "terminal", "prosody"):
            out[:, :, 960:] = self.bank["prosody"][:, None, :]
        if arm == "listener":
            out[:, :, :24] = self.bank["logits"].reshape(self.count, 3, 24)
        if arm in ("hard", "posterior"):
            validate_probs(posterior, self.valid)
            probs = posterior if arm == "posterior" else np.eye(3, dtype=np.float32)[posterior.argmax(axis=1)]
            out[:, :, :3] = probs[:, None, :]
        out[~self.valid] = 0
        return out


def validate_probs(p, valid):
    if (
        type(p) is not np.ndarray or p.dtype != np.float32 or p.shape != (len(valid), 3)
        or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()
        or not np.allclose(p[valid].sum(1), 1, rtol=0, atol=1e-6) or p[~valid].any()
    ):
        raise ValueError("Invalid or missing act probabilities")


def scale_fit(x, fit):
    if not fit.any() or fit.dtype != np.bool_ or fit.shape != (len(x),):
        raise ValueError("Empty or malformed fit selection")
    rows = x[fit]
    mean = rows.mean(0, dtype=np.float64)
    variance = rows.var(0, dtype=np.float64)
    return np.stack([mean, np.maximum(np.sqrt(variance), 1e-6)]).astype(np.float32)


def scale_apply(x, stats, valid):
    if (
        stats.shape != (2, *x.shape[1:]) or stats.dtype != np.float32
        or not np.isfinite(stats).all() or np.any(stats[1] < np.float32(1e-6))
    ):
        raise ValueError("Invalid training statistics")
    out = np.subtract(x, stats[0])
    np.divide(out, stats[1], out=out)
    np.clip(out, -6, 6, out=out)
    out[~valid] = 0
    return out
