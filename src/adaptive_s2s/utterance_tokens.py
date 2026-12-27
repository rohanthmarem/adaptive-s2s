from dataclasses import dataclass

import numpy as np


def equal_time_slots(values, lengths, count):
    values = np.asarray(values)
    lengths = np.asarray(lengths)
    if (
        lengths.ndim != 1
        or not lengths.size
        or lengths.dtype.kind not in "iu"
        or lengths.min() < 1
        or not isinstance(count, (int, np.integer))
        or count <= 0
        or values.ndim != 2
        or values.shape[1] == 0
        or lengths.sum() != len(values)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Expected complete utterances and a positive slot count")
    slots = np.empty((len(lengths), count, values.shape[1]), np.float32)
    positions = np.arange(count + 1, dtype=np.int64)
    offset = 0
    for row, length in enumerate(lengths.tolist()):
        edges = positions * length
        times = np.arange(length + 1, dtype=np.int64) * count
        overlap = np.minimum(edges[1:, None], times[None, 1:]) - np.maximum(
            edges[:-1, None], times[None, :-1]
        )
        weights = np.maximum(overlap, 0) / length
        slots[row] = weights @ values[offset : offset + length]
        offset += length
    return slots


def _closest(samples, centers):
    target = np.empty(len(samples), dtype=np.uint8)
    square = (centers * centers).sum(1)
    for start in range(0, len(samples), 1024):
        x = samples[start : start + 1024]
        distances = square - 2 * (x @ centers.T)
        target[start : start + len(x)] = distances.argmin(1)
    return target


def _lloyd(x, k, iterations, rng):
    centers = x[rng.choice(len(x), k, replace=False)].copy()
    last = None
    for _ in range(iterations):
        assignment = _closest(x, centers)
        if last is not None and np.array_equal(assignment, last):
            break
        counts = np.bincount(assignment, minlength=k)
        total = np.zeros_like(centers, dtype=np.float64)
        np.add.at(total, assignment, x)
        used = counts > 0
        centers[used] = total[used] / counts[used, None]
        last = assignment
    return centers


@dataclass(frozen=True)
class ProductVocabulary:
    mean: np.ndarray
    scale: np.ndarray
    permutation: np.ndarray
    vectors: np.ndarray

    def __post_init__(self):
        if (
            self.vectors.ndim != 3
            or self.vectors.shape[0] < 1
            or not 2 <= self.vectors.shape[1] <= 256
            or self.vectors.shape[2] < 1
            or self.mean.shape != (self.vectors.shape[0] * self.vectors.shape[2],)
            or self.mean.shape != self.scale.shape
            or self.permutation.shape != self.mean.shape
            or self.permutation.dtype.kind not in "iu"
            or not np.array_equal(np.sort(self.permutation), np.arange(len(self.mean)))
            or not np.isfinite(self.mean).all()
            or not np.isfinite(self.scale).all()
            or np.any(self.scale <= 0)
            or not np.isfinite(self.vectors).all()
        ):
            raise ValueError("Invalid product vocabulary")

    @classmethod
    def fit(cls, slots, *, blocks, centers, iterations, seed):
        x = np.asarray(slots, dtype=np.float32)
        if (
            x.ndim != 3
            or not x.size
            or blocks < 1
            or x.shape[2] % blocks
            or not 2 <= centers <= min(256, x.shape[0] * x.shape[1])
            or iterations < 1
            or not np.isfinite(x).all()
        ):
            raise ValueError("Expected finite slot batches and valid codebook sizes")
        rng = np.random.default_rng(seed)
        flat = x.reshape(-1, x.shape[2])
        mean = flat.mean(0, dtype=np.float64).astype("f")
        scale = flat.std(0, dtype=np.float64).clip(min=1e-5).astype("f")
        order = rng.permutation(len(mean))
        split = np.split(((flat - mean) / scale)[:, order], blocks, axis=1)
        vectors = np.stack([
            _lloyd(np.ascontiguousarray(group), centers, iterations, rng)
            for group in split
        ])
        return cls(mean, scale, order, vectors)

    def state(self):
        return {
            "mean": self.mean,
            "scale": self.scale,
            "permutation": self.permutation,
            "vectors": self.vectors,
        }

    def encode(self, slots):
        x = np.asarray(slots, dtype=np.float32)
        if x.ndim < 1 or x.shape[-1] != len(self.mean) or not np.isfinite(x).all():
            raise ValueError("Unexpected slot values")
        flat = x.reshape(-1, x.shape[-1])
        normalized = ((flat - self.mean) / self.scale)[:, self.permutation]
        parts = np.split(normalized, len(self.vectors), axis=1)
        ids = np.stack([
            _closest(group, centers)
            for group, centers in zip(parts, self.vectors, strict=True)
        ], axis=-1)
        return ids.reshape(*x.shape[:-1], len(self.vectors))

    def decode(self, ids):
        ids = np.asarray(ids)
        if (
            ids.ndim < 1
            or ids.dtype != np.uint8
            or ids.shape[-1] != len(self.vectors)
            or np.any(ids >= self.vectors.shape[1])
        ):
            raise ValueError("Invalid product token sequence")
        x = self.vectors[np.arange(len(self.vectors)), ids]
        hidden = x.reshape(*ids.shape[:-1], len(self.mean))[..., np.argsort(self.permutation)]
        return hidden * self.scale + self.mean

    def tables(self, weight, bias):
        weight = np.asarray(weight, dtype=np.float32)
        bias = np.asarray(bias, dtype=np.float32)
        if (
            weight.ndim != 2
            or weight.shape[1] != len(self.mean)
            or bias.shape != (weight.shape[0],)
            or not np.isfinite(weight).all()
            or not np.isfinite(bias).all()
        ):
            raise ValueError("Invalid audio token embedding projection")
        dim = self.vectors.shape[-1]
        groups = self.permutation.reshape(len(self.vectors), dim)
        decoded = self.vectors * self.scale[groups][:, None] + self.mean[groups][:, None]
        table = decoded @ weight.T[groups]
        table[0] += bias
        return table
