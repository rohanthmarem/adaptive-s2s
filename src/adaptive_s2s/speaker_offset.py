from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ActorOffsets:
    groups: np.ndarray
    domains: np.ndarray
    values: np.ndarray

    @classmethod
    def fit(cls, x, votes, codes, actors, correction=True):
        if (
            x.ndim != 2
            or not x.size
            or x.dtype != np.float32
            or votes.shape != (len(x), 8)
            or codes.shape != (len(x),)
            or actors.shape != codes.shape
            or not np.issubdtype(codes.dtype, np.integer)
            or not np.isfinite(x).all()
            or not np.isfinite(votes).all()
            or np.any(votes < 0)
            or not np.allclose(votes.sum(1), 1, atol=1e-6, rtol=0)
        ):
            raise ValueError(
                "expected aligned training features and eight vote probabilities"
            )
        keys = list(zip(codes.tolist(), actors.tolist(), strict=True))
        indices = {key: i for i, key in enumerate(sorted(set(keys)))}
        domains = np.asarray([k[0] for k in indices])
        groups = np.array([indices[key] for key in keys])
        values = np.empty((len(indices), x.shape[1]), dtype=np.float64)
        counts = np.bincount(groups)[:, None]
        for code in np.unique(domains):
            source = domains == code
            if source.sum() < 2:
                raise ValueError("need a different training actor from the same domain")
            rows = codes == code
            features, target = (
                x[rows].astype(np.float64),
                votes[rows].astype(np.float64),
            )
            group = groups[rows] - np.flatnonzero(source)[0]
            size = counts[source]
            means = np.zeros((len(size), features.shape[1]))
            labels = np.zeros((len(size), target.shape[1]))
            np.add.at(means, group, features)
            np.add.at(labels, group, target)
            means /= size
            labels /= size
            offsets = means - features.mean(0)
            if correction:
                within = target - labels[group]
                residual = features - means[group]
                beta = np.linalg.solve(
                    within.T @ within + np.eye(8), within.T @ residual
                )
                offsets -= (labels - target.mean(0)) @ beta
            values[source] = offsets * (size / (size + 8))
        if not np.isfinite(values).all():
            raise ValueError("nonfinite speaker offsets")
        return cls(groups, domains, values)

    def draw(self, seed, epoch):
        if any(type(i) is not int or i < 0 for i in (seed, epoch)):
            raise ValueError("need nonnegative integer seed and epoch")
        rng = np.random.default_rng(seed + 961000 + epoch)
        donor = np.empty(len(self.domains), dtype=np.int64)
        for code in np.unique(self.domains):
            cycle = rng.permutation(np.flatnonzero(self.domains == code))
            donor[cycle] = np.roll(cycle, -1)
        return donor, rng.random((len(donor), 1))

    def shift(self, x, seed, epoch, rotated=False):
        if x.shape != (len(self.groups), self.values.shape[1]) or x.dtype != np.float32:
            raise ValueError("expected original training feature layout")
        donor, strength = self.draw(seed, epoch)
        delta = strength * (self.values[donor] - self.values)
        if rotated:
            delta *= np.random.default_rng(seed + 960000).choice(
                [-1.0, 1.0], size=x.shape[1]
            )
        result = (x + delta[self.groups]).astype(np.float32)
        if not np.isfinite(result).all():
            raise ValueError("nonfinite augmented features")
        return result
