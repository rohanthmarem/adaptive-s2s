from __future__ import annotations

import numpy as np


LIMIT = 12
WHOLE, LEFT, GAP, RIGHT = range(4)
BEGIN, END, KEEP, CUT, RESUME, DELETE = range(6)


def segments(path, width):
    if not path:
        return ()
    if path[0] < 0 or path[-1] >= width or any(b <= a for a, b in zip(path, path[1:])):
        raise ValueError("Invalid evidence offsets")
    breaks = [(a, b) for a, b in zip(path, path[1:]) if b != a + 1]
    if not breaks:
        runs = ((path[0], len(path), WHOLE),)
    elif len(breaks) == 1:
        a, b = breaks[0]
        runs = ((path[0], a - path[0] + 1, LEFT), (a + 1, b - a - 1, GAP), (b, path[-1] - b + 1, RIGHT))
    else:
        raise ValueError("Multiple deleted intervals")
    if any(length > LIMIT for _, length, _ in runs):
        raise ValueError("Evidence exceeds registered run length")
    return runs


def _normalize(values):
    top = values.max(axis=-1)
    active = np.isfinite(top)
    offset = np.where(active, top, 0.0)
    terms = np.exp(values - offset[..., None])
    total = np.where(active, terms.sum(axis=-1), 1.0)
    return np.where(active, offset + np.log(total), -np.inf), terms / total[..., None]


class Lattice:
    def __init__(self, lengths):
        self.lengths = np.asarray(lengths, np.intp)
        if self.lengths.ndim != 1 or not self.lengths.size or self.lengths.min() <= 0:
            raise ValueError("Expected nonempty word sequences")
        self.width = int(self.lengths.max())
        self.shape = len(lengths), self.width, LIMIT
        ends = np.arange(self.width)[:, None] + np.arange(LIMIT)
        self.valid = ends < self.lengths[:, None, None]
        self.ends = ends.clip(max=self.width - 1)
        self.sizes = range(1, min(self.width, LIMIT + 1))

    def encode(self, paths):
        modes = np.zeros((self.shape[0], 3), np.float64)
        runs = np.zeros((*self.shape, 4), np.float64)
        for i, (path, n) in enumerate(zip(paths, self.lengths, strict=True)):
            pieces = segments(path, n)
            modes[i, min(2, len(pieces))] = 1.0
            for start, length, role in pieces:
                runs[i, start, length - 1, role] = 1.0
        return modes, runs

    def edges(self, tokens, runs):
        def interior(role):
            prefix = np.pad(tokens[..., role].cumsum(1), ((0, 0), (1, 0)))
            return prefix[:, self.ends + 1] - prefix[:, :-1, None]

        scores = runs.copy()
        kept = interior(KEEP)
        start = tokens[:, :, None, BEGIN]
        end = tokens[:, self.ends, END]
        scores[..., WHOLE] += start + kept + end
        scores[..., LEFT] += start + kept
        scores[..., RIGHT] += kept + end
        scores[..., GAP] += tokens[:, :, None, CUT] + interior(DELETE) + tokens[:, self.ends, RESUME]
        scores[~self.valid] = -np.inf
        return scores

    def token_gradient(self, grad):
        def bounds(counts):
            starts = counts.sum(axis=-1)
            ends = counts[..., 0].copy()
            for k in self.sizes:
                if k < LIMIT:
                    ends[:, k:] += counts[:, :-k, k]
            return starts, ends, (starts - ends).cumsum(1) + ends

        begin, _, _ = bounds(grad[..., WHOLE] + grad[..., LEFT])
        _, end, _ = bounds(grad[..., WHOLE] + grad[..., RIGHT])
        _, _, kept = bounds(grad[..., WHOLE] + grad[..., LEFT] + grad[..., RIGHT])
        cut, resume, deleted = bounds(grad[..., GAP])
        return np.stack((begin, end, kept, cut, resume, deleted), axis=-1)

    def _flanks(self, edges):
        left = np.full(self.shape, -np.inf)
        for size in self.sizes:
            left[:, size:, size - 1] = edges[:, :-size, size - 1, LEFT]
        return left, edges[..., RIGHT]

    def _options(self, modes, edges, left, right):
        right = np.pad(right, ((0, 0), (0, 1)), constant_values=-np.inf)
        whole = modes[:, 1, None, None] + edges[..., WHOLE]
        gap = modes[:, 2, None, None] + edges[..., GAP] + left[..., None] + right[:, self.ends + 1]
        rows = len(modes)
        return np.concatenate((modes[:, :1], whole.reshape(rows, -1), gap.reshape(rows, -1)), axis=1)

    def partition(self, modes, edges):
        left, right = self._flanks(edges)
        log_l, cond_l = _normalize(left)
        log_r, cond_r = _normalize(right)
        log_z, choices = _normalize(self._options(modes, edges, log_l, log_r))
        whole, gap = (p.reshape(self.shape) for p in np.split(choices[:, 1:], 2, axis=1))
        mode_grad = np.stack((choices[:, 0], whole.sum((1, 2)), gap.sum((1, 2))), axis=1)
        run_grad = np.zeros_like(edges)
        run_grad[..., WHOLE] = whole
        run_grad[..., GAP] = gap
        before = gap.sum(axis=-1)
        after = np.zeros_like(before)
        for size in self.sizes:
            run_grad[:, :-size, size - 1, LEFT] = before[:, size:] * cond_l[:, size:, size - 1]
            after[:, size:] += gap[:, :-size, size - 1]
        run_grad[..., RIGHT] = after[..., None] * cond_r
        return log_z, mode_grad, run_grad

    def best(self, modes, edges, *, allow_gap=True):
        if len(modes) != 1 or type(allow_gap) is not bool:
            raise ValueError("Expected one prior and a boolean gap switch")
        left, right = self._flanks(edges)
        scores = self._options(modes, edges, left.max(-1), right.max(-1))[0]
        count = self.width * LIMIT
        winner = int(np.argmax(scores if allow_gap else scores[:1 + count]))
        if not np.isfinite(scores[winner]):
            raise ValueError("Nonfinite path winner")
        if winner == 0:
            return ()
        kind, offset = divmod(winner - 1, count)
        start, k = divmod(offset, LIMIT)
        stop = start + k + 1
        if kind == 0:
            return tuple(range(start, stop))
        first = start - 1 - int(left[0, start].argmax())
        last = stop + 1 + int(right[0, stop].argmax())
        return (*range(first, start), *range(stop, last))
