from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from scripts import v6_span_reply as model
from scripts.v6_span_reply_lattice import segments


def _pool(ids, values, size):
    flat = ids.ravel()
    width = flat.size // int(np.prod(values.shape[:-1]))
    result = np.stack([
        np.bincount(flat, weights=np.repeat(channel.ravel(), width), minlength=size)
        for channel in np.moveaxis(values, -1, 0)
    ], axis=1)
    result[0] = 0.0
    return result


def _pullback(design, shapes, modes, runs):
    tokens = design.lattice.token_gradient(runs)
    return {
        "token": _pool(design.token, tokens, shapes["token"][0]),
        "document": _pool(design.document, modes, shapes["document"][0]),
        "segment": _pool(design.segment, runs, shapes["segment"][0]),
        "length": runs.sum(axis=(0, 1)),
    }


@dataclass(frozen=True, slots=True)
class Batch:
    design: model.Design
    observed: dict[str, np.ndarray]

    @classmethod
    def from_paths(cls, design, shapes, paths):
        gold = design.lattice.encode(paths)
        return cls(design, _pullback(design, shapes, *gold))

    def objective(self, weights):
        log_z, modes, runs = self.design.lattice.partition(*self.design.scores(weights))
        expected = _pullback(self.design, {k: w.shape for k, w in weights.items()}, modes, runs)
        loss = log_z.sum()
        for name, w in weights.items():
            loss -= (w * self.observed[name]).sum()
            expected[name] -= self.observed[name]
        return loss, expected


def prepare(labels, *, chunk=128):
    sentences = [model.surface.tokens((row.prior,)) for row in labels]
    topics = defaultdict(set)
    for row, words in zip(labels, sentences, strict=True):
        for word in words:
            topics[word.casefold()].add(row.topic)
        for path in (row.selected, *row.foils):
            segments(path, len(words))
    common = frozenset(key for key, values in topics.items() if len(values) >= 5)
    vocab = model.Vocabulary(common, {}, {}, {})
    slices = [slice(i, i + chunk) for i in range(0, len(labels), chunk)]
    designs = [model.features(vocab, sentences[part], build=True) for part in slices]
    batches = [
        Batch.from_paths(design, vocab.shapes(), [row.selected for row in labels[part]])
        for part, design in zip(slices, designs, strict=True)
    ]
    return vocab, batches


def objective(batches, weights):
    gradient = {k: np.zeros_like(w) for k, w in weights.items()}
    loss, count = 0.0, 0
    for batch in batches:
        part, derivatives = batch.objective(weights)
        count += batch.design.lattice.shape[0]
        loss += part
        for k, g in derivatives.items():
            gradient[k] += g
    loss /= count
    for k, w in weights.items():
        loss += 0.0001 * np.square(w).sum()
        gradient[k] = gradient[k] / count + 0.0002 * w
    if not np.isfinite(loss) or any(not np.isfinite(g).all() for g in gradient.values()):
        raise ValueError("Nonfinite span objective")
    return float(loss), gradient


def train(labels):
    vocab, batches = prepare(labels)
    weights, first, second = (
        {k: np.zeros(dims, np.float64) for k, dims in vocab.shapes().items()} for _ in range(3)
    )
    for step in range(1, 97):
        loss, gradients = objective(batches, weights)
        if step == 1:
            initial = loss
        for k, g in gradients.items():
            first[k] = 0.9 * first[k] + 0.1 * g
            second[k] = 0.999 * second[k] + 0.001 * np.square(g)
            weights[k] -= 0.1 * (first[k] / (1 - 0.9 ** step)) / (np.sqrt(second[k] / (1 - 0.999 ** step)) + 1e-8)
    selector = model.Selector(vocab, weights)
    model.arrays(selector)
    return selector, {
        "steps": step, "initial": initial, "last_before_update": loss,
        "common": len(vocab.common), "parameters": sum(v.size for v in weights.values()),
    }


def fit():
    from scripts import v6_copy_reply_training as teacher

    p43, p46, _ = teacher.training()
    if (len(p43), len(p46)) != (384, 384):
        raise ValueError("Unexpected P63 training inventory")
    selector, stats = train(p43 + p46)
    for name, labels in (("p43", p43), ("p46", p46)):
        sizes = [len(model.surface.tokens((row.prior,))) for row in labels]
        counts = [len(segments(row.selected, n)) for row, n in zip(labels, sizes, strict=True)]
        stats[name] = {
            "rows": len(labels), "null": counts.count(0), "contiguous": counts.count(1),
            "gap": counts.count(3), "gap_eligible": sum(size >= 3 for size in sizes),
            "foils_reachable": sum(len(row.foils) for row in labels),
        }
    return model.arrays(selector), stats
