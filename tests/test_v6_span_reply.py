from __future__ import annotations

import itertools
from dataclasses import replace

import numpy as np
import pytest

from scripts import v6_copy_reply as old
from scripts import v6_span_reply as model
from scripts import v6_span_reply_fit as fit
from scripts import v6_span_reply_lattice as graph
from scripts.v6_copy_reply_training import Label


def alternatives(n, allow_gap=True):
    for mask in itertools.product((False, True), repeat=n):
        path = tuple(i for i, keep in enumerate(mask) if keep)
        breaks = [i for i in range(1, len(path)) if path[i] != path[i - 1] + 1]
        if not path:
            yield path, 0, ()
        elif not breaks:
            yield path, 1, ((path[0], len(path) - 1, 0),)
        elif len(breaks) == 1 and allow_gap:
            k = breaks[0]
            yield path, 2, (
                (path[0], k - 1, 1), (path[k - 1] + 1, path[k] - path[k - 1] - 2, 2),
                (path[k], len(path) - k - 1, 3),
            )


def oracle(modes, tokens, runs, allow_gap=True):
    scored = []
    for path, mode, edges in alternatives(len(tokens), allow_gap):
        value = modes[mode] + sum(runs[key] for key in edges)
        if path:
            value += tokens[path[0], 0] + tokens[path[-1], 1] + tokens[list(path), 2].sum()
            cut = sorted(set(range(path[0], path[-1] + 1)) - set(path))
            if cut:
                value += tokens[cut[0], 3] + tokens[cut[-1], 4] + tokens[cut, 5].sum()
        scored.append((value, path, mode, edges))
    z = np.logaddexp.reduce([v for v, *_ in scored])
    mode_counts, run_counts = np.zeros_like(modes), np.zeros_like(runs)
    for value, path, mode, edges in scored:
        mass = np.exp(value - z)
        mode_counts[mode] += mass
        for key in edges:
            run_counts[key] += mass
    return max(scored)[1], z, mode_counts, run_counts


def test_exhaustive_partition_map_and_all_marginals_with_suffix_padding():
    rng = np.random.default_rng(825)
    sizes = [1, 5, 2, 7, 3, 6]
    lattice = graph.Lattice(sizes)
    modes = rng.normal(size=(len(sizes), 3))
    tokens = rng.normal(size=(len(sizes), max(sizes), 6))
    runs = rng.normal(size=(*lattice.shape, 4))
    z, dm, dr = lattice.partition(modes, lattice.edges(tokens, runs))
    for i, n in enumerate(sizes):
        expected, log_z, doc, projection = oracle(modes[i], tokens[i, :n], runs[i])
        assert z[i] == pytest.approx(log_z)
        np.testing.assert_allclose(dm[i], doc, atol=1e-12)
        np.testing.assert_allclose(dr[i], projection, atol=1e-12)
        one = graph.Lattice([n])
        scores = one.edges(tokens[i:i + 1, :n], runs[i:i + 1, :n])
        assert one.best(modes[i:i + 1], scores) == expected
        restricted, *_ = oracle(modes[i], tokens[i, :n], runs[i], False)
        assert one.best(modes[i:i + 1], scores, allow_gap=False) == restricted


def test_null_and_single_gap_compete_at_fixed_boundaries():
    g = graph.Lattice([6])
    modes = np.zeros((1, 3))
    scores = g.edges(np.zeros((1, 6, 6)), np.zeros((*g.shape, 4)))
    assert g.best(modes, scores) == ()
    modes[0, 1:] = 1
    assert g.best(modes, scores) == (0,)
    modes[0, 2] = 2
    assert g.best(modes, scores) == (0, 2)
    scores[0, 2, 1, graph.GAP] = 1000
    scores[0, 0, 1, graph.LEFT] = 2000
    scores[0, 4, 1, graph.RIGHT] = 5000
    assert g.best(modes, scores) == (0, 1, 4, 5)
    assert g.best(modes, scores, allow_gap=False) == (0,)
    assert all(np.isfinite(value).all() for value in g.partition(modes, scores))


@pytest.mark.parametrize("path", [(-1,), (2, 1), (4, 4), (2, 5, 7), tuple(range(13)), (1, 15), (40,)])
def test_unrepresentable_alignment_rejected(path):
    with pytest.raises(ValueError):
        graph.segments(path, 40)


def test_boundary_length_and_full_gap_are_reachable():
    n = 3 * graph.LIMIT
    g = graph.Lattice([n])
    path = (*range(12), *range(24, 36))
    modes, scores = g.encode([path])
    assert g.best(modes, g.edges(np.zeros((1, n, 6)), scores)) == path


def labels():
    result = []
    for i, topic in enumerate(("elm", "fern", "birch", "spruce", "oak", "pine")):
        paths = ((2, 3, 4), (2, 3, 6), ())
        for cue, gold in zip(("earlier", "later", "neither"), paths, strict=True):
            prior = f"someone might carry {topic} {100 + i} beside {600 + i} and prefer {cue}."
            words = old.tokens((prior,))
            fact = " ".join(words[j] for j in gold) or None
            result.append(Label(prior, fact, topic, gold, tuple(p for p in paths if p != gold)))
    return tuple(result)


def test_analytic_training_gradient_and_whole_batch_scaling():
    rows = labels()[:7] + (Label("small mix", "mix", "short", (1,), ()),)
    vocab, batches = fit.prepare(rows, chunk=3)
    full_vocab, full = fit.prepare(rows)
    assert full_vocab == vocab
    rng = np.random.default_rng(24)
    base = {k: rng.normal(scale=0.03, size=shape) for k, shape in vocab.shapes().items()}
    for k in ("document", "segment", "token"):
        base[k][0] = 0
    val, grad = fit.objective(batches, base)
    other, grad2 = fit.objective(full, base)
    assert other == pytest.approx(val)
    for k in model.FIELDS:
        np.testing.assert_allclose(grad[k], grad2[k], atol=1e-12)
        direction = rng.normal(size=base[k].shape)
        if k != "length":
            direction[0] = 0
        h = 1e-6
        plus, _ = fit.objective(batches, {**base, k: base[k] + h * direction})
        minus, _ = fit.objective(batches, {**base, k: base[k] - h * direction})
        assert (plus - minus) / (2 * h) == pytest.approx(float(np.sum(grad[k] * direction)), abs=2e-7)


def test_fit_refuses_unsupported_training_foil():
    bad = replace(labels()[0], foils=((1, 3, 6),))
    with pytest.raises(ValueError, match="Multiple"):
        fit.prepare((bad,))


@pytest.fixture(scope="module")
def trained():
    selector, stats = fit.train(labels())
    assert stats["last_before_update"] < stats["initial"]
    return selector


def test_lexical_reversal_abstention_and_novel_content(trained):
    selector = model.restore(model.arrays(trained))
    hidden = []
    for row in labels()[:3]:
        prior = row.prior.replace("elm", "juniper").replace("100", "972").replace("600", "042")
        words = old.tokens((prior,))
        path = model.select(selector, words)
        assert path == row.selected
        restricted = model.select(selector, words, allow_gap=False)
        assert len(graph.segments(restricted, len(words))) < 2
        hidden.append(model.select(selector, words, lexical=False))
    assert len(set(hidden)) == 1
    assert "juniper" not in trained.vocab.common
    assert all("972" not in field and "042" not in field for field in trained.vocab.token)


def test_packet_cannot_silently_change_features_or_padding(trained):
    items = model.arrays(trained)
    for key in ("token", "segment", "document"):
        broken = items[key].copy()
        broken[0] = 1
        with pytest.raises(ValueError, match="Padding"):
            model.restore({**items, key: broken})
    with pytest.raises(ValueError):
        model.restore({**items, "grammar": np.append(items["grammar"], np.uint8(32))})
    with pytest.raises(ValueError):
        model.restore({**items, "length": items["length"].astype(np.float32)})
