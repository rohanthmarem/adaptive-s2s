import itertools
import math
from dataclasses import replace

import numpy as np
import pytest

from scripts import v6_copy_reply as model
from scripts import v6_copy_reply_fit as fit
from scripts import v6_copy_reply_training as train


def toy():
    features = model.index(["bias", "w2:bird", "w2:<num>"])
    contexts = model.index(["bias", "ready:-1/-1", "p5", "p6", "inside"])
    vocabulary = model.SPECIAL + ("=Try", "=Maybe")
    size = len(contexts)
    weights = np.zeros((2 * size, len(vocabulary)))
    weights[0, 0] = 1
    weights[size + 1, 5:7] = (-5, 5)
    weights[2:5, 2] = 4
    return model.State(
        frozenset(("bird",)), features, np.array([-1., 2., 2., 0.]), vocabulary, contexts, weights,
    )


def finite_difference(fn, values):
    grad = np.empty_like(values)
    for where in np.ndindex(values.shape):
        epsilon = np.zeros_like(values)
        epsilon[where] = 1e-6
        grad[where] = (fn(values + epsilon) - fn(values - epsilon)) / 2e-6
    return grad


@pytest.mark.parametrize("transition", [-1.3, 0.0, 1.2])
def test_crf_matches_all_subsets_including_termination_padding(transition):
    scores = np.array([[0.25, -1.2, 0.5], [-1.2, 0.3, -np.inf], [-4.0, -np.inf, -np.inf]])
    z, positive, adjacent = fit.crf(scores, transition)
    for i, length in enumerate((3, 2, 1)):
        paths = np.asarray(list(itertools.product((0, 1), repeat=length)))
        joined = np.sum(paths[:, :-1] * paths[:, 1:], axis=1)
        logits = paths @ scores[i, :length] + joined * transition
        probs = np.exp(logits) / np.exp(logits).sum()
        assert z[i] == pytest.approx(np.log(np.exp(logits).sum()))
        np.testing.assert_allclose(probs @ paths, positive[i, :length])
        assert not positive[i, length:].any()
        assert adjacent[i] == pytest.approx(probs @ joined)
        viterbi = model.viterbi(scores[i, :length], transition)
        selected = np.isin(np.arange(length), viterbi)
        chosen = logits[(paths == selected).all(axis=1)]
        assert chosen.shape == (1,) and chosen[0] == pytest.approx(logits.max(), abs=1e-12)
    assert model.viterbi([0.0, 0.0], 0.0) == ()
    assert model.viterbi([-1.2, 0.3], 1.2) == (1,)


@pytest.mark.parametrize("contrast", [False, True])
def test_structured_gradient_includes_both_alternatives(contrast):
    labels = (
        train.Label("a b c", "a c", "a", (0, 2), ((), (0, 1))),
        train.Label("a c", "a c", "a", (0, 1), ()),
    )
    batch = fit.tag_batch(labels)
    theta = np.linspace(-0.3, 0.2, len(batch.features) + 1)
    loss, grad = batch.objective(theta, contrast)
    assert 0 < loss < 20
    expected = finite_difference(lambda x: batch.objective(x, contrast)[0], theta)
    np.testing.assert_allclose(grad, expected, rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize("contrast", [False, True])
def test_next_operation_gradient_groups_competing_prefixes(contrast):
    label = train.Label("red bird 3", "bird 3", "bird", (1, 2), ())
    absent = train.Label("no bird 4", None, "bird", (), ())
    samples = (
        train.Example(label, ("Try bird 3.", "Bird 3."), False),
        train.Example(label, ("Maybe bird 3?", "Try bird 3?"), True),
        train.Example(absent, ("Which?", "Maybe?"), None),
    )
    batch = fit.generation_batch(samples, np.array([-1., 1., 1.]))
    assert not (batch.rivals & (batch.counts > 0)).any()
    assert not (batch.rivals & ~batch.valid).any()
    assert batch.rivals[:, 0].any()
    assert not np.any(batch.rivals[~batch.valid[:, 1], 1:len(model.SPECIAL)])
    assert not any("3" in op for op in batch.vocabulary)
    shape = batch.design.shape[1], len(batch.vocabulary)
    weights = np.linspace(-0.2, 0.4, math.prod(shape)).reshape(shape)
    _, gradient = batch.objective(weights, contrast)
    direction = np.cos(np.arange(weights.size)).reshape(weights.shape)
    check = finite_difference(lambda f: batch.objective(weights + direction * f, contrast)[0], np.asarray(0.0))
    assert check == pytest.approx(float((direction * gradient).sum()), abs=1e-8)


def test_alignment_and_presentation_are_literal():
    assert train.align(("a", "x", "b", "A", "b", "a", "b"), "a b") == (3, 4)
    assert train.align(("a", "x", "b", "a"), "a b") == (0, 2)
    assert train.align(("a", "x", "b", "a"), None) == ()
    with pytest.raises(ValueError):
        train.align(("x", "z"), "x y")
    row = train.Label("red bird 19 33", "bird 33", "bird", (1, 3), ())
    assert train.demonstrate(row, "Bird 33.") == ("initial", "space", "=.", "end")
    with pytest.raises(ValueError):
        train.demonstrate(row, "Bird 19 33.")
    with pytest.raises(ValueError):
        train.demonstrate(row, "Bird 33 or 19?")
    with pytest.raises(ValueError):
        train.demonstrate(row, "bird 33. ")


def test_distinct_topics_and_decimal_masking():
    rows = [train.Label(f"token unique{i} {20+i}", None, str(i // 2), (), ()) for i in range(10)]
    assert train.common_words(rows[:-1]) == frozenset(("token",))
    assert train.common_words(rows[:8]) == frozenset()
    baseline = tuple(model.evidence_features(("token", "17", "near", "44"), frozenset({"near"})))
    assert baseline == tuple(model.evidence_features(("token", "44", "near", "17"), frozenset({"near"})))
    assert baseline[1] != baseline[3]


def test_immutable_trace_and_context_independent_numbers():
    state = model.restore(model.arrays(toy()))
    prior = ("red bird by 867",)
    negative = model.realize(state, prior, 0)
    assert negative.text == "Try bird 867" and negative.stopped
    assert negative.selected == (1, 3)
    assert model.audit(state, prior, negative) == 2
    assert model.realize(state, prior, 0.05).text == "Maybe bird 867"
    assert model.realize(state, prior, 0.05, continuous=True).text == ""
    assert model.realize(state, prior, 0.9, copy=False).text == "Maybe"
    assert model.realize(state, ("red bird by 100",), 0.9).text == "Maybe bird 100"
    for change in [
        {"text": "Try bird 869"}, {"sources": (-1, 1, 1, -1)}, {"selected": (3, 1)},
        {"selected": (1, 1)}, {"selected": (1,)}, {"stopped": False}, {"operations": (0, 2, 2, 0)},
        {"operations": (5, 2, 2, 8)}, {"operations": (5, 2, 2), "sources": (-1, 1, 3), "stopped": False},
    ]:
        with pytest.raises(ValueError):
            model.audit(state, prior, replace(negative, **change))


def test_no_eos_or_mandatory_copy():
    state = toy()
    state.weights.fill(0.0)
    state.weights[0, 5] = 2.0
    prior = ("red bird 50",)
    reply = model.realize(state, prior, 1.0)
    assert len(reply.operations) == model.CAP and not reply.stopped
    assert model.audit(state, prior, reply) == 0 and reply.selected
    assert 0 <= reply.timings_ns[0] <= reply.timings_ns[1] <= reply.timings_ns[2]


@pytest.mark.parametrize("margin", [float("nan"), float("inf"), None, True, np.bool_(True), "2"])
def test_margin_validation(margin):
    with pytest.raises(ValueError):
        model.realize(toy(), ("a",), margin)


def test_serialization_rejects_bad_shapes_and_data_and_noncanonical_indices():
    state = toy()
    weights = state.weights.copy()
    weights[0, 0] = np.nan
    for invalid in [
        replace(state, tags=state.tags[:-1]), replace(state, weights=weights),
        replace(state, vocabulary=(*state.vocabulary[:-1], "=222")),
        replace(state, contexts={"a": False}), replace(state, common=frozenset({"88"})),
    ]:
        with pytest.raises(ValueError):
            model.arrays(invalid)
    data = model.arrays(state)
    with pytest.raises(ValueError):
        model.restore(data | {"grammar": np.append(data["grammar"], np.uint8(32))})
