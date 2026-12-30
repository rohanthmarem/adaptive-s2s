from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.special import log_softmax

from scripts import v6_reply_token as rt
from scripts import v6_reply_token_fit as fit
from scripts.reasoning_direct_store import file_hash


def parameters():
    dictionary = np.array([[2, 7, -1], [2, 8, -1], [0, 1, -1], [1, 1, 2], [3, 7, 8]], dtype=np.int64)
    critic = np.zeros((6, 19))
    critic[1, 0], critic[2, 0] = -4, 4
    critic[1, 11], critic[2, 11] = 2, -2
    critic[3, 6], critic[4, 10], critic[5, 1] = 1, -2, 3
    acoustic = np.zeros((100, 11))
    acoustic[0, 0], acoustic[1, 1], acoustic[2, 3] = 4, 4, 8
    return {"center": np.zeros(99), "scale": np.ones(99), "acoustic": acoustic,
            "regression": np.zeros((12, 99)), "basis": np.eye(99, 8), "dictionary": dictionary,
            "prior": np.r_[np.full(5, .2), np.full(6, 1/3)], "critic": critic}


def logits():
    scores = np.full(rt.VOCAB, -20, np.float16)
    scores[7], scores[8] = 0, -.25
    return scores


def test_shift_preserves_all_nonshortlisted_log_probabilities():
    head = rt.Head(parameters())
    token = head.prepare(np.zeros(99), [1, 2])
    frozen = logits()
    raw = frozen.copy()
    adjustment = head.adjust(token, (), raw)
    assert (adjustment.base, adjustment.winner, adjustment.ids) == (7, 8, (7, 8))
    assert np.array_equal(raw, frozen)
    moved = raw.astype(float)
    moved[list(adjustment.ids)] += adjustment.deltas
    p, q = log_softmax(raw.astype(float)), log_softmax(moved)
    assert np.argmax(q) == adjustment.winner
    outside = np.ones(rt.VOCAB, dtype=bool)
    outside[list(adjustment.ids)] = False
    np.testing.assert_allclose(q[outside], p[outside], rtol=0, atol=1e-12)
    for target in (7, 8, 42, *rt.STOPS):
        assert q[target] - p[target] == pytest.approx(adjustment.at(target), abs=1e-12)
    assert all(adjustment.at(stop) == 0 for stop in rt.STOPS)


def test_guard_rejects_outside_ties_and_shifted_reserved_winner():
    raw = logits().astype(float)
    raw[8] = -.8
    scores = np.array([0., -4., 0.])
    ids = np.array([7, 8])
    shifted = rt.shift(raw, 7, ids, scores)
    assert shifted.winner == 8
    for challenger in (2, *rt.STOPS, rt.VOCAB - 1):
        values = raw.copy()
        values[challenger] = raw[8] + shifted.at(8)
        assert values[challenger] < raw[7]
        result = rt.shift(values, 7, ids, scores)
        assert (result.winner, result.reason, result.ids) == (7, "outside", ())
        values[challenger] = -.08
        assert rt.shift(values, 7, ids, scores).reason == "outside"


def test_candidate_threshold_and_ties_are_stable():
    values = logits().astype(float)
    values[:40] = 0
    assert rt.support(values, 0).tolist() == list(range(32))
    values[:40] = -2.01
    values[13] = -2
    values[19] = 0
    assert rt.support(values, 19).tolist() == [19, 13]
    values[19], values[13] = 1, 0
    tie = rt.shift(values, 19, np.array([19, 13]), np.array([0., -1., 0.]))
    assert tie.winner == 13


def test_disabled_late_and_reserved_actions_are_exact_identities():
    head = rt.Head(parameters())
    audio = np.zeros(99)
    raw = logits()
    for token in (None, head.prepare(None, [], arm="text"), head.prepare(audio, [], arm="p40")):
        identity = head.adjust(token, [], raw)
        assert identity == rt.Adjustment((), (), 7, 7, "disabled")
    full = head.prepare(audio, [1])
    assert head.adjust(full, [1]*rt.LIMIT, raw) == rt.Adjustment((), (), 7, 7, "late")
    for stop in (*rt.STOPS, rt.VOCAB - 1):
        frozen = raw.copy()
        frozen[stop] = 1
        assert head.adjust(full, [], frozen) == rt.Adjustment((), (), stop, stop, "reserved")
    raw[2] = np.nan
    with pytest.raises(ValueError, match="base_logits"):
        head.adjust(None, [], raw)


def test_equal_prefix_evidence_uses_no_future_and_respects_all_blocks():
    head = rt.Head(parameters())
    context = [1, 2, 1]
    token = head.prepare(np.zeros(99), context)
    for left, right in (([7, 8, 11], [7, 8, 25]), ([7], [8])):
        prefix = left[:-1]
        assert head.adjust(token, prefix, logits()) == head.adjust(token, right[:-1], logits())
        ids = np.array([1, 7, 8, 13])
        observed = head._alternatives(token, tuple(prefix), ids)
        expected = [head.evidence(token, prefix), *(head.evidence(token, prefix + [i]) for i in ids)]
        np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-12)
    assert head.evidence(token, [7, 8]) != head.evidence(token, [8, 7])
    assert head.prepare(np.zeros(99), [1, 2]).context != head.prepare(np.zeros(99), [2, 1]).context


def test_online_axes_donor_and_bypass_use_the_same_predicted_code():
    head = rt.Head(parameters())
    recipient, donor = np.zeros(99), np.zeros(99)
    donor[0] = -.5
    all_arms = [head.prepare(recipient, [1], arm=a) for a in ("full", "hard", "soft", "p40")]
    exchanged = head.prepare(recipient, [1], arm="donor", donor=donor)
    assert all(t.code == exchanged.code == 0 for t in all_arms)
    assert exchanged == head.prepare(donor, [1])
    assert exchanged.residual != all_arms[0].residual
    assert all_arms[0].style == all_arms[2].style
    assert all_arms[1].style == (1., 0., 0., 0., 0., 1., 0., 0., 1., 0., 0.)
    assert all(t.residual is None for t in all_arms[1:])
    donor[1] = 6
    assert head.listen(donor).categories[0] == 3 and head.listen(donor).code == 0
    with pytest.raises(ValueError, match="donor_emotion"):
        head.prepare(recipient, [1], arm="donor", donor=donor)
    with pytest.raises(ValueError, match="conditioning_arm"):
        head.prepare(recipient, [1], arm="donor")
    with pytest.raises(ValueError, match="text_input"):
        head.prepare(recipient, [1], arm="text")


@pytest.mark.parametrize("ids", [[True], [2, False], [rt.ORDINARY], [4.5], [-1], [], [[1]]])
def test_control_or_ambiguous_ids_rejected(ids):
    with pytest.raises(ValueError):
        rt.lexical(ids)


def test_state_requires_finite_immutable_shape_and_authenticated_bytes(tmp_path):
    original = parameters()
    head = rt.Head(original)
    original["critic"][0, 0] = np.nan
    assert np.isfinite(head.critic).all()
    with pytest.raises(ValueError):
        head.critic.setflags(write=True)
    with pytest.raises(ValueError, match="numeric_matrix"):
        rt.Head(original)
    broken = parameters()
    broken["dictionary"][1] = broken["dictionary"][0]
    with pytest.raises(ValueError, match="dictionary_entry"):
        rt.Head(broken)
    path = tmp_path.resolve() / "state.npz"
    np.savez(path, **parameters())
    assert rt.load(path, file_hash(path)).prepare(np.zeros(99), [7]) == head.prepare(np.zeros(99), [7])
    with pytest.raises(ValueError, match="head_identity"):
        rt.load(path, "c"*64)


@pytest.mark.parametrize("width", [11, 19])
def test_penalized_weighted_loss_matches_finite_difference(width):
    rng = np.random.default_rng(5040)
    x = rng.normal(size=(9, 4))
    labels = np.column_stack([np.eye(n)[np.arange(9) % n] for n in (5, 3, 3)])
    target = np.column_stack((labels, rng.normal(size=(9, 8))))[:, :width]
    params = rng.normal(size=5*width)
    weights = np.arange(1, 10) / 9
    value, gradient = fit.objective(params, x, target, weights)
    sparse_value, sparse_gradient = fit.objective(params, csr_matrix(x), target, weights)
    assert value == pytest.approx(sparse_value, abs=1e-10)
    np.testing.assert_allclose(gradient, sparse_gradient, atol=1e-10)
    for direction in rng.normal(size=(4, len(params))):
        left = fit.objective(params - direction*1e-6, x, target, weights)[0]
        right = fit.objective(params + direction*1e-6, x, target, weights)[0]
        assert (right-left)/2e-6 == pytest.approx(float(gradient @ direction), abs=1e-6)


def test_df_is_document_level_and_every_training_turn_has_equal_total_weight():
    contexts = ((11, 11, 11, 2), (9, 2), (7, 2))
    replies = ((12, 9, 4), (12,), (12, 9, 7, 7))
    vocab = fit.dictionary(contexts, replies)
    assert set(vocab) == {(0, 2, -1), (2, 12, -1), (2, 9, -1), (3, 12, 9)}
    x, rows, weights = fit.prefix_matrix(contexts, replies, vocab)
    np.testing.assert_allclose(np.bincount(rows, weights=weights), 1)
    assert x.shape == (11, 4)
    np.testing.assert_allclose(x[0].toarray(), [[1 / np.sqrt(7), 0, 0, 0]])
    np.testing.assert_allclose(x[2].toarray(), [[1 / np.sqrt(7), *(3 * [1 / np.sqrt(3)])]])


def test_grouped_oof_shapes_and_end_to_end_toy_fit():
    rng = np.random.default_rng(712)
    n = 180
    features = rng.normal(size=(n, rt.WIDTH))
    features[:, -1] = 3.0
    labels = np.array([[i % 5, (i // 2) % 3, (i // 5) % 3] for i in range(n)])
    examples = fit.Examples(features, labels, tuple(f"root_{i // 2}" for i in range(n)),
                            tuple((21, 4 + i % 7) for i in range(n)), tuple((8, 9 + i % 5) for i in range(n)))
    params, audit = fit.fit(examples)
    assert audit["prefix_parity"] and audit["prefixes"] == n * 3 and audit["components"] == n // 2
    assert sum(fold["held"] for fold in audit["acoustic"]["folds"]) == n
    assert all(fold["held"] % 2 == 0 for fold in audit["acoustic"]["folds"])
    assert params["scale"][-1] == 0.0
    assert np.all(params["basis"][np.abs(params["basis"]).argmax(axis=0), np.arange(8)] > 0)
    assert rt.Head(params).listen(features[0]).code in (0, 1, 2)
