import numpy as np
import pytest

from scripts import ears_voice_fit as fit


def test_balanced_ridge_is_channel_and_offset_invariant():
    x = np.array([[1, 8, 0], [1, 6, 0], [3, -1, 0], [4, -2, 0]], float)
    labels = np.array([0, 0, 1, 1])
    base = fit.fit(x, labels, 2)
    pred = base.logits(x)
    altered = x * [200, 0.1, 1] + [30, 4, 1]
    relocated = fit.fit(altered, labels, 2)
    np.testing.assert_allclose(pred, relocated.logits(altered), atol=1e-5)
    assert np.argmax(pred, axis=1).tolist() == labels.tolist()
    np.testing.assert_allclose(base.posterior(x).sum(axis=1), 1)
    with pytest.raises(ValueError):
        fit.fit(x, labels, 3)


def test_crossfit_pair_evidence_is_only_between_recordings_from_one_speaker():
    n = 7
    labels = np.tile(np.arange(n), 6)
    who = np.repeat(["a", "b", "c"], 2 * n)
    x = np.eye(n)[labels]
    est = fit.held_actor(x, labels, who)
    assert np.array_equal(est.argmax(axis=1), labels)
    result = fit.compare_styles(est, labels, who)
    assert result["within_actor"]["correct"] == result["within_actor"]["n"]
    assert result["repeat_style"]["correct"] == result["repeat_style"]["n"]
    with pytest.raises(ValueError):
        fit.compare_styles(est, labels, np.arange(len(x)))
    with pytest.raises(ValueError):
        fit.compare_styles(est, labels[::-1], who)


def test_paired_contrast_preserves_order_and_abstains_for_same_evidence():
    prob = np.eye(7) * 0.93 + 0.01
    assert fit.relation(prob[0], prob[1], 0) == "first"
    assert fit.relation(prob[1], prob[0], 0) == "second"
    assert fit.relation(prob[0], prob[0], 0) == "same"
    assert fit.relation(prob[2], prob[3], 0) == "same"
    assert fit.relation(prob[4], prob[3], 4) == "first"


def test_speech_cannot_borrow_missing_labels_or_unordered_rows():
    who = np.repeat(["x", "y"], 7)
    with pytest.raises(ValueError):
        fit.held_actor(np.eye(14), np.repeat([0, 1], 7), who)
