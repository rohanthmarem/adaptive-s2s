import numpy as np
import pytest

from scripts import v6_lego_crossfit as cf


def test_history_resets_and_does_not_require_any_future_audio():
    calls = [np.array([0, 1, 2]), np.array([3, 4])]
    x = np.array([[3.0, 1], [2, 1], [4, -2], [3, 1], [4, 2]])
    past, delayed = cf.history(x, calls)
    np.testing.assert_allclose(past, [[0, 0], [-1, 0], [1.5, -3], [0, 0], [1, 1]])
    np.testing.assert_allclose(delayed, [[0, 0], [3, 1], [2, 1], [0, 0], [3, 1]])
    x[2] = 105
    again, shifted = cf.history(x, calls)
    np.testing.assert_array_equal(again[[0, 1, 3, 4]], past[[0, 1, 3, 4]])
    np.testing.assert_array_equal(shifted, delayed)


def test_per_call_pair_weight_is_independent_of_number_of_comparisons():
    calls = [np.arange(2), np.arange(2, 5), np.arange(5, 7)]
    ratings = np.array([1, 2, 3, 2, 1, 1, 1])
    i, j, w = cf.pairs(calls, ratings)
    np.testing.assert_allclose(w, [0.5, 1 / 6, 1 / 6, 1 / 6])
    assert (ratings[j] > ratings[i]).all()
    x = np.array([[0.0, 1], [1, 1], [0, 1], [0.5, 1], [1, 1], [2, 1], [3, 1]])
    fit = cf.solve(x[j] - x[i], w)
    assert fit[0] > 0 and abs(fit[1]) < 1e-10
    with pytest.raises(ValueError):
        cf.pairs(calls, np.ones_like(ratings))


def test_hidden_call_annotations_cannot_change_its_predictions():
    x = np.column_stack([np.tile([1, 2, 3], 12), np.ones(36)])
    calls = [np.arange(j, j + 3) for j in range(0, 36, 3)]
    y = x[:, 0].copy()
    original, _ = cf.crossfit({"learned": x}, calls, y)
    y[:6] *= -1
    y[:6] += 5
    reverse, _ = cf.crossfit({"learned": x}, calls, y)
    np.testing.assert_array_equal(original["learned"][:6], reverse["learned"][:6])
    assert original["learned"][1] > original["learned"][0]
    assert original["learned"][9] != reverse["learned"][9]


def test_metrics_are_defined_with_silent_and_unvoiced_frames():
    row = cf.prosody(np.zeros((12, 42)))
    assert row.shape == (22,) and np.isfinite(row).all()
    assert not row.any()
    with pytest.raises(ValueError):
        cf.prosody(np.ones((0, 42)))


def test_no_matching_failed_transcripts_and_reset_between_calls():
    records = [
        {
            "turn": k,
            "asr": t,
            "length": 1.0,
            "barge_in": 0,
            "low_asr_confidence": -0.5,
            "rms": 0.1,
        }
        for k, t in [(0, ""), (1, ""), (2, "yes"), (3, "yes"), (0, "yes")]
    ]
    context, level = cf.observed(records, [np.arange(4), np.array([4])])
    np.testing.assert_array_equal(context[:, 5], [0, 0, 0, 1, 0])
    np.testing.assert_allclose(context[:, 6], [0, 1, 1, 2 / 3, 0])
    np.testing.assert_allclose(level[:, 1:], 0, atol=1e-12)
