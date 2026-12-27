import numpy as np
import pytest

from adaptive_s2s.speaker_history import SpeakerHistory, profile


def fixture(conditional):
    return profile(np.eye(8) * 2, np.ones(8), conditional=conditional, pseudocount=1)


def test_predicted_profile_is_shrunk_and_offset_invariant():
    expected = fixture(True)
    np.testing.assert_allclose(expected, np.eye(8) - 0.125)
    np.testing.assert_allclose(fixture(False), np.zeros((8, 8)), atol=1e-14)
    x = np.eye(8) * 2 + np.arange(8)[:, None]
    np.testing.assert_allclose(profile(x, np.ones(8), conditional=True, pseudocount=1), expected)
    np.testing.assert_allclose(
        profile(x[:1], [1], conditional=True, pseudocount=1)[3], x[0] - x[0].mean()
    )


def test_endpoint_is_scored_before_update_and_oldest_is_forgotten():
    history = SpeakerHistory(fixture(False), strength=1, smoothing=4, limit=2, clip=2.0)
    one = np.eye(8)[0]
    original = one.copy()
    np.testing.assert_array_equal(history.step(one), one)
    one[:] = 3
    second = np.eye(8)[1]
    np.testing.assert_allclose(history.step(second), second - (original - 0.125) / 5)
    np.testing.assert_allclose(history.step(second), second - (original + second - 0.25) / 6)
    np.testing.assert_allclose(history.step(second), second - 2 * (second - 0.125) / 6)
    history.reset()
    np.testing.assert_array_equal(history.step(second), second)


def test_clipped_history_cannot_amplify_a_high_confidence_outlier():
    history = SpeakerHistory(fixture(False), strength=2, smoothing=4, limit=8, clip=2)
    x = np.array([800, -800] + [0] * 6, dtype=float)
    history.step(x)
    out = history.step(np.zeros(8))
    np.testing.assert_allclose(out, [-0.8, 0.8] + [0] * 6)


def test_bad_samples_leave_state_untouched():
    history = SpeakerHistory(fixture(True), strength=0.5)
    for x in (np.zeros(7), np.full(8, np.nan), np.full(8, np.inf), np.eye(8)):
        with pytest.raises(ValueError):
            history.step(x)
    np.testing.assert_array_equal(history.step(np.ones(8)), np.ones(8))


@pytest.mark.parametrize(
    "kw",
    [
        {"strength": -1},
        {"strength": np.nan},
        {"limit": 0},
        {"clip": 0},
        {"smoothing": float("inf")},
        {"smoothing": 0},
    ],
)
def test_invalid_memory_parameters(kw):
    with pytest.raises(ValueError):
        SpeakerHistory(fixture(False), **({"strength": 1} | kw))


def test_invalid_centers_are_rejected():
    for x in [np.eye(7), np.ones(8), np.full((8, 8), np.inf)]:
        with pytest.raises(ValueError):
            SpeakerHistory(x, strength=0.1)
    for mass in [[], [1], [-1] * 8, [0] * 8, [1, 2, 3, 4, 5, 6, 7, np.nan]]:
        with pytest.raises(ValueError):
            profile(np.eye(8), mass, conditional=True)
