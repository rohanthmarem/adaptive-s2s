from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def include_scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


def test_word_slices_weight_overlapping_audio_and_keep_uncovered_words_empty():
    from v6_focus_features import overlaps

    times = [(0, 2), (2, 7), (7, 13), (13, 15)]
    weights = overlaps(times, 3, 4)
    np.testing.assert_allclose(weights, [[1, 0, 0], [.4, .6, 0], [0, .2, .8], [0, 0, 0]])
    assert overlaps([], 6, 1).shape == (0, 6)
    with pytest.raises(ValueError):
        overlaps([(4, 2)], 8, 4)


def test_word_measures_are_level_relative_and_robust_to_short_input():
    from adaptive_s2s.word_focus import measurements, overlaps, relative

    voice = np.array([[1., 3.], [2., 5.], [1., 3.], [0., 3.]], dtype=np.float32)
    weights = overlaps([[0, 2], [2, 4]], 4, 1)
    features = measurements(weights, voice)
    np.testing.assert_allclose(features[:, :2], [[1.5, 4.], [.5, 3.]])
    np.testing.assert_allclose(relative(voice), relative(voice + 10), atol=1e-5)
    assert np.isfinite(measurements(weights[:1], voice)).all()
    assert measurements(weights[:0], voice).shape == (0, features.shape[1])


def test_token_pooling_never_invents_an_event_during_burn_in():
    from v6_focus_features import token_features, overlaps

    weights = overlaps([[0, 8], [8, 15]], 4, 4)
    ids = np.array([[5, 1, 2, -1], [2, 1, 3, -1], [9, 2, 4, 28], [9, 2, 4, 0]])
    values = token_features(weights, ids)
    assert values.shape == (2, 1024)
    assert not values[0, 768:].any()
    assert values[1, 768] == pytest.approx(3 / 7)
    assert values[0, 5] == .5
    assert values[1, 9] == 1.
    with pytest.raises(ValueError):
        token_features(weights, ids + 256)


def test_alignment_features_use_shape_and_timing_only():
    from v6_focus_features import clocks

    times = [(2, 8), (10, 18)]
    a = clocks(["you", "left"], times)
    b = clocks(["the", "news"], times)
    np.testing.assert_array_equal(a["shape"], b["shape"])
    np.testing.assert_array_equal(a["duration"], b["duration"])
    assert np.isfinite(clocks(["ok"], [(1, 3)])["duration"]).all()


def test_transfer_skips_unrequested_backbones():
    from v6_focus_features import describe

    x = np.ones((4, 2), dtype=np.float32)
    tokens = ["one", "two"]
    times = [(0, 4), (4, 8)]
    frames = np.repeat(x, 4, axis=0)
    codes = np.zeros((4, 4), dtype=np.int16)
    full = describe(tokens, times, frames, x, x, x, codes)
    slim = describe(tokens, times, frames, x, None, x, codes)
    assert full.keys() - slim.keys() == {"frozen_v6"}
    for key in slim:
        np.testing.assert_array_equal(full[key], slim[key])
