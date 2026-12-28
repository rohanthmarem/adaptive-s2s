from copy import deepcopy

import numpy as np
import pytest
import torch

from adaptive_s2s import prominence
from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
from scripts import v6_prominence_cache as cache


def test_overlap_uses_fractional_ticks_and_keeps_uncovered_words():
    times = [(0, 0.02), (0.035, 0.095), (0.16, 0.22), (0.24, 0.3)]
    values = np.array([[2.0], [6.0], [8.0]], dtype=np.float32)
    z, c = prominence.reduce_intervals(times, values, 0.08)
    np.testing.assert_allclose(z[:, 0], [2.0, 3.0, 8.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(c, [1, 1, 1, 0], atol=1e-6)
    z, c = prominence.reduce_intervals([(0.19, 0.29)], values, 0.08)
    np.testing.assert_allclose(z, [[8.0]])
    np.testing.assert_allclose(c, [0.5])
    z, c = prominence.reduce_intervals(times, values[:0], 0.08)
    assert not z.any() and not c.any()


def test_clock_does_not_include_length_of_the_spelling_or_next_word():
    a = [(0.015, 0.05), (0.06, 0.08), (0.15, 0.25)]
    x = np.arange(12 * 42, dtype=np.float32).reshape(12, 42) / 120
    dt, signals = prominence.measure_words(a, x)
    assert dt.shape == (3, 4)
    assert signals.shape == (3, 42 * 5)
    np.testing.assert_allclose(dt[:, 0], [0.035, 0.02, 0.10], rtol=1e-6)
    np.testing.assert_allclose(dt[:, 1], [0.015, 0.01, 0.07], atol=1e-6)
    np.testing.assert_allclose(dt[:, 2], [1, 1, 0.9], atol=1e-6)
    np.testing.assert_allclose(dt[:, 3], [1, 1, 0], atol=1e-6)
    short, head = prominence.measure_words(a[:2], x)
    np.testing.assert_allclose(short, dt[:2])
    np.testing.assert_allclose(head, signals[:2])
    np.testing.assert_allclose(signals[:2, 0], [0.4, 0.35 * 3], atol=1e-6)
    np.testing.assert_allclose(signals[0, 84:126], x[2])
    np.testing.assert_allclose(signals[0, 126:168], x[0])


@pytest.mark.parametrize("a,b", [(0, 0), (-1, 1), (0, np.nan), (0.3, 0.2)])
def test_invalid_timestamps(a, b):
    with pytest.raises(ValueError):
        prominence.measure_words([(a, b)], np.zeros((4, 42), np.float32))


@pytest.mark.parametrize(
    "frames", [np.ones((8, 43)), np.ones((7, 42)), np.full((12, 42), np.inf), np.zeros((0, 42))]
)
def test_invalid_frames(frames):
    with pytest.raises(ValueError):
        prominence.measure_words([(0, 0.08)], frames)


def toy():
    torch.manual_seed(71)
    torch.set_num_threads(1)
    return StreamingAffect(EncoderConfig(width=32, heads=2, layers=3, dropout=0)).eval()


def test_taps_are_causal_and_do_not_leave_hooks():
    model = toy()
    frames = torch.randn(2, 40, 42)
    with torch.inference_mode():
        h = prominence.capture_layers(model, frames, [1, 2, 3])
        p = prominence.capture_layers(model, frames[:, :12], [1, 2, 3])
        torch.testing.assert_close(p, h[:, :3], atol=3e-6, rtol=2e-5)
        assert all(not layer._forward_hooks for layer in model.layers)
        torch.testing.assert_close(h[:, :, 2], model.encode(frames)[0], atol=3e-6, rtol=3e-5)
        assert h.shape == (2, 10, 3, 32)
        for t in ([3, 2], [0], [2, 2], [1, 4], []):
            with pytest.raises(ValueError):
                prominence.capture_layers(model, frames, t)
        with pytest.raises(ValueError):
            prominence.capture_layers(model, frames[:, :-1], [1, 2])
        assert all(not layer._forward_hooks for layer in model.layers)


def test_exact_two_tick_shift_and_no_padding_from_next_turn():
    x = np.arange(6 * 3 * 4, dtype=np.float32).reshape(6, 3, 4)
    times = [(i * 0.08, (i + 1) * 0.08) for i in range(6)]
    y = prominence.pool_layers(times, x)
    assert y.shape == (6, 2, 3, 4)
    np.testing.assert_allclose(y[:, 0], x, atol=1e-5)
    np.testing.assert_allclose(y[:-2, 1], x[2:], atol=1e-5)
    assert not y[-2:, 1].any()


def test_batching_rejoins_in_original_order_without_tails():
    model = toy()
    frames = np.random.default_rng(0).normal(size=(76, 42)).astype(np.float32)
    lengths = np.array([20, 8, 48])
    spans = [[(0, 0.08)], [(0, 0.1), (0.1, 0.16)], [(0, 0.1), (0.12, 0.37)]]
    a = cache.encode(model, [1, 2, 3], frames, lengths, spans, 3)
    b = cache.encode(model, [1, 2, 3], frames, lengths, spans, 1)
    assert a.shape == (5, 2, 3, 32)
    np.testing.assert_allclose(a, b, rtol=3e-5, atol=6e-6)
    assert not a[1:3, 1].any()
    with pytest.raises(ValueError):
        cache.encode(model, [1, 2, 3], frames[:-1], lengths, spans, 3)


def test_capture_is_independent_of_labels_and_spellings():
    table = {
        "z": {"words": [("longer", 0.01, 0.03), ("ends", 0.04, 0.16)], "target": [1, 0]},
        "a": {"words": [("x", 0, 0.08)]},
    }
    spans = cache.timings(["z", "a"], table)
    other = deepcopy(table)
    other["z"]["target"] = [0, 1]
    other["z"]["words"][0] = ("x", 0.01, 0.03)
    assert spans == cache.timings(["z", "a"], other) == [[(0.01, 0.03), (0.04, 0.16)], [(0, 0.08)]]
    assert cache.baseline(np.ones((12, 42), np.float32), np.array([8, 4]), spans)[
        "clock"
    ].shape == (3, 4)
