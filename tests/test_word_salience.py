import numpy as np
import pytest

from adaptive_s2s import word_salience as focus


def example():
    np_rng = np.random.default_rng(898)
    counts = np.array([4, 5, 4, 6, 7])
    x = np_rng.standard_normal((counts.sum(), 13))
    y = np.zeros(len(x), dtype=int)
    y[[1, 3, 7, 16, 21]] = 1
    return x, counts, y


def test_relative_features_never_cross_utterance_boundaries():
    x, n, _ = example()
    values = focus.relatives(x, n)
    assert values.shape == (len(x), 2 * x.shape[1])
    np.testing.assert_allclose(values[:, :13], x)
    expected = x[:4] - x[:4].mean(0)
    np.testing.assert_allclose(values[:4, 13:], expected)
    x[4:] += 100
    np.testing.assert_array_equal(values[:4], focus.relatives(x, n)[:4])


def test_balanced_prediction_matches_weighted_augmented_least_squares():
    x, n, y = example()
    held = x[-7:]
    group = n[:-1]
    target = y[:-7]
    src = focus.relatives(x[:-7], group)
    d = src.shape[1]
    mu = src.mean(0)
    sd = src.std(0).clip(1e-5)
    view = np.clip((src - mu) / sd, -5, 5)
    design = np.column_stack([view, np.ones(len(src))])
    w = np.sqrt(len(target) / (2 * np.bincount(target)[target]))
    block = np.c_[np.sqrt(d * 0.15) * np.eye(d), np.zeros(d)]
    coefs = np.linalg.lstsq(
        np.vstack([w[:, None] * design, block]), np.r_[w * target, np.zeros(d)], rcond=None
    )[0]
    ref = np.clip((focus.relatives(held, n[-1:]) - mu) / sd, -5, 5) @ coefs[:-1] + coefs[-1]
    trained = focus.fit(x[:-7], group, target)
    actual = trained.raw(held, n[-1:])
    np.testing.assert_allclose(actual, ref, atol=1e-10)
    np.testing.assert_allclose(trained(held, n[-1:]), ref - ref.mean(), atol=1e-10)


def test_all_constant_gives_no_emphasis_and_no_word_position_leak():
    x, n, y = example()
    x.fill(0)
    model = focus.fit(x, n, y)
    np.testing.assert_allclose(model.raw(x, n), 0.5, atol=1e-12)
    np.testing.assert_allclose(model(x, n), 0.0, atol=1e-15)


@pytest.mark.parametrize(
    "bad", [np.array([0, 26]), np.array([5, 1]), np.array([26.0]), np.array([[-1, 27]])]
)
def test_invalid_offsets_are_rejected(bad):
    x, _, y = example()
    with pytest.raises(ValueError):
        focus.relatives(x, bad)
    with pytest.raises(ValueError):
        focus.fit(x, bad, y)


def test_invalid_training_inputs_are_rejected():
    x, n, y = example()
    for target in (np.zeros_like(y), y * 0.5, y[:-1], y[None]):
        with pytest.raises(ValueError):
            focus.fit(x, n, target)
    model = focus.fit(x, n, y)
    with pytest.raises(ValueError):
        model(x[:, :3], n)
    x[0, 0] = np.inf
    with pytest.raises(ValueError):
        focus.fit(x, n, y)
    with pytest.raises(ValueError):
        model(x, n)


def test_calibration_uses_only_single_requested_word_and_locks_ties():
    x = np.array([-0.3, 0.5, 0.5, 0.1, 0.1, 0.1, 0.2, 0.7, -0.8])
    n = np.array([2, 3, 2, 2])
    y = np.array([0, 1, 1, 0, 0, 0, 0, 1, 1])
    a = focus.calibration(x, n, y)
    grid = np.arange(401) / 20
    losses = (np.logaddexp(0.0, -0.8 * grid) + np.logaddexp(0.0, -0.4 * grid + np.log(2))) / 2
    assert a.temperature == grid[losses.argmin()]
    assert a.count == 2
    assert a.nll == pytest.approx(losses.min())
    assert a.top == 1.0
    assert a.gap == pytest.approx(0.6)
    assert 0 <= a.ece < 0.001
    assert focus.calibration(x * 0, n, y).temperature == 0.0
    assert focus.calibration(-x, n, y).temperature == 0.0
    with pytest.raises(ValueError):
        focus.calibration(x, n, np.zeros_like(y))


def test_independent_utterances_and_output_clipping():
    x, n, y = example()
    h = focus.fit(x, n, y)
    expected = h(x, n)
    assert np.max(abs(expected)) > 0.0
    chunks = np.split(x, np.cumsum(n)[:-1])
    for a, piece in zip(np.split(expected, np.cumsum(n)[:-1]), chunks, strict=True):
        assert abs(np.mean(a)) < 1e-10
        np.testing.assert_allclose(a, h(piece, np.array([len(piece)])), atol=1e-10)
    np.testing.assert_allclose(h.cues(x, n, 20.0), (expected * 20.0).clip(-6, 6), atol=1e-10)
    for bad in (-1.0, 21.0, np.nan):
        with pytest.raises(ValueError):
            h.cues(x, n, bad)
