import numpy as np
import pytest
from scipy.special import softmax

from adaptive_s2s import calm_specialist as blend

ACTIVE = [4, 6]
OTHER = [0, 1, 2, 3, 5, 7]


def scores():
    rng = np.random.default_rng(198)
    return tuple(rng.normal(size=(3, 4, 7, 8)).astype(np.float32) for _ in range(2))


@pytest.mark.parametrize("mode", ["anchor", "family", "balanced", "constant", "reverse"])
def test_only_desired_contrast_changes_with_matched_inputs(mode):
    a, b = scores()
    original = a.copy(), b.copy()
    out = blend.combine(a, b, mode)
    assert out.dtype == np.float32
    assert out.shape == a.shape
    np.testing.assert_array_equal(a, original[0])
    np.testing.assert_array_equal(b, original[1])
    np.testing.assert_array_equal(out[..., OTHER], a[..., OTHER])
    if mode != "family":
        np.testing.assert_array_equal(out[..., 4], a[..., 4])

    def diff(z):
        return z[..., 6] - z[..., 4]

    wanted = {
        "anchor": diff(b),
        "family": diff(b),
        "balanced": (diff(a) + diff(b)) * 0.5,
        "constant": np.zeros_like(diff(b)),
        "reverse": -diff(b),
    }
    np.testing.assert_allclose(diff(out), wanted[mode], atol=4e-7)
    value = b.copy()
    value[..., OTHER] = 1000
    np.testing.assert_array_equal(blend.combine(a, value, mode), out)


def test_family_keeps_probabilities_outside_calm_and_neutral_unchanged():
    a, b = scores()
    result = blend.combine(a, b, "family")
    np.testing.assert_allclose(
        softmax(a, -1)[..., OTHER], softmax(result, -1)[..., OTHER], atol=2e-7
    )
    np.testing.assert_allclose(
        softmax(result[..., ACTIVE], -1), softmax(b[..., ACTIVE], -1), atol=2e-7
    )


def test_rows_do_not_depend_on_other_turns_or_calibration_offsets():
    a, b = scores()
    joined = blend.combine(a, b)
    for j in range(7):
        np.testing.assert_array_equal(joined[:, :, j], blend.combine(a[:, :, j], b[:, :, j]))
    np.testing.assert_allclose(blend.combine(a, b + 5.0), joined, atol=8e-7)
    np.testing.assert_allclose(blend.combine(a, a), a, atol=4e-7)


@pytest.mark.parametrize("mode", ["anchor", "family", "balanced", "constant", "reverse"])
def test_distant_logits_are_finite_and_no_corpus_mask_is_assumed(mode):
    a, b = scores()
    a[..., 6] = -10000
    b[..., 4] = -10000
    assert np.isfinite(blend.combine(a, b, mode)).all()


def test_invalid_distribution_or_shape_rejected():
    a, b = scores()
    for value in (b[0], b[:-1], b[..., :-1], b.astype(np.int32), b.astype(float), b * np.nan):
        with pytest.raises(ValueError):
            blend.combine(a, value)
        with pytest.raises(ValueError):
            blend.combine(value, b)
    with pytest.raises(ValueError):
        blend.combine(a, b, "tuned")
    for value in (np.empty((0, 8), np.float32), b[..., :-1], np.array(0)):
        with pytest.raises(ValueError):
            blend.combine(value, value)
