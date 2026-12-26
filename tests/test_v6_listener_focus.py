import numpy as np
import pytest

from adaptive_s2s.word_focus import WordFocus, clocks, measurements, overlaps
from scripts.v6_libri_score import moment, rotate
from scripts.v6_listener_focus import at_coverage, fit, scores, without


def test_projection_excludes_every_word_from_the_reader():
    rng = np.random.default_rng(41)
    x = rng.normal(size=(89, 19))
    y = rng.random(size=len(x))
    head = WordFocus(2, np.zeros(19), 1, 2)
    a, b = moment(x[:25], y[:25]), moment(x[25:], y[25:])
    only = fit(head, a)["listeners"]
    result = fit(head, without(a + b, b))["listeners"]
    np.testing.assert_allclose(result.weights, only.weights)
    assert result.bias == pytest.approx(only.bias)
    with pytest.raises(ValueError):
        without(a, a)
    with pytest.raises(ValueError):
        without(a, b)


def test_unaltered_reference_and_exact_live_byte_parity():
    rng = np.random.default_rng(226)
    head = WordFocus(2, rng.normal(size=19), -.2, 2)
    variants = fit(head, moment(rng.normal(size=(90, 19)), rng.random(90)))
    tokens = ["it's", "the", "new", "one"]
    times = [(0, 4), (4, 8), (8, 13), (50, 56)]
    h = rng.normal(size=(7, 2)).astype(np.float32)
    geometry = overlaps(times, len(h), 4)
    parts = clocks(tokens, times)
    values = np.column_stack((parts["shape"], parts["duration"], measurements(geometry, h)))
    assert variants["expresso"] is head
    np.testing.assert_allclose(variants["blend"].weights, .5 * (variants["listeners"].weights + head.weights))
    for m in variants.values():
        code = scores(m, values, geometry.any(1))
        np.testing.assert_array_equal(m.predict(tokens, times, h), code)
        assert code[-1] == 0
        assert (code[:-1] > 0).all()
    rotated = rotate(code, [2, 2])
    assert rotated.tolist() == [code[1], code[0], code[3], code[2]]


def test_budget_never_peeks_at_votes_and_keeps_one_candidate_per_turn():
    y = np.array([0., 1., 1., 0., .2, .8])
    codes = np.array([100, 72, 0, 255, 43, 15], dtype=np.uint8)
    summary = at_coverage(y, codes, [2, 2, 2], [1, 2])
    assert summary["1"]["no_vote"] == 1
    assert summary["2"]["calls"] == 2
    assert summary["2"]["mean_vote"] == pytest.approx(.1)
    with pytest.raises(ValueError):
        at_coverage(y, codes, [2, 2, 2], [3])
    with pytest.raises(ValueError):
        at_coverage(y, codes, [2, 2], [1])
