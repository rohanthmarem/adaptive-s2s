import numpy as np
import pytest

from scripts import v6_recent_bench as bench
from scripts import v6_zed as zed


def test_an_unavailable_choice_must_never_be_counted_as_correct_in_the_full_task():
    ref = [zed.reference(0.16, "happy", 0.08, 0.16)]
    p = [np.array([[0.9, 0.01, 0.06, 0.02, 0.01], [0.05, 0.08, 0.15, 0.01, 0.71]])]
    closed = bench.restrict(p)
    np.testing.assert_allclose(closed[0][1], p[0][1, :4] / 0.29)
    assert bench.open_error(ref, p)["mean"] == pytest.approx(0.5)
    assert bench.open_error(ref, closed)["mean"] == 0
    assert bench.open_error(ref, p)["outside"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    "bad",
    [
        np.array([[0, 0, 0, 0, 1]]),
        np.ones((2, 5)),
        np.full((5, 4), np.nan),
        np.array([[-1.0, 0.5, 0.5, 1.0]]),
    ],
)
def test_restricted_diagnostic_refuses_invalid_inputs(bad):
    with pytest.raises(ValueError):
        bench.restrict([bad])


def test_rounding_is_scored_in_seconds_even_on_a_partial_last_tick():
    ref = [zed.reference(0.19, "happy", 0.08, 0.16)]
    p = [np.eye(4)[[0, 2]]]
    assert bench.open_error(ref, p)["mean"] == pytest.approx(0.03 / 0.19)
    with pytest.raises(ValueError):
        bench.open_error(ref, [p[0][:1]])
