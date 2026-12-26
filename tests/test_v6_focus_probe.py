from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def include_scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


def test_ties_and_swaps_have_the_same_weight_with_no_credit_on_missing_asr():
    from v6_focus_probe import judge, grade

    x = np.array([.9, .2, .35, np.nan])
    y = np.array([.2, .9, .34, .13])
    margins = np.full(len(y), .2)
    truth = np.array([1, -1, 0, 1])
    a, b = judge(x, y, margins), judge(y, x, margins)
    np.testing.assert_array_equal(a, [1, -1, 0, 2])
    assert grade(a, b, truth) == grade(b, a, -truth)
    result = grade(a, b, truth)
    assert result["covered"] == 3
    assert result["balanced"] == pytest.approx(5 / 6)
    assert result["ties"] == 1 and result["decisive"] == 3
    assert grade(np.zeros(4), np.zeros(4), truth)["balanced"] == .5


def test_tie_threshold_cannot_depend_on_test_actors_or_test_scripts():
    from v6_focus_probe import candidates, threshold

    train = [("s1", "take", "c1", 1, .85), ("s1", "take", "c2", 0, .05),
             ("s1", "take", "c3", 0, .15), ("s1", "back", "c3", 1, .9),
             ("s2", "take", "c4", 1, .12)]
    deltas, labels = candidates(train, {"s1"})
    np.testing.assert_allclose(np.sort(abs(deltas)), [.1, .7, .8])
    assert (labels == 0).sum() == 1
    assert .1 <= threshold(deltas, labels) < .7
    with pytest.raises(ValueError):
        threshold(deltas, labels * 0)


def test_features_are_fit_on_disjoint_actors_only_and_do_not_use_test_statistics():
    from v6_focus_probe import fit

    rng = np.random.default_rng(13)
    x = rng.standard_normal((90, 4))
    y = (x[:, 0] > .2).astype(int)
    train = np.arange(60)
    before = fit(x, y, train)
    altered = x.copy()
    altered[60:] *= 1e6
    y[60:] = -1
    after = fit(altered, y, train)
    np.testing.assert_allclose(before(x), after(x))
    with pytest.raises(ValueError):
        fit(x, y, np.arange(90))


def test_repeated_target_is_pooled_only_over_its_mentions():
    from v6_focus_probe import mentions

    result = mentions(["ok", "now", "ok"], np.array([.2, .9, .7]))
    assert result == {"ok": .7, "now": .9}
    assert mentions([], []) == {}
