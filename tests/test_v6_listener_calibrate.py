import numpy as np
import pytest

from scripts.v6_listener_calibrate import budgets, folds, split_stats, threshold


def test_gap_is_strict_and_ties_never_push_above_the_budget():
    gaps = np.array([2, 8, 24, 24, 25, -1])
    assert threshold(gaps, .4) == 24
    assert threshold(gaps, .5) == 8
    assert threshold(gaps, .01) == 25
    assert threshold(np.zeros(80), .1) == 0
    for invalid in ([256], [-2, 0], [], [np.nan, .4]):
        with pytest.raises(ValueError):
            threshold(np.asarray(invalid), .1)


def test_reader_folds_and_held_out_thresholds_are_independent():
    names = [str(i) for i in range(17)]
    first = folds(names)
    second = folds(names[::-1])
    assert first == second
    assert sorted(map(len, first)) == [3, 3, 3, 4, 4]
    assert set.union(*map(set, first)) == set(names)
    with pytest.raises(ValueError):
        folds(names + ["16"])
    seen = []
    def calibrate(excluded, group):
        assert 2 not in group
        assert 2 in excluded
        assert group[0] in excluded
        seen.append(tuple(excluded))
        return np.array([1, 2, 3] * 20)
    assert budgets(range(5), 2, calibrate) == {"conservative": 3, "expanded": 3}
    assert len(seen) == 4


def test_unmarked_and_single_word_clips_both_count_in_coverage():
    y = np.array([1, 0, .2, 1, 0])
    values = split_stats(y, [2, 2, 1], [60, 5, 40, 35, 245])
    assert [record[0] for record in values] == [55, 5, -1]
    assert [record[1] for record in values] == [True, False, False]
    assert [record[2] for record in values] == [1., .2, 0.]
