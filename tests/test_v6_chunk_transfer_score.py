import numpy as np
import pytest

from scripts import v6_chunk_transfer_score as scorer


def good():
    return (
        {arm: {"shared": 0.05, "wins": 3} for arm in scorer.CFG["targets"]},
        {
            arm: {"delta_pp": 2.0, "interval_pp": [0.1, 5.0], "actors_won": 6}
            for arm in scorer.CFG["targets"]
        },
    )


def test_require_both_cohorts_and_all_contrasts():
    a, b = good()
    assert all(scorer.criteria(a, b).values())
    for target in scorer.CFG["targets"]:
        for side, key, value in [
            (0, "shared", 0.0499),
            (0, "wins", 2),
            (1, "delta_pp", 1.99),
            (1, "actors_won", 5),
            (1, "interval_pp", [0, 4]),
        ]:
            arms = good()
            arms[side][target][key] = value
            assert not all(scorer.criteria(*arms).values())
        for side in range(2):
            arms = good()
            del arms[side][target]
            with pytest.raises(ValueError):
                scorer.criteria(*arms)


def test_refuse_unbounded_or_nonfinite_scores():
    for side, k, v in [
        (1, "interval_pp", [3, 4]),
        (1, "interval_pp", [4, 0]),
        (1, "interval_pp", [0, np.nan]),
        (0, "shared", np.nan),
        (0, "wins", 5),
        (1, "actors_won", -1),
    ]:
        arms = good()
        arms[side]["guided_medium232"][k] = v
        with pytest.raises(ValueError):
            scorer.criteria(*arms)


def test_exact_panel_identities_required():
    expected = {"a": {"WA": 0.2}, "b": {"WA": 0.6}}
    scorer.agreement(expected | {"c": {"WA": 0.5}}, expected, ["a", "b"])
    for table in ({"a": expected["a"]}, expected | {"a": {"WA": 0.21}}):
        with pytest.raises(ValueError):
            scorer.agreement(table, expected, ["a", "b"])


def test_leave_one_out_recomputed_per_speaker():
    assert scorer.range_without_one([1.0, 0.0, 0.0, 0.0]) == pytest.approx([0.0, 1 / 3])
    assert scorer.range_without_one([0.0, 0.0, 0.0, 0.0]) == [0.0, 0.0]
    for bad in ([1.0], [np.nan, 0], [1, 2.1], []):
        with pytest.raises(ValueError):
            scorer.range_without_one(bad)
