import pytest

from scripts import v6_listener_mix_overlap as audit


def test_training_overlap_and_held_duplicates_are_distinct_failures():
    rows = [
        ("albemo", "a", "a1"),
        ("shemo", "b", "b1"),
        ("shemo", "b", "b2"),
        ("shemo", "c", "c1"),
        ("shemo", "c", "c1"),
        ("shemo", "d", "d1"),
    ]
    summary = audit.report(rows, {"a", "d"})
    assert summary["albemo"] == {
        "rows": 1,
        "training_matches": 1,
        "within_or_across_held": 0,
        "excluded": 1,
    }
    assert summary["shemo"] == {
        "rows": 5,
        "training_matches": 1,
        "within_or_across_held": 4,
        "excluded": 5,
    }
    assert summary["duplicate_groups"] == 2
    assert summary["identical_float_groups"] == 1
    assert summary["stop"] is True


def test_cross_source_exclusions_remove_every_member():
    summary = audit.report(
        [("albemo", "f", "f1"), ("shemo", "f", "f2"), ("shemo", "g", "g1")], {"f"}
    )
    assert summary["albemo"]["excluded"] == summary["shemo"]["excluded"] == 1
    assert summary["duplicate_groups"] == 1 and summary["identical_float_groups"] == 0
    assert audit.report([("shemo", "a", "a1")], set())["stop"] is False
    with pytest.raises(ValueError):
        audit.report([], set())
