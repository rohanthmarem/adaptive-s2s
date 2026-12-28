from copy import deepcopy

import numpy as np
import pytest

from scripts import v6_listener_mix_subset as subset


def test_only_complete_new_persian_singletons_are_retained():
    rows = [
        ("albemo", "a", "a1"),
        ("shemo", "b", "b1"),
        ("shemo", "c", "c1"),
        ("shemo", "b", "b2"),
        ("shemo", "z", "z1"),
        ("shemo", "z", "z1"),
    ]
    assert subset.select(rows, {"x"}, 1, 1).tolist() == [True, False, True, False, False, False]
    for excluded in ("a", "b", "c", "z"):
        with pytest.raises(ValueError):
            subset.select(rows, {excluded}, 1, 1)
    with pytest.raises(ValueError):
        subset.select(rows, set(), 1, 2)
    with pytest.raises(ValueError):
        subset.select(rows, set(), 2, 1)
    with pytest.raises(ValueError):
        subset.select(rows + [("shemo", "a", "a2")], set(), 1, 1)
    with pytest.raises(ValueError):
        subset.select(rows + [("other", "x", "x1")], set(), 1, 1)


def test_sequence_select_preserves_original_sample_layout():
    data = {
        "frames": np.arange(28 * 42, dtype=np.float32).reshape(28, 42),
        "ticks": np.array([1, 4, 2]),
    }
    x = subset.select_bank(data, np.array([True, False, True]))
    np.testing.assert_array_equal(x["ticks"], [1, 2])
    np.testing.assert_array_equal(
        x["frames"], np.concatenate([data["frames"][:4], data["frames"][20:]])
    )
    for mask in ([False] * 3, [False], [1, 0, 1], [[True, False, True]]):
        with pytest.raises(ValueError):
            subset.select_bank(data, np.array(mask))


def test_cannot_relabel_refusal_as_success():
    locked = deepcopy(subset.DESIGN)
    subset.protocol(locked)
    for key, new in [
        ("primary_passed", True),
        ("status", "active"),
        ("minimum_shemo", 0),
        ("shemo", "one"),
        ("reopen_primary", True),
    ]:
        with pytest.raises(ValueError):
            subset.protocol(locked | {key: new})
