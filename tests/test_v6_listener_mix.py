from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts import v6_listener_mix_schedule as mix

CONFIG = json.loads(Path("experiments/encoder_v6/listener_mix_plan.json").read_bytes())["schedule"]


def inventories():
    return np.repeat(np.array([0, 6, 7, 8, 9, 10]), [2530, 4904, 4312, 928, 6996, 6675])


def test_no_resampling_old_or_new_outside_the_planned_budget():
    source = inventories()
    table = mix.schedule(CONFIG, source, 32677)
    assert table.draws.shape == (9, 10144)
    assert len({mix.pin(row) for row in table.draws}) == 9
    for row in table.draws:
        assert len(set(row)) == len(row)
        codes = source[row]
        assert set(codes) == {6, 7, 8, 9, 10}
        assert (codes <= 8).sum() == 6086
        assert (codes == 9).sum() == (codes == 10).sum() == 2029
        mass = np.bincount(codes, weights=table.weight[row] / len(row))
        np.testing.assert_allclose(mass[6:], 0.2, atol=2e-7)
    assert not table.weight[source == 0].any()
    for code in range(6, 11):
        assert (
            np.unique(table.draws[source[table.draws] == code]).size >= 0.8 * (source == code).sum()
        )
    assert np.array_equal(table.draws, mix.schedule(CONFIG, source, 32677).draws)
    assert not np.array_equal(table.draws, mix.schedule(CONFIG, source, 51701).draws)


def test_largest_remainder_ties_prefer_lower_code_not_order():
    assert mix.allocation({8: 3, 6: 3, 7: 3}, 5) == {6: 2, 7: 2, 8: 1}
    assert mix.allocation({6: 10, 7: 7, 8: 3}, 14) == {6: 7, 7: 5, 8: 2}
    assert mix.allocation({8: 10, 6: 3, 7: 2}, 15) == {8: 10, 6: 3, 7: 2}


@pytest.mark.parametrize(
    "counts,n",
    [
        ({6: 18, 7: 0, 8: 9}, 6),
        ({6: 10, 7: 1, 8: 1}, 1),
        ({6: 3, 7: 2, 8: 4}, 10),
        ({}, 2),
        ({6: 1, 7: 1, 8: 11}, 1.5),
        ({6: 1, 7: 1, 8: -1}, 3),
        ({6: 4, 8: 9, 7: True}, 7),
    ],
)
def test_reject_unrepresentable_epoch(counts, n):
    with pytest.raises(ValueError):
        mix.allocation(counts, n)


@pytest.mark.parametrize("bad", [11, -1, 5, 1, 2])
def test_no_extra_or_unknown_train_sources(bad):
    values = inventories()
    values[3214] = bad
    with pytest.raises(ValueError):
        mix.schedule(CONFIG, values, 32677)


def test_guard_split_and_width_independent_schedule():
    source = inventories()
    for changed in (
        source[:, None],
        source.astype(float),
        np.where(source == 8, 6, source),
        np.where(source == 0, 8, source),
        source[:21000],
    ):
        with pytest.raises(ValueError):
            mix.schedule(CONFIG, changed, 32677)
    with pytest.raises(ValueError):
        mix.schedule(CONFIG, source, 13)
    with pytest.raises(ValueError):
        mix.schedule(CONFIG | {"epoch": 10145}, source, 32677)
    with pytest.raises(ValueError):
        mix.schedule(CONFIG | {"maximum_steps": 1907}, source, 32677)
    with pytest.raises(ValueError):
        mix.schedule(CONFIG | {"min_complete_coverage_per_source": 1}, source, 32677)


def blocks():
    return [None] * 5 + [("bn", 1, 2)] * 5 + [("zh", 1, 2)] * 3 + [("bn", 1, 3)] * 2


def test_relabel_is_a_single_cycle_within_each_source_voice_and_sentence():
    groups = blocks()
    donor = mix.rotation(groups, CONFIG, 32677)
    ix = np.arange(len(groups))
    np.testing.assert_array_equal(donor[:5], ix[:5])
    assert np.all(donor[5:] != ix[5:])
    for start, size in [(5, 5), (10, 3), (13, 2)]:
        cursor = start
        visited = set()
        for _ in range(size):
            visited.add(cursor)
            cursor = donor[cursor]
        assert visited == set(range(start, start + size)) and cursor == start
    np.testing.assert_array_equal(donor, mix.rotation(groups, CONFIG, 32677))
    assert not np.array_equal(donor, mix.rotation(groups, CONFIG, 51701))


@pytest.mark.parametrize(
    "bad",
    [
        [0, 1, 2, 3, 4, 6, 5, 8, 9, 7, 11, 12, 10, 14, 13],
        [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 5, 14, 13],
        [0, 1, 2, 3, 4, 6, 7, 8, 9, 9, 11, 12, 10, 14, 13],
        [0, 1, 2, 3, 4, 6, 7, 8, 9, 5, 11, 12, 10, 14, 15],
        [0, 1, 2, 3, 4, 6, 7, 8, 9, 5, 11, 12, 10, 14, -1],
        [1, 0, 2, 3, 4, 6, 7, 8, 9, 5, 11, 12, 10, 14, 13],
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14],
    ],
)
def test_prevent_rotation_leakage_and_incomplete_cycles(bad):
    with pytest.raises(ValueError):
        mix.check_cycles(blocks(), np.array(bad))


def test_reject_singletons_and_index_type_confusion():
    with pytest.raises(ValueError):
        mix.rotation(blocks()[:-1], CONFIG, 32677)
    for index in (np.arange(15, dtype=float), np.arange(15)[:, None], np.arange(14)):
        with pytest.raises(ValueError):
            mix.check_cycles(blocks(), index)
