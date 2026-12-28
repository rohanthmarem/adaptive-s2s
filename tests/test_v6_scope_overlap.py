import pytest

from scripts import v6_scope_overlap as audit


def sample():
    coverage = {
        "main": 3,
        "repeat": 2,
        "transfer": 2,
        "main_repeat": 1,
        "main_transfer": 0,
        "repeat_transfer": 0,
        "total_distinct": 6,
    }
    parts = {"main": [1, 2, 3], "repeat": [2, 4], "transfer": [5, 6]}
    rows = {
        name: [(i + 10, i + 20, i + 30, ("premise", i)) for i in ids] for name, ids in parts.items()
    }
    return rows, coverage


def test_account_for_all_released_recordings():
    rows, coverage = sample()
    assert audit.inventory(rows, coverage) == [(1, 0)]
    with pytest.raises(ValueError):
        audit.inventory(rows, coverage | {"total_distinct": 7})
    with pytest.raises(ValueError):
        audit.inventory(rows, coverage | {"main_repeat": 0})


@pytest.mark.parametrize("part,pos", [("main", 2), ("transfer", 0), ("repeat", 1)])
def test_unexpected_reuse_rejected(part, pos):
    rows, coverage = sample()
    rows[part][pos] = rows["main"][0]
    with pytest.raises(ValueError):
        audit.inventory(rows, coverage)


@pytest.mark.parametrize("field", [0, 1, 2, 3])
def test_claimed_reuse_requires_identical_file_pcm_and_words(field):
    rows, coverage = sample()
    x = list(rows["repeat"][0])
    x[field] = 101
    rows["repeat"][0] = tuple(x)
    with pytest.raises(ValueError):
        audit.inventory(rows, coverage)
