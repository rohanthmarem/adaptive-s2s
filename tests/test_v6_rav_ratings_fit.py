import numpy as np
import pytest

from scripts import v6_rav_ratings_fit as fit


def test_listener_replacement_is_id_aligned_and_local():
    votes = np.ones((4, 8)) / 8
    ids = ["r2", "c1", "r1", "c3"]
    names = np.array(["ravdess", "cremad", "ravdess", "cremad"])
    key = {"r1": list(np.eye(8)[1]), "r2": list(np.eye(8)[2])}
    revised = fit.replace(ids, votes, names, key)
    assert np.array_equal(revised[::2], np.eye(8)[[2, 1]])
    assert np.array_equal(revised[1::2], votes[1::2])
    assert np.all(votes == 1 / 8)


@pytest.mark.parametrize(
    "key",
    [{"r1": [0.1] * 8}, {"c1": None, "r1": None}, {}, {"r1": [1.1, -0.1] + [0] * 6}],
)
def test_different_domains_or_vote_counts_fail(key):
    with pytest.raises(ValueError):
        fit.replace(["r1", "c1"], np.eye(8)[:2], np.array(["ravdess", "cremad"]), key)


def test_absent_named_votes_use_frozen_uniform_policy():
    changed = fit.replace(["r1"], np.eye(8)[:1], np.array(["ravdess"]), {"r1": None})
    assert np.array_equal(changed, np.ones((1, 8)) / 8)


def test_fixed_and_search_keep_separate_winners():
    rows = [
        {"reader": "p", "penalty": 9, "loss": 1.4},
        {"reader": "q", "penalty": 1, "loss": 1.2},
        {"reader": "q", "penalty": 9, "loss": 1.2},
    ]
    assert fit.choose(rows, {"reader": "p", "penalty": 9}) == {"fixed": 0, "search": 1}
    with pytest.raises(ValueError):
        fit.choose(rows, {"reader": "p", "penalty": 1})
    with pytest.raises(ValueError):
        fit.choose(rows + [rows[0]], rows[0])
