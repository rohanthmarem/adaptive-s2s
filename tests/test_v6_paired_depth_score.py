import numpy as np
import pytest

from scripts import v6_paired_depth_score as study


def panel():
    groups = [("a", "x"), ("a", "x"), ("a", "x"), ("b", "x"), ("a", "y"), ("a", "x"), ("a", "x")]
    who = np.array([g[0] for g in groups])
    votes = np.array([[3, 2, 1], [1, 4, 1], [0, 2, 2], [2, 0, 0], [1, 5, 0], [0, 0, 0], [2, 1, 1]])
    return groups, who, votes


def test_grid_keeps_pluralities_and_excludes_ties_and_other_actors():
    groups, who, votes = panel()
    grid = study.Pairs(groups, who, votes)
    assert [tuple(p) for p in grid.pairs] == [(0, 1), (1, 6)]
    assert np.array_equal(grid.direction(votes.astype(float)), [1.0, 1.0])
    assert np.array_equal(grid.direction(-votes.astype(float)), [0.0, 0.0])
    assert np.array_equal(grid.direction(np.ones_like(votes)), [0.0, 0.0])
    assert grid.direction(votes + 1000).sum() == 2
    with pytest.raises(ValueError):
        grid.direction(votes[:-1])
    who[1] = "b"
    with pytest.raises(ValueError):
        study.Pairs(groups, who, votes)


def test_bootstrap_reuses_draws_for_eligible_actor_subset():
    groups, who, votes = panel()
    grid = study.Pairs(groups, who, votes)
    rep = study.metrics.Resample(who, np.random.default_rng(3), 512)
    sampler = grid.resample(rep)
    delta, draws = sampler.draw(np.array([1.0, 0.0]))
    assert delta == 0.5
    np.testing.assert_array_equal(draws, np.where(rep.draws[:, 0] > 0, 0.5, np.nan))
    assert draws.shape == (512,)
    assert np.any(np.isnan(draws))


def test_pair_direction_improvement_cannot_excuse_a_majority_accuracy_loss():
    threshold = {"delta": -0.02, "ci": [-0.03, -0.01]}

    def effect():
        return {
            k: {
                "listener_ce": threshold,
                "pair_direction": {"delta": 0.015},
                "majority_accuracy": {"delta": 0.003},
            }
            for k in [*study.metrics.DOMAINS, "equal_domain"]
        }

    data = {"-".join(pair): effect() for pair in [study.POLICY["primary"], *study.POLICY["other"]]}
    assert all(study.criteria(data).values())
    primary = data["deep.paired-flat.paired"]
    primary["italian"]["majority_accuracy"]["delta"] = -0.011
    assert not all(study.criteria(data).values())
    primary["italian"]["majority_accuracy"]["delta"] = 0.01
    primary["equal_domain"]["listener_ce"] = {"delta": -0.012, "ci": [-0.03, 0]}
    assert not all(study.criteria(data).values())
