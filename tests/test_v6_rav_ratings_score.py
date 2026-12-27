import numpy as np
import pytest

from scripts import v6_rav_ratings_score as score


def test_agreement_uses_all_votes_but_ce_conditions_on_named_categories():
    ratings = [[0, 0, 1, None], [2] * 4, [None] * 4]
    target = score.Votes(ratings)
    y = np.array([1, 2, 0])
    p = np.array([[0.5, 0.25, 0.25] + [0] * 5, [0.1, 0.1, 0.8] + [0] * 5, [0.125] * 8])
    values = score.components(np.log(np.maximum(p, 1e-12)), target, y)
    assert values["ce"][:2] == pytest.approx(
        [(2 * np.log(2) + np.log(4)) / 3, -np.log(0.8)]
    )
    assert np.isnan(values["ce"][2])
    assert values["raw"] == pytest.approx([0.5, 1.0, 0.0])
    assert np.isnan(values["majority"][[0, 2]]).all()
    assert values["expected_brier"][0] == pytest.approx(
        (
            2 * np.square(p[0] - np.eye(8)[0]).sum()
            + np.square(p[0] - np.eye(8)[1]).sum()
        )
        / 3
    )
    assert values["majority"][1] == 1
    assert values["brier"][0] < values["expected_brier"][0]


def test_exact_sign_and_cluster_ratios_weight_original_eligible_clips():
    delta = np.array([1, 1, 0.5, 0.5, 0.5, 0.5, np.nan])
    group = np.array([0, 0, 1, 2, 3, 4, 4])
    result = score.paired(delta, group, draws=1000)
    assert result["mean"] == pytest.approx(4 / 6)
    assert result["p"] == pytest.approx(2 / 32)
    assert result["sign_patterns"] == 32
    assert result["positive"] == 5
    assert result["n"] == 6
    assert result["ci95"][0] == pytest.approx(0.5)
    assert score.paired(delta * 0, group, draws=10)["p"] == 1
    assert score.paired(delta, group, draws=1000) == result


def test_control_uses_training_inputs_with_no_test_judgments():
    y = np.arange(8)
    train = np.eye(8)[::-1].copy()
    controls = score.baselines(y, y, train)
    assert controls["train_prior"][0] == pytest.approx(np.ones(8) / 8)
    assert np.array_equal(controls["train_confusion_given_intended_oracle"], train)
    assert np.diag(controls["intended_smoothing_oracle"]) == pytest.approx(
        np.full(8, 0.93)
    )


def test_neutral_and_calm_only_merge_in_separate_actor_metric():
    y = np.array([4, 6, 7])
    target = score.Votes([[6], [4], [4]])
    values = score.components(np.eye(8)[[6, 4, 4]], target, y)
    assert np.array_equal(values["actor"], [0, 0, 0])
    assert np.array_equal(values["actor_relaxed"], [1, 1, 0])
    assert np.array_equal(values["majority"], [1, 1, 1])
