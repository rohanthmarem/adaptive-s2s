import numpy as np
import pytest

from scripts import v6_surrey as data
from scripts import v6_surrey_score as score


def example():
    rows = data.expected()
    labels = [r.label for r in rows]
    y = np.array(labels)
    probs = 0.93 * np.eye(7)[y] + 0.01
    return rows, y, np.stack([probs] * 3)


def test_crossed_pair_metrics_require_both_directions():
    rows, _, p = example()
    out = score.pair_stats(rows, p)
    assert out["pairs"] == 252 and out["trials"] == 756
    assert out["both"] == 1 and out["assignment"] == 1
    assert out["null_both"] == pytest.approx(1 / 42)
    assert out["wrong_way"] == 0
    for group in data.blocks(rows):
        p[:, group[[0, 1]]] = p[:, group[[1, 0]]]
    other = score.pair_stats(rows, p)
    assert other["both"] == pytest.approx(10 / 21)
    assert other["wrong_way"] == pytest.approx(1 / 21)
    assert other["assignment"] == pytest.approx(20 / 21)
    assert other["ties"] == 0


def test_one_preferred_class_cannot_win_on_identical_deliveries():
    rows, _, p = example()
    p[:] = p[0, 0]
    out = score.pair_stats(rows, p)
    assert out["both"] == out["null_both"] == 0
    assert out["assignment"] == 0.5 and out["ties"] == 1


def test_exposure_counts_all_held_examples_but_primary_uses_only_84():
    for mode, count in [("speaker", 84), ("clip", 84), ("unseen", 0), ("matched", 84)]:
        details = score.exposure(data.expected(), mode)
        assert len(details) == 3
        for d in details:
            assert d["actor_seen"] == (480 if mode == "clip" else 0)
            assert d["shared_script_seen"] == count


def test_trial_level_first_then_equal_weight_repeats():
    rows, y, p = example()
    base = score.measure(rows, p)
    assert base["all"]["n"] == 480
    assert base["shared"]["n"] == 84
    assert base["other"]["n"] == 384
    assert base["reprises"]["n"] == 12
    assert all(v["WA"] == 1 for v in base["actors"].values())
    p[0] = np.roll(p[0], 1, axis=1)
    assert score.measure(rows, p)["all"]["WA"] == pytest.approx(2 / 3)
    assert score.measure(rows, p)["shared"]["UA"] == pytest.approx(2 / 3)
    p[0] = p[1]
    p[1, y == 4] = np.roll(p[1, y == 4], 1, axis=1)
    result = score.measure(rows, p)
    assert result["all"]["WA"] == pytest.approx(1 - 120 / 1440)
    assert result["all"]["UA"] == pytest.approx(1 - 1 / 21)
    assert result["reprises"]["WA"] == pytest.approx(2 / 3)


def test_paired_actor_test_does_not_pseudoreplicate_utterances_or_refits():
    rows, _, p = example()
    wrong = np.roll(p, 1, axis=2)
    diff = score.delta(rows, p, wrong)
    assert [v["shared"] for v in diff["actors"].values()] == [1, 1, 1, 1]
    assert diff["p_shared"] == 0.125
    assert diff["shared"] == diff["all"] == 1
    assert score.delta(rows, p, p)["p_shared"] == 1
    assert score.delta(rows, wrong, p)["shared"] == -1
    p[1:] = wrong[1:]
    assert score.delta(rows, p, wrong)["shared"] == pytest.approx(1 / 3)


def test_one_different_actor_only_changes_their_contribution():
    rows, _, p = example()
    broken = p.copy()
    broken[:, :120] = np.roll(p[:, :120], 1, axis=2)
    result = score.delta(rows, p, broken)
    assert result["p_shared"] == 1
    assert result["shared"] == pytest.approx(0.25)
    assert result["wins"] == 1 and result["ties"] == 3


def test_input_cannot_change_width_or_distribution():
    rows, _, p = example()
    for changed in (p[:, :-1], p[:1], p + 0.04, p * float("nan"), p[:, :, :-1]):
        with pytest.raises(ValueError):
            score.measure(rows, changed)


def test_all_splits_use_same_actor_opportunities():
    for mode in data.PLAN["protocols"]:
        rows, _, p = example()
        for fold in range(3):
            order = np.concatenate([v[-1] for v in data.cuts(rows, mode, fold)])
            packed = p[fold, order]
            np.testing.assert_array_equal(packed[np.argsort(order)], p[fold])


def test_fully_wrong_confident_zero_probabilities_remain_finite():
    rows, y, p = example()
    q = np.eye(7)[(y + 1) % 7]
    result = score.measure(rows, np.stack([q] * len(p)))
    assert result["all"]["WF1"] == 0
    assert 0 <= result["pairs"]["assignment"] <= 1


def test_equal_predictions_at_different_entropies_do_not_imply_tie():
    rows, _, p = example()
    for group in data.blocks(rows):
        p[:, group[1]] = np.array([0.53, 0.42, 0.01, 0.01, 0.01, 0.01, 0.01])
    out = score.pair_stats(rows, p)
    assert out["both"] < 1 and out["assignment"] == 1
    assert out["wrong_way"] == 0 and out["ties"] == 0
