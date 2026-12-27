import numpy as np
import pytest

from scripts import v6_italian_probe_score as report
from scripts.v6_italian_score import Annotations


def test_bootstrap_recomputes_recall_per_class_in_every_actor_draw():
    labels = np.array([0, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6])
    actors = np.array(["A"] * 8 + ["B"] * 7)
    changes = np.zeros((2, len(labels)))
    changes[0, :2] = 1
    changes[1, 8] = -1
    result = report.recall_change(labels, changes, actors, draws=800)
    assert result["delta"] == pytest.approx(1 / 42)
    assert result["seed_delta"] == pytest.approx([2 / 21, -1 / 21])
    assert result["interval95"] == pytest.approx([-1 / 14, 1 / 14])
    assert result["missing_class_draws"] == 0
    labels[-1] = 3
    result = report.recall_change(labels, changes, actors, draws=800)
    assert 100 < result["missing_class_draws"] < 300
    assert result["interval95"] == pytest.approx([1 / 42, 1 / 14])
    with pytest.raises(ValueError):
        report.recall_change(labels[:-1], changes, actors)
    with pytest.raises(ValueError):
        report.recall_change(np.zeros_like(labels), changes, actors)
    with pytest.raises(ValueError):
        report.recall_change(labels, changes, np.zeros_like(labels))
    with pytest.raises(ValueError):
        report.recall_change(labels, changes, actors, draws=0)


def test_individual_seed_metrics_are_averaged_not_the_logits():
    y = np.tile(np.arange(7), 3)
    agreed = np.eye(7)[y]
    disputed = np.roll(agreed, 1, axis=1)
    votes = agreed.copy()
    votes[7:14] = 0.4 * agreed[7:14] + 0.6 * disputed[7:14]
    ann = Annotations(y, votes, np.array(list("abc") * 7), np.repeat("test", len(y)))
    report_card, per_clip = report.summarize(ann, [agreed * 100, disputed])
    assert report_card["mean"]["uar_expressed"] == 0.5
    assert report_card["sd"]["accuracy_expressed"] == pytest.approx(0.5**0.5)
    assert report_card["mean"]["uar_plurality"] == pytest.approx(0.5)
    assert report_card["consensus"]["n"] == 14
    assert report_card["disagreement"]["n"] == 7
    assert per_clip["accuracy_plurality"].shape == (2, 21)
    comparison = report.compare(ann, per_clip, per_clip)
    for row in comparison.values():
        assert row["interval95"] == [0.0, 0.0] and row["delta"] == 0.0
    with pytest.raises(ValueError):
        report.summarize(ann, [disputed])
    with pytest.raises(ValueError):
        report.summarize(ann, [agreed, agreed[:-1]])


def test_primary_comparison_and_seeds_are_prespecified():
    trials = report.contrasts()
    assert len(set(trials)) == len(trials)
    assert trials[0] == ("wide.distribution", "continued.distribution")
    for baseline in ("guided_medium232_29", "v5", "causal42", "rms_duration"):
        assert ("wide.distribution", baseline + ".distribution") in trials
    assert ("wide.distribution", "wide.plurality") in trials
    assert ("continued.distribution", "continued.expressed") in trials
