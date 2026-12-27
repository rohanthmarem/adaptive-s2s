from dataclasses import replace

import numpy as np
import pytest

from scripts.ears_focus_data import Prompt
from scripts.ears_focus_decode import ROLES
from scripts.ears_focus_recount import (
    Location, Observation, abstention, bottleneck, cohort, intervals, location, min_gap, observation, recount,
)
from scripts.ears_focus_recount import __main__ as runner

CI = {"seed": 53, "draws": 321, "percentiles": [2.5, 97.5]}


def event(i, task="emphasis_clip", complete=True, margin=52):
    return Observation(task, 3, i // 2, False,
                       Location("both_exact" if complete else "one_unresolved", complete),
                       margin, margin,
                       {r: (i % 2 == 0 if r == "primary" else i % 3 == 0) for r in ROLES},
                       {r: None if complete and r != "silent" else "seeded" for r in ROLES}, None)


def test_detection_is_separate_from_transfer_and_alignment_failure():
    q = Prompt("compare_delivery", 0, "emphasis_clip", 'Which part stresses "tea"?', ("Neither", "A", "B"))
    exact = {"words": ["bring", "tea", "please"]}
    donor = {"words": ["bring", "foo", "please"]}
    unrelated = {"words": ["last", "year"]}
    assert location(q, (exact, exact)) == Location("both_exact", True)
    assert location(q, (exact, donor)) == Location("transferred", True)
    assert location(q, (donor, exact)) == Location("transferred", True)
    assert location(q, (unrelated, exact)) == Location("one_unresolved", False)
    assert location(q, (unrelated, donor)) == Location("neither", False)
    assert location(q, ()) == Location("missing_pair", False)


def test_one_recognized_option_is_not_full_word_coverage():
    q = Prompt("prosody", 5, "stressed_word", "Which one?", ('"bake"', '"biscuits"'))
    row = [{"words": ["please", "bake"]}]
    decisions = {r: {"index": 0, "fallback": None} for r in ROLES}
    missing = observation(q, 1, 1, decisions, row, [{"gamma": [23, 75]}])
    mapped = observation(q, 2, 0, decisions, row, [{"gamma": [23, 75]}])
    assert missing.match == mapped.match == Location("partial", False, (True, False))
    assert not missing.represented and mapped.represented
    summary = bottleneck([missing, mapped])
    assert summary["correct_option_missing_nonempty_partial"] == 1
    assert summary["errors_correct_option_not_located"] == 1
    collision = replace(q, options=('"two"', '"too"'))
    assert location(collision, [{"words": ["two"]}]).kind == "overlap"


def test_all_conditions_keep_the_same_rows_and_the_imputed_votes():
    rows = [event(0), event(1, complete=False), event(2, complete=False)]
    metrics = cohort(rows, CI)
    assert all(arm["n"] == 3 for arm in metrics["arms"].values())
    assert metrics["arms"]["primary"]["correct"] == 2
    assert metrics["arms"]["primary"]["fallback_correct"] == 1
    assert metrics["arms"]["primary"]["uniform_sensitivity"] == pytest.approx((1 + 2 / 3) / 3)
    assert metrics["paired"]["primary_minus_baseline"]["wins"] == 1
    split = bottleneck(rows)
    assert split["errors_after_complete_location"] + split["errors_on_incomplete_location"] == split["errors"]
    assert split["max_gain_repairing_incomplete_rows_only"] == pytest.approx(1 / 3)


def test_bootstrap_preserves_shared_recording_clusters_and_variable_sizes():
    ids = np.asarray([0, 0, 1, 2, 2, 2])
    delta = np.array([[1, -1], [0, -1], [-1, 1], [1, 0], [1, 1], [0, -1]])
    rng = np.random.default_rng(CI["seed"])
    sampled = rng.integers(3, size=(CI["draws"], 3))
    indices = [np.flatnonzero(ids == i) for i in range(3)]
    scores = [delta[np.concatenate([indices[i] for i in order])].mean(axis=0) for order in sampled]
    expected = np.percentile(scores, CI["percentiles"], axis=0).T
    np.testing.assert_allclose(intervals(ids, delta, CI), expected)
    assert intervals(np.zeros(6, dtype=int), delta, CI) == [None, None]


def test_no_answer_requires_all_parts_and_strict_gap_and_retains_full_denominator():
    pair = [{"gamma": [62, 10]}, {"gamma": [12, 63]}]
    assert min_gap(pair, 2, "gamma") == 51
    assert min_gap(pair[:1], 2, "gamma") is None
    assert min_gap([{"gamma": [10, 0, 130]}], 1, "gamma") is None
    rows = [event(0, margin=51), event(1, margin=None), event(2, margin=52), event(3, complete=False)]
    metrics = abstention(rows, 51)
    assert metrics["n"] == 4 and metrics["answered"] == 1 and metrics["no_answer"] == 3
    assert metrics["reasons"] == {"no_complete_code": 1, "low_gap": 1, "unresolved_location": 1}
    assert metrics["arms"]["primary"]["uniform_if_withheld"] == .5
    assert metrics["arms"]["primary"]["frozen_accuracy"] == .5
    assert all(v["answered_correct"] + v["answered_wrong"] == 1 for v in metrics["arms"].values())
    assert abstention(rows, 83)["no_answer_rate"] == 1.


def test_held_predictions_are_unchanged_when_coverage_is_low():
    tasks = ["emphasis_clip", "stressed_word", "focus_fit", "focus_fit_context", "correction_slot",
             "query_or_confirm", "list_finished"]
    rows = [event(i, task=task) for i, task in enumerate(tasks)]
    report = recount(rows, CI)
    assert report["all"]["n"] == 7
    assert report["subsets"]["focus"]["n"] == 5
    assert report["subsets"]["language"]["n"] == 3
    assert report["no_answer"]["focus"]["conservative"]["no_answer"] == 5
    assert report["no_answer"]["focus"]["expanded"]["answered"] == 5
    assert report["subsets"]["pair_incomplete"]["n"] == 0


def test_unreleased_input_never_reaches_references(monkeypatch, tmp_path):
    stamp = tmp_path / "design.json"
    stamp.write_bytes(runner.study.pretty({}))
    monkeypatch.setattr(runner, "DESIGN", stamp)
    monkeypatch.setattr(runner, "design", lambda: {})
    monkeypatch.setattr(runner, "owned_targets", lambda: pytest.fail("labels opened"))
    with pytest.raises(ValueError, match="published"):
        runner.run("no release")


def test_role_count_guard_rejects_wrong_paired_direction(monkeypatch):
    rows = [event(0), event(1), event(2)]
    source = [runner.shared.Trial("compare_delivery", i, "emphasis_clip", "?", ("A", "B", "C"), (str(i),))
              for i in range(3)]
    spec = {"n": 3, "groups": 3,
            "arms": {r: {"correct": 2 if r == "primary" else 1, "accuracy": (2 if r == "primary" else 1) / 3}
                     for r in ROLES},
            "primary_minus": {r: {"improved": 1, "lost": 0} for r in ROLES if r != "primary"}}
    summary = {"summary": spec, "tasks": {"emphasis_clip": spec}}
    monkeypatch.setattr(runner, "EXPECTED", {"emphasis_clip": 3})
    runner.check_counts(rows, source, summary)
    spec["primary_minus"]["timing"] = {"improved": 2, "lost": 1}
    with pytest.raises(ValueError, match="paired"):
        runner.check_counts(rows, source, summary)
