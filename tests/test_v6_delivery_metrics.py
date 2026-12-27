import math

import numpy as np
import pytest

from scripts import v6_delivery_metrics as m

STOP = [15, 16]
WORDS = {1: "welcome aboard", 2: "take your time", 3: "same answer", 4: "Welcome aboard!", 5: ""}
A = WORDS[1]
B = WORDS[2]


def decoded(tokens):
    return " ".join(WORDS[k] for k in tokens)


def result(letter=1, first=-2.0, last=-0.5):
    return {"tokens": [letter, 15], "scores": [first, last]}


def trial(responses, refs=(A, B), baseline=None):
    if baseline is None:
        baseline = [result(3, -3, -4)] * 2
    return m.grade(responses, refs, baseline, STOP, decoded, {A}, set())


def test_reverse_lexical_order_matches_both_references_and_generation():
    record = trial([result(), result(2, -0.7, -1.2)])
    assert (record["both"], record["reversed"], record["joint"]) == (1, 0, 1)
    assert record["hits"] == 2 and record["changed"] == 1 and record["finished"] == 2
    assert record["above_text"] == 1 and record["words_both"] == record["free"] == 1
    assert record["training_reuse"] == 1
    assert record["unknown_content"] == 2 and record["free_reverse"] == 0


def test_exchanging_recordings_exchanges_success_and_reversal():
    swapped = trial([result(2, -0.77, -1.2), result()])
    assert swapped["reversed"] == swapped["free_reverse"] == 1
    assert swapped["both"] == swapped["joint"] == swapped["free"] == swapped["hits"] == 0


def test_one_strong_preference_can_win_joint_without_winning_the_pair():
    item = trial([result(), result(1, -1.0, -0.9)])
    assert item["joint"] == 1 and item["both"] == item["changed"] == 0
    assert item["hits"] == 1
    assert trial([result()] * 2)["joint"] == 0


def test_duplicate_references_ties_and_empty_answers_are_counted():
    dup = trial([result(1, -0.5, -0.5), result(2, -0.8, -0.8)], (A, A))
    assert (
        dup["duplicate"] == 1
        and dup["ties"] == 2
        and dup["both"] == dup["free"] == dup["joint"] == 0
    )
    with pytest.raises(ValueError):
        trial([result(), result()], (A, A))
    item = trial([result(1, -0.4000001, -0.4), result(5, -0.4, -0.5)])
    assert item["ties"] == 1 and item["empty"] == 1 and item["both"] == item["free"] == 0
    assert item["finished"] == 1


def test_one_failure_or_truncation_is_retained():
    broken = trial([result(), {"failure": "interrupted"}])
    assert broken["failed"] == 1 and broken["hits"] == broken["finished"] == 1
    assert (
        broken["both"]
        == broken["changed"]
        == broken["joint"]
        == broken["free"]
        == broken["above_text"]
        == 0
    )
    limited = trial([result(), result(2, -0.5, -3.0) | {"tokens": [2] * 40}])
    assert limited["limited"] == limited["both"] == 1 and limited["free"] == limited["changed"] == 0


def test_invalid_special_and_unavailable_baseline_cannot_create_hits():
    top = result(2, -0.1, -2.0)
    r = m.grade([result(), top], (A, B), [{"failure": "interrupted"}, top], STOP, decoded, {A}, {2})
    assert r["both"] == r["invalid"] == 1 and r["above_text"] == r["free"] == 0
    with pytest.raises(ValueError):
        trial([result()])


def test_cluster_reweighting_keeps_denominator_and_repeats_whole_families():
    groups = ["a", "a", "a", "b"]
    draw = m.bootstrap(groups, 4000, 31)
    assert draw.shape == (4000, 2)
    out = m.contrast([1, 1, 1, 0], [0, 0, 0, 1], groups, draw)
    assert out["delta"] == 0.5 and out["interval"] == [-1, 1]
    assert out["wins"] == 3 and out["losses"] == 1
    assert out["better_families"] == out["worse_families"] == 1 and out["family_sign_p"] == 1.0
    assert out["leave_one_out"] == [-1.0, 1.0]
    assert np.array_equal(draw, m.bootstrap(groups, 4000, 31))
    with pytest.raises(ValueError):
        m.contrast([1, 0], [0, 1], groups, draw)


def test_recognition_per_class_and_pair_dissent():
    y = np.array([0, 1, 0, 2])
    q = np.array([[0.7, 0.2, 0.1], [0.2, 0.7, 0.1], [0.3, 0.2, 0.5], [0.9, 0.05, 0.05]])
    r = m.recognition(y, q)
    assert r["both"] == r["reversed"] == 1
    assert r["accuracy"] == 0.5 and r["macro"] == 0.5 and r["n"] == 4
    assert r["nll"] == pytest.approx(-sum(map(math.log, [0.7, 0.7, 0.3, 0.05])) / 4)
    assert r["confusion"] == [[1, 0, 1], [0, 1, 0], [1, 0, 0]]
    assert r["brier"] == pytest.approx(np.square(q - np.eye(3)[y]).sum() / 4)
    for invalid in [q * 2, q[:2], q * np.nan]:
        with pytest.raises(ValueError):
            m.recognition(y, invalid)
