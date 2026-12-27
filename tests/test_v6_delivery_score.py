import copy

import pytest

from scripts import v6_delivery_score as score


def experiment(monkeypatch):
    monkeypatch.setitem(score.MAIN, "denominator", 4)
    monkeypatch.setitem(score.MAIN, "expected_clusters", 2)
    monkeypatch.setitem(score.MAIN, "bootstrap", 250)
    rows = []
    targets = []
    oracle = []
    for i in range(4):
        pair = []
        for j in range(2):
            ref = (i + j) % 2 if i != 2 else 0
            pair.append(
                {
                    "text": "wait",
                    "teacher_response": ["Ant", "Zebra"][ref],
                    "family_id": str(i // 2),
                }
            )
            correct = {
                "tokens": [ref + 1, 99],
                "scores": [-1.0, -1.0] if i == 2 else ([-3.0, -1.0] if ref else [-1.0, -3.0]),
            }
            constant = {"tokens": [1, 99], "scores": [-2.0, -2.0]}
            item = {arm: copy.deepcopy(constant) for arm in score.infer.ARMS if arm != "oracle"}
            item[score.WIDE] = copy.deepcopy(correct)
            oracle.append({"oracle": copy.deepcopy(correct)})
            rows.append(item)
        targets.append(pair)
    return rows, oracle, targets


def summary(example):
    return score.grade(*example, lambda ids: ("", "Ant", "Zebra")[ids[0]], {"Zebra"}, {99}, [99])


def test_full_grade_counts_both_orientations_duplicates_and_misses(monkeypatch):
    example = experiment(monkeypatch)
    report = summary(example)
    assert report == summary(example)
    row = report["arms"][score.WIDE]
    assert row["both"] == row["joint"] == row["free"] == row["words_both"] == 3
    assert row["training_reuse"] == 3
    assert row["duplicate"] == 1 and row["ties"] == 2 and row["pairs"] == 4
    assert report["gate"]["preference_pass"] and not report["gate"]["production"]
    assert report["effects"][score.WIDE + "_vs_" + score.CONTROL]["both"]["delta"] == 0.75
    example[0][1][score.WIDE] = {"failure": "interrupted"}
    report = summary(example)
    row = report["arms"][score.WIDE]
    assert row["both"] == 2 and row["pairs"] == 4 and row["failed"] == 1
    assert not report["gate"]["completed_without_failure"]
    for r in example[0]:
        r[score.PITCH] = r[score.WIDE]
    assert not summary(example)["gate"]["preference_pass"]


@pytest.mark.parametrize(
    "failure",
    [
        "missing_arm",
        "leaked_answer",
        "truncated",
        "swapped_text",
        "cross_family",
        "empty_score",
        "bad_control",
        "identical_refs",
    ],
)
def test_invalid_run_is_not_scored(monkeypatch, failure):
    example = experiment(monkeypatch)
    rows, oracle, pairs = example
    if failure == "missing_arm":
        rows[0].pop(score.PITCH)
    elif failure == "leaked_answer":
        rows[0].update(oracle[0])
    elif failure == "truncated":
        oracle.pop()
    elif failure == "swapped_text":
        pairs[0][0]["text"] = "go"
    elif failure == "cross_family":
        pairs[0][0]["family_id"] = "1"
    elif failure == "empty_score":
        rows[2][score.CONTROL]["scores"] = []
    elif failure == "bad_control":
        rows[0]["uniform"]["tokens"] = [2, 99]
    else:
        oracle[4]["oracle"]["scores"] = [-2.0, -1.0]
    with pytest.raises(ValueError):
        summary(example)


def test_tied_or_weak_primary_does_not_pass():
    effects = {
        score.WIDE + "_vs_" + k: {"both": {"delta": 0.05, "interval": [0.001, 0.15]}}
        for k in (score.CONTROL, score.PITCH, score.SHUFFLED)
    }
    arms = {score.WIDE: {"failed": 0}}
    assert score.criteria(effects, arms)["preference_pass"]
    main = effects[score.WIDE + "_vs_" + score.CONTROL]["both"]
    main["interval"][0] = 0
    assert not score.criteria(effects, arms)["preference_pass"]
    main.update(delta=0.049, interval=[0.01, 0.11])
    assert not score.criteria(effects, arms)["preference_pass"]
