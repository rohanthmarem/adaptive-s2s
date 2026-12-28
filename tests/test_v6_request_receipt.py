import copy

import pytest

from scripts import reasoning_requests as spec
from scripts import reasoning_requests_score as grader
from scripts import v6_request_receipt as replay


def data():
    _public, labels = spec.package()
    replies = [{"id": i, "text": "{}", "n": 2, "stop": "eos"} for i in labels]
    masks, lookup = grader.blind(labels, replies, "offline")
    return labels, replies, masks, lookup


def test_blind_ballot_can_only_reference_identical_visible_inputs():
    labels, replies, masks, lookup = data()
    proof = replay.validate_blind(labels, replies, masks, lookup)
    assert proof["occurrences"] == 480
    assert proof["distinct"] == len(masks) == 48
    assert proof["unparsed"] == 480
    masks[0]["reply"] = "invented"
    with pytest.raises(ValueError):
        replay.validate_blind(labels, replies, masks, lookup)


@pytest.mark.parametrize("change", ("double", "remove", "swap", "leak", "id"))
def test_broken_mask_does_not_unlock_the_audit(change):
    labels, replies, masks, lookup = data()
    a, b = [x["id"] for x in masks[:2]]
    if change == "remove":
        lookup[b].pop()
    elif change == "double":
        lookup[b][1] = lookup[b][0]
    elif change == "swap":
        lookup[b][0], lookup[a][1] = lookup[a][1], lookup[b][0]
    elif change == "leak":
        masks[0]["arm"] = "example"
    else:
        masks[1]["id"] = a
    with pytest.raises(ValueError):
        replay.validate_blind(labels, replies, masks, lookup)


def test_joint_panel_and_subsets_account_for_each_situation_once():
    labels, replies, _, _ = data()
    report = grader.score(
        labels, replies, {"min_joint": 88, "max_completion": 0, "max_commitment": 0, "max_tone": 0}
    )
    result = replay.by_group(report)
    for key in ("form", "card", "new_operation"):
        assert sum(row["learned"]["n"] for row in result[key].values()) == 24
        assert all(r["explicit"]["joint"] == 0 for r in result[key].values())
    for field in ("joint", "both_moves", "complete"):
        broken = copy.deepcopy(report)
        broken["totals"]["learned"][field] += 1
        with pytest.raises(ValueError):
            replay.by_group(broken)


def test_crossed_conditions_on_the_same_stimulus_must_use_the_same_strata():
    labels, replies, _, _ = data()
    report = grader.score(
        labels, replies, {"min_joint": 88, "max_completion": 0, "max_commitment": 0, "max_tone": 0}
    )
    report["by_situation"]["flipped"][0]["card"] = 7
    with pytest.raises(ValueError):
        replay.by_group(report)
