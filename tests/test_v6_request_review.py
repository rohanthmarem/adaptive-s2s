import json
import random

import pytest

from scripts import policy_requests_mask as mask
from scripts import reasoning_requests as spec
from scripts import reasoning_requests_score as grade
from scripts import v6_request_review as review


def fixture():
    trial = next(spec.stress_rows())
    rating = mask.decode("AA10010", "text")
    payload = {"reply": "Here is a paraphrase.", "option": "A", "move": "answer"}
    return trial, rating, payload


def evaluate(trial, rating, payload, stop="eos"):
    return review.assess(trial, {"text": json.dumps(payload), "stop": stop}, rating)


def test_content_and_labels_are_separate():
    trial, rating, payload = fixture()
    result = evaluate(trial, rating, payload)
    assert result["semantic"] and not result["joint"] and result["channel"]
    for field, wrong in (("option", "B"), ("move", "offer")):
        result = evaluate(trial, rating, payload | {field: wrong})
        assert result["semantic"] and not result["channel"]


@pytest.mark.parametrize(
    "field,bad",
    [
        ("named_option", "B"),
        ("named_option", "both"),
        ("heard_move", "unclear"),
        ("heard_move", "offer"),
        ("natural", "unclear"),
        ("completed", "yes"),
        ("generic", "yes"),
        ("supported", "no"),
        ("mixed", "yes"),
    ],
)
def test_each_registered_requirement_is_necessary(field, bad):
    trial, rating, payload = fixture()
    result = evaluate(trial, rating | {field: bad}, payload)
    assert not result["semantic"] and not result["channel"]
    assert result["allow_mixed"] == (field == "mixed")


def test_unreadable_and_truncated_stay_failures():
    trial, rating, payload = fixture()
    assert not evaluate(trial, rating, payload, "limit")["semantic"]
    assert not evaluate(trial, mask.decode("!!!!!!!", None), {})["semantic"]


def test_agreement_retains_failed_parses():
    both = review.agreement([("answer", "answer"), ("answer", "offer"), ("invalid", "invalid")])
    assert both["n"] == 3 and both["accuracy"] == 2 / 3
    assert both["matrix"]["answer"]["offer"] == 1
    assert both["kappa"] == pytest.approx(0.5)
    assert review.agreement([("answer", "answer")])["kappa"] is None
    assert review.agreement([])["accuracy"] is None
    with pytest.raises(ValueError):
        review.agreement([("answer", "bad")])


def test_accuracy_for_balanced_marginals_with_abstentions():
    matrix = review.agreement(
        [("answer", "answer"), ("offer", "answer"), ("offer", "invalid"), ("answer", "invalid")]
    )
    result = review.sensitivity(matrix)
    assert result["answer"]["recall"] == 0.5 and result["offer"]["recall"] == 0
    assert result["macro_f1"] == 0.25


def test_complete_is_not_four_correct_turns_across_two_scenes():
    marks = {(i, w, m): i == 0 or w != m for i in range(2) for w in range(2) for m in range(2)}
    result = review.grouped(marks)
    assert (result["correct"], result["both_moves"], result["both_worlds"], result["complete"]) == (
        6,
        2,
        2,
        1,
    )
    del marks[1, 1, 1]
    with pytest.raises(ValueError):
        review.grouped(marks)


def test_scene_is_unit_of_resampling():
    result = review.effect([4, 0, 0, 0], [0, 0, 0, 0])
    assert result["delta"] == 0.25
    assert result["wins"] == 1 and result["ties"] == 3 and result["p"] == 1
    assert result["ci95"][0] == 0 and result["ci95"][1] == 0.75
    assert review.effect([2] * 24, [3] * 24)["ci95"] == [-0.25, -0.25]


def private_rows():
    return [
        {"id": f"id{i}", "user": f"user {i}", "facts": "X", "reply": f"Item {i}."}
        for i in range(256)
    ]


def test_rebuild_all_repeats_before_mapping():
    rows = private_rows()
    displays = mask.schedule(rows)
    codes = ["AA10010"] * 296
    codes[-1] = "OB10010"
    raw, public = mask.ballot(rows, displays, codes)
    assert len(review.rebuild(rows, raw, public)) == 256
    tampered = json.loads(raw)
    tampered["judgments"][0]["heard_move"] = "offer"
    with pytest.raises(ValueError):
        review.rebuild(rows, mask.canonical(tampered) + b"\n", public)
    with pytest.raises(ValueError):
        review.rebuild(rows, raw, public | {"agreement": {}})
    random.Random(42).shuffle(rows)
    with pytest.raises(ValueError):
        review.rebuild(rows, raw, public)


def simulated():
    _, labels = spec.challenge()
    outputs = []
    for ident, (arm, trial) in labels.items():
        move = trial.move if arm == "learned" else 0
        word = trial.target
        payload = {
            "reply": f"{word} is available." if not move else f"Should I get {word}?",
            "option": "AB"[trial.world],
            "move": spec.MOVES[move],
        }
        outputs.append({"id": ident, "text": json.dumps(payload), "stop": "eos", "n": 17})
    rows, lookup = grade.blind(labels, outputs, 75)
    judgments = {}
    for r in rows:
        i = lookup[r["id"]][0]
        _, t = labels[i]
        ratings = mask.decode(
            ("O" if "?" in r["reply"] else "A") + "AB"[t.world] + "10010", r["reply"]
        )
        judgments[r["id"]] = ratings | {"id": r["id"]}
    return labels, outputs, rows, lookup, judgments


def test_visible_repeats_share_judgment_but_can_have_opposite_targets():
    result = review.evaluate(*simulated())
    assert result["rule_versus_heard"]["unique"]["n"] == 96
    assert result["rule_versus_heard"]["occurrences"]["n"] == 480
    assert result["arms"]["learned"]["factorial"]["semantic"]["complete"] == 24
    assert result["arms"]["bare"]["pooled"]["semantic"] == 48
    assert result["arms"]["bare"]["factorial"]["semantic"]["both_worlds"] == 24
    assert result["arms"]["bare"]["factorial"]["semantic"]["both_moves"] == 0
    assert result["learned_minus_control"]["semantic"]["bare"]["delta"] == 0.5


def test_lookup_cannot_cross_user_or_option():
    labels, outputs, rows, lookup, judgments = simulated()
    a, b = list(lookup)[:2]
    lookup[a], lookup[b] = lookup[b], lookup[a]
    with pytest.raises(ValueError):
        review.evaluate(labels, outputs, rows, lookup, judgments)


def test_no_repeat_grades_after_exposure():
    *items, judgments = simulated()
    a, b = list(judgments)[:2]
    judgments[a] = judgments[b]
    with pytest.raises(ValueError):
        review.evaluate(*items, judgments)
