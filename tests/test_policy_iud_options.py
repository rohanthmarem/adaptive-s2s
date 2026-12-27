import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from policy_iud.catalog import words
from policy_iud.options import actions, balance, locate, response
from policy_iud.reference import intervals


def task():
    return {
        "instruction": "Set the bronze key in a locker under the sign.",
        "all_referents": ["bronze key", "locker", "sign"],
        "prosody_clarification": [
            {"interpretation": "Set the bronze key into a locker (that is under the sign).", "prosody_cue": "first"},
            {"interpretation": "Set the bronze key that is in a locker under the sign.", "prosody_cue": "second"},
        ],
        "intent_groundtruth": [
            {
                "goal_intent_referents": ["bronze key", goal], "detail_intent_referents": [detail],
                "avoidance_intent_referents": [], "all_details": {head: ["relation"]},
            } for goal, detail, head in (("locker", "sign", "locker"), ("sign", "locker", "bronze key"))
        ],
    }


def test_published_option_order_and_prosody_instructions_cannot_encode_answers():
    record = task()
    neutral, orientations = actions(record)
    for field in ("prosody_clarification", "intent_groundtruth"):
        record[field].reverse()
    for choice in record["prosody_clarification"]:
        choice.update(prosody_cue="new", example="unknown")
    assert actions(record) == (neutral, orientations[::-1])
    assert neutral["entities"] == [[2, 4], [6, 7], [9, 10]]
    assert all(set(c) == {"plan", "roles"} for c in neutral["options"])
    with pytest.raises(ValueError):
        locate(["a", "b", "b"], ["b"])


def test_reply_contract_copies_every_action_and_relation():
    spec, _ = actions(task())
    for i, option in enumerate(spec["options"]):
        assert response(option, i, "repeat") == option["plan"]
        question = response(option, i, "confirm")
        assert question.endswith("?") and words(question)[3:] == words(option["plan"])
        assert response(option, i, "choice_only") == ("One.", "Two.")[i]
    with pytest.raises(ValueError):
        response(option, 2, "repeat")


def test_a_different_recording_does_not_excuse_a_reused_template_family():
    def pair(speaker, key, family):
        return {i: {"speaker": speaker, "word_id": key, "family": family, "correct": i} for i in range(2)}

    split = {"fit": pair(1, 3, 7), "blind": pair(2, 4, 8)}
    balance(split)
    for conflict in (pair(1, 4, 8), pair(2, 3, 8), pair(2, 4, 7)):
        with pytest.raises(ValueError, match="Overlapping"):
            balance(split | {"blind": conflict})
    split["fit"].pop(0)
    with pytest.raises(ValueError, match="complementary"):
        balance(split)


def test_alignment_sensitivity_keeps_bad_or_zero_cells_out_of_primary():
    data = b"0.0\t0.2\tThe\n0.2\t0.3\tkey."
    assert intervals(data, ["the", "key"], 0.3) == ("usable", [[0, 0.2], [0.2, 0.3]])
    assert intervals(data, ["the", "door"], 0.3) == ("word_mismatch", [])
    assert intervals(data.replace(b"0.3", b"0.2"), ["the", "key"], 0.3) == ("zero_or_negative", [])
    assert intervals(data, ["the", "key"], 0.1) == ("out_of_range", [])
