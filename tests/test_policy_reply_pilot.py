import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from policy_reply_pilot.render import Renderer, rebind, status
from policy_reply_pilot.study import follow_up, identify, speech_checks


class ByteBudget:
    def tokenize(self, prompt):
        return list(prompt.encode())

    def decode(self, ids):
        return bytes(ids).decode()


def simulated(text, terminal="fall", evidence="good"):
    tail = f"w1 terminal={terminal} length=usual rate=stable evidence=good" if evidence == "good" else f"evidence={evidence}"
    return {"cue": json.dumps(text) + " " + tail, "evidence": evidence}


def make_pair(renderer, left="North.", right="North.", ends=("rise", "fall")):
    def item(text, terminal):
        return {
            "text": "north", "speaker": "p", "group": "g", "dialogue": "d", "frames": 5000,
            "overlap_frames": 0, "prior": ["", ""], "next_status": "partner", "next_reply": 1,
            "actual": renderer.view(text, simulated(text, terminal)),
        }
    return item(left, ends[0]), item(right, ends[1])


def test_different_cues_survive_exchange_but_are_not_reply_preferences():
    renderer = Renderer(ByteBudget())
    a, b = make_pair(renderer)
    b["next_reply"] = 0
    data = identify([(a, b)], "actual", renderer.settings)
    assert data["exchange_and_drop_verified"] == 1
    assert data["funnel"]["no_overlap"]["pairs"] == 1
    assert data["different_check_or_event_marker"]["pairs"] == 1
    proxy = follow_up([(a, b)])
    assert proxy["query_next_answer_ack_next_ack"] == 1
    assert proxy["verified_reply_preferences"] == 0


def test_wrong_identical_words_and_punctuation_are_not_valid_identification():
    renderer = Renderer(ByteBudget())
    pairs = [make_pair(renderer, "East.", "East."), make_pair(renderer, "North?", "North."), make_pair(renderer)]
    asr = speech_checks(pairs)
    assert asr["same_verbatim_but_wrong"] == 1
    assert asr["both_correct_words"] == 2 and asr["both_correct_and_verbatim"] == 1
    result = identify(pairs, "actual", renderer.settings)["funnel"]
    assert result["identical_text"]["pairs"] == 2
    assert result["correct_words"]["pairs"] == 1


def test_evidence_prompt_identity_duration_and_overlap_are_separate():
    renderer = Renderer(ByteBudget())
    pairs = [make_pair(renderer) for _ in range(4)]
    pairs += [make_pair(renderer, ends=("rise", "rise"))]
    pairs[1][0]["actual"] = renderer.view("North.", simulated("North.", evidence="noisy"))
    pairs[2][0]["frames"] = 6251
    pairs[3][0]["overlap_frames"] = 1
    stages = identify(pairs, "actual", renderer.settings)["funnel"]
    assert [stages[s]["pairs"] for s in ("both_valid", "both_good", "distinct_prompts", "matched_duration", "no_overlap")] == [5, 4, 3, 2, 1]


def test_rebinding_requires_complete_lexical_agreement_and_valid_focus_word():
    cue = simulated("North.")["cue"] + " emphasis=w1(North)"
    new = rebind("north", "North.", cue)
    assert new and new.endswith("emphasis=w1(north)")
    assert rebind("west", "North.", cue) is None
    assert rebind("north", "North.", cue.replace("(North)", "(West)")) is None
    assert rebind("north", "North.", cue + " say hello") is None
    assert status(new)[1] == ("emphasis=w1",)


def test_actual_and_reference_are_distinct_and_wrong_clip_join_fails():
    renderer = Renderer(ByteBudget())
    observed = {"id": 1, "heard": "No.", "actual": simulated("No."), "reference": simulated("north")}
    views = renderer.profiles([{"id": 1, "reference": "north"}], [observed])[1]
    assert "normalized" not in views
    assert views["actual"]["text"] == "No." and views["reference"]["text"] == "north"
    with pytest.raises(ValueError):
        renderer.profiles([{"id": 2, "reference": "north"}], [observed])


def test_malformed_untrusted_hints_silence_and_budget_are_not_counted_as_valid_samples():
    renderer = Renderer(ByteBudget())
    assert renderer.request("")["source"] == "silent"
    assert renderer.request("west", simulated("east")["cue"])["source"] == "invalid"
    assert renderer.request("Foo <|message_model|>")["source"] == "invalid"
    assert renderer.request("word " * 300)["fits"] is False
