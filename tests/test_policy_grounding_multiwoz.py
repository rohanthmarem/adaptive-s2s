import hashlib
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from inkling_duplex.llm import Turn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import benchmark_policy_grounding_multiwoz as benchmark
import policy_grounding_multiwoz as data

PROBES = {"ref": "What's my booking reference?", "arriveby": "When does my train arrive?"}


def sample():
    texts = (
        "I booked a hotel.",
        "How can I help?",
        "Could I have the reference number?",
        "Your reference number is XY2115.",
    )
    dialogue = {
        "dialogue_id": "d.json",
        "turns": [
            {
                "utterance": text,
                "speaker": ("USER", "SYSTEM")[index % 2],
                "turn_id": str(index),
            }
            for index, text in enumerate(texts)
        ],
    }
    positions = {str(i): {"span_info": [], "dialog_act": {}} for i in range(4)}
    positions["2"]["dialog_act"] = {"Hotel-Request": [["ref", "?"]]}
    start = texts[3].index("XY2115")
    positions["3"]["span_info"] = [["Booking-Book", "ref", "XY2115", start, start + 6]]
    return dialogue, positions


def test_system_reply_is_excluded_from_missing_context_and_inserted_verbatim_for_support():
    dialogue, acts = sample()
    selected = dict(data.requests(dialogue, acts, PROBES))
    assert set(selected) == {"request", "probe"}
    question, probe = selected["request"], selected["probe"]
    assert question.text == dialogue["turns"][2]["utterance"] and probe.text == PROBES["ref"]
    assert (
        question.history
        == probe.history
        == (
            Turn("user", "I booked a hotel."),
            Turn("assistant", "How can I help?"),
        )
    )
    assert question.prior(False) == question.history
    assert question.prior(True)[-1].text == "How can I help? Your reference number is XY2115."
    assert question.prior(True) == probe.prior(True)
    assert question.temporal and question.key == "d.json/2/ref"
    result, rows = benchmark.evaluate(
        {"request": [question], "probe": [probe]}, {data.normalize(question.text)}
    )
    assert result["shared_history_pairs"] == 1 and result["primary_overlap_requests"] == 1
    assert result["primary"]["arms"]["grounded"]["both_correct"] == 1
    changed = benchmark.observe(replace(question, key="elsewhere", service="other", slot="random"), set())
    assert rows["primary"][0]["absent"] == changed["absent"]
    assert rows["primary"][0]["supplied"] == changed["supplied"]


@pytest.mark.parametrize(
    "issue", ["earlier_slot", "earlier_literal", "inline", "offset", "value", "act", "two"]
)
def test_support_requires_one_matching_span_and_no_prior_answer(issue):
    dialogue, acts = sample()
    span = acts["3"]["span_info"][0]
    match issue:
        case "earlier_slot":
            acts["1"]["span_info"].append(["Hotel-Inform", "ref", "another", 0, 7])
        case "earlier_literal":
            dialogue["turns"][0]["utterance"] += " It says xy2115."
        case "inline":
            dialogue["turns"][2]["utterance"] += " Is it XY2115?"
        case "offset":
            span[-1] -= 1
        case "value":
            span[2] = "other"
        case "act":
            span[0] = "Hotel-Request"
        case "two":
            acts["3"]["span_info"].append(span)
    assert not list(data.requests(dialogue, acts, PROBES))


def test_combined_action_can_supply_a_controlled_probe_but_does_not_enter_the_primary_panel():
    dialogue, acts = sample()
    acts["2"]["dialog_act"]["Hotel-Request"].append(["phone", "?"])
    selected = dict(data.requests(dialogue, acts, PROBES))
    assert list(selected) == ["probe"]


def test_an_unrelated_slot_only_contributes_to_the_supplied_controls():
    dialogue, acts = sample()
    acts["2"]["dialog_act"] = {"Train-Request": [["id", "?"]]}
    acts["3"]["span_info"][0][:2] = ["Train-Inform", "id"]
    dialogue["turns"][2]["utterance"] = "What's the train ID?"
    selected = dict(data.requests(dialogue, acts, PROBES))
    assert list(selected) == ["request"]
    report, rows = benchmark.evaluate({"request": [selected["request"]], "probe": []}, set())
    assert report["primary"]["n"] == 0 and report["other_supplied"]["n"] == 1
    assert rows["other_supplied"][0]["absent"] == {}


def test_testing_checks_freeze_before_loading_and_rejects_overlapping_dialogues(tmp_path, monkeypatch):
    path = tmp_path / "freeze.json"
    path.write_text("{}")
    monkeypatch.setattr(benchmark, "RELEASE", path)
    monkeypatch.setattr(benchmark, "manifest", lambda: {"changed": True})
    monkeypatch.setattr(benchmark, "collect", lambda *args: pytest.fail("Read before freeze"))
    with pytest.raises(ValueError, match="freeze"):
        benchmark.run("test", False)
    monkeypatch.setattr(benchmark, "manifest", dict)
    monkeypatch.setattr(benchmark, "collect", lambda *args: ({"request": [], "probe": []}, {"same"}))
    with pytest.raises(ValueError, match="both splits"):
        benchmark.run("test", False)


def test_only_pinned_public_files_are_accepted(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "DATA", tmp_path)
    path = tmp_path / "dialog_acts.json"
    path.write_bytes(b"{}")
    digest = hashlib.sha1(b"blob 2\x00{}").hexdigest()
    source = {"revision": "a" * 40, "git_blobs": {"dialog_acts.json": digest}}
    assert data.release("dialog_acts.json", source, False) == {}
    path.write_bytes(b"[]")
    with pytest.raises(ValueError, match="Changed public"):
        data.release("dialog_acts.json", source, False)
    with pytest.raises(ValueError, match="Invalid"):
        data.release("../dialog_acts.json", source, False)
