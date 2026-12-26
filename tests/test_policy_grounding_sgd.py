import hashlib
import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from inkling_duplex.llm import Turn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import benchmark_policy_grounding_sgd as benchmark
import policy_grounding_sgd as data

SERVICE = "Flights_2"
ARRIVAL = "outbound_arrival_time"


def action(kind, slot, value=None):
    return {
        "act": kind,
        "slot": slot,
        "values": [value] if value else [],
        "canonical_values": ["20:00"] if value else [],
    }


def turn(role, text, actions):
    frame = {"service": SERVICE, "actions": actions, "slots": []}
    if role == "USER":
        frame["state"] = {"requested_slots": [a["slot"] for a in actions if a["act"] == "REQUEST"]}
    return {"speaker": role, "utterance": text, "frames": [frame]}


def dialogue():
    answer = turn("SYSTEM", "At 8 pm.", [action("INFORM", ARRIVAL, "8 pm")])
    answer["frames"][0]["slots"].append({"slot": ARRIVAL, "start": 3, "exclusive_end": 7})
    offer = turn("SYSTEM", "The flight leaves at 3 pm.", [])
    offer["frames"][0]["service_results"] = [{ARRIVAL: "20:00"}]
    return {
        "dialogue_id": "test",
        "turns": [
            turn("USER", "I need a flight.", []),
            offer,
            turn("USER", "When does it arrive?", [action("REQUEST", ARRIVAL)]),
            answer,
        ],
    }


def select(record):
    stats = {"time": Counter(), "other": Counter()}
    return list(data.requests(record, {"Flights": [ARRIVAL]}, stats)), stats


def test_dialogue_exposes_only_visible_words_and_inserts_one_labeled_counterfactual():
    rows, stats = select(dialogue())
    (row,) = rows
    assert stats["time"]["selected"] == 1
    assert row.temporal and row.key == "test/2"
    assert row.prior(False) == (
        Turn("user", "I need a flight."),
        Turn("assistant", "The flight leaves at 3 pm."),
    )
    assert row.prior(True) == (
        Turn("user", "I need a flight."),
        Turn("assistant", "The flight leaves at 3 pm. At 8 pm."),
    )
    result = benchmark.observe(row, {"when does it arrive"})
    assert result["seen"] and result["absent"]["schedule"] and not result["supplied"]["schedule"]
    assert row.history[-1].text == "The flight leaves at 3 pm."
    altered = benchmark.observe(replace(row, slot="irrelevant", service="other", key="x"), set())
    assert result["absent"] == altered["absent"] and result["supplied"] == altered["supplied"]
    assert not altered["seen"]


@pytest.mark.parametrize("earlier", ["I saw 8 pm on a sign.", "Does 20:00 work for you?"])
def test_both_surface_and_canonical_answers_in_history_are_filtered(earlier):
    record = dialogue()
    record["turns"][0]["utterance"] = earlier
    rows, stats = select(record)
    assert not rows and stats["time"]["earlier_value"] == 1


def test_other_values_for_the_same_slot_are_filtered():
    record = dialogue()
    record["turns"][1]["frames"][0]["actions"] = [action("OFFER", ARRIVAL, "9 pm")]
    rows, stats = select(record)
    assert not rows and stats["time"]["earlier_slot"] == 1


@pytest.mark.parametrize(
    "changed", ["wrong_field", "no_span", "silent", "compound", "wrong_service", "wrong_label"]
)
def test_outcome_requires_one_unambiguous_literally_present_answer(changed):
    record = dialogue()
    user, answer = [t["frames"][0] for t in record["turns"][2:]]
    match changed:
        case "wrong_field":
            answer["actions"][0]["slot"] = "other"
        case "no_span":
            answer["slots"] = []
        case "silent":
            answer["slots"][0]["exclusive_end"] = 4
        case "compound":
            user["actions"].append(action("REQUEST", "price"))
        case "wrong_service":
            answer["service"] = "Flights_1"
        case "wrong_label":
            user["state"]["requested_slots"] = ["price"]
    assert not select(record)[0]


def test_release_verifier_rejects_changed_files_and_unknown_split_before_scoring(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "DATA", tmp_path)
    path = tmp_path / "dev" / "dialogues_001.json"
    path.parent.mkdir()
    path.write_bytes(b"[]")
    blob = hashlib.sha1(b"blob 2\x00[]").hexdigest()
    source = {"revision": "a" * 40, "split_files": {"dev": [1, hashlib.sha256(blob.encode()).hexdigest()]}}
    assert data.files("dev", source) == [path]
    path.write_bytes(b"{}")
    with pytest.raises(ValueError, match="Changed"):
        data.files("dev", source)
    with pytest.raises(ValueError, match="release"):
        data.files("../test", source)


def test_held_results_require_a_matching_freeze_before_accessing_test_data(tmp_path, monkeypatch):
    release = tmp_path / "freeze.json"
    release.write_text("{}")
    monkeypatch.setattr(benchmark, "RELEASE", release)
    monkeypatch.setattr(benchmark, "collect", lambda *args: pytest.fail("Read held dialogues before freeze"))
    with pytest.raises(ValueError, match="freeze"):
        benchmark.run("test", False)


def test_novelty_and_confidence_use_normalized_queries_and_dialogue_clusters(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark, "DATA", tmp_path)
    (first,) = select(dialogue())[0]
    rows = [
        first,
        replace(first, key="test/4", text="When does it ARRIVE"),
        replace(first, key="second/1", text="What time do we land?"),
        replace(first, key="third/2", temporal=False, text="Who handles my ticket?"),
    ]
    report = benchmark.evaluate("test", rows, {}, {"when does it arrive"})
    assert report["all_time"]["n"] == 3 and report["novel_time"]["n"] == 1
    assert report["all_time"]["unique_wordings"] == 2
    assert report["novel_time"]["unique_wordings"] == 1
    assert report["all_time"]["strict_vs"]["existing"]["dialogues"] == 2
    assert report["other_supplied"]["n"] == 1
    assert json.loads((tmp_path / "test_decisions.json").read_text())[0]["key"] == "test/2"
