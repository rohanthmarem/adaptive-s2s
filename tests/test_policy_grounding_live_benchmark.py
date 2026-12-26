import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from inkling_duplex.llm import Turn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import benchmark_policy_grounding_live as study
import policy_grounding_live_cases as data
from policy_grounding_sgd import Request


def example():
    return Request(
        "topic_a/3/ref",
        "Booking",
        "ref",
        True,
        "What is the booking reference?",
        (Turn("user", "My hotel is booked."), Turn("assistant", "Anything else?")),
        "Your reference is G6RT8X.",
    )


def test_two_source_roles_keep_the_content_and_position_fixed():
    item = example()
    variants = data.conditions(item)
    assert tuple(variants) == tuple(json.loads(data.PROTOCOL.read_text())["interventions"])
    assert variants["absent"] == item.history
    assert variants["user"][:-1] == variants["assistant"][:-1] == item.history
    assert variants["user"][-1].text == variants["assistant"][-1].text == item.supplied
    assert variants["user"][-1].role == "user" and variants["assistant"][-1].role == "assistant"
    for name in ("alternate_user", "alternate_assistant"):
        assert [t.role for t in variants[name]] == ["user", "assistant"] * 2
        assert sum(t.text == item.supplied for t in variants[name]) == 1


def test_predictions_never_use_slot_or_domain_metadata():
    item = example()
    original = study.decisions(item, set())
    other = study.decisions(
        replace(item, key="different", slot="date", service="Trains"), {"what is the booking reference"}
    )
    for mode in data.conditions(item):
        assert original[mode] == other[mode]
    assert original["absent"]["engine"] and not original["user"]["engine"]
    assert original["assistant"]["engine"] and not original["assistant"]["language"]
    assert original["alternate_assistant"]["engine"] and not original["alternate_user"]["engine"]


def test_correctness_counts_zeros_and_bootstraps_dialogues_not_requests(monkeypatch, tmp_path):
    monkeypatch.setattr(study, "OUTPUT", tmp_path)
    item = example()
    records = {
        "request": [
            item,
            replace(item, key="topic_a/7/ref", text="May I have my booking reference?"),
            replace(item, key="topic_b/3/ref"),
            replace(item, key="topic_b/1/id", temporal=False, text="What's the name of the hotel?"),
        ],
        "probe": [item],
        "transaction": [replace(item, text="Reserve it and tell me the reference number.")],
    }
    metrics = study.evaluate(records, {"what is the booking reference"}, "test")
    assert metrics["all_requests"]["n"] == 3
    assert metrics["all_requests"]["dialogues"] == 2
    assert metrics["new_wording"]["n"] == 1
    assert metrics["all_requests"]["arms"]["engine"]["triplet"] == 3
    assert metrics["all_requests"]["arms"]["engine"]["false_on_user"] == 0
    assert metrics["all_requests"]["engine_vs"]["grounded"]["triplet"]["dialogue_ci95"] == [1.0, 1.0]
    assert metrics["fixed_same_history"]["n"] == 1
    assert metrics["transaction"]["forced"]["engine"] == 0
    assert metrics["other_supplied"]["n"] == 1
    assert item.supplied not in (tmp_path / "test_cases.json").read_text()


def test_transfer_does_not_read_any_records_before_matching_a_freeze(monkeypatch, tmp_path):
    target = tmp_path / "freeze.json"
    target.write_text("{}")
    monkeypatch.setattr(study, "FREEZE", target)
    monkeypatch.setattr(study, "manifest", lambda: {"changed": True})
    monkeypatch.setattr(study, "collect", lambda *args: pytest.fail("read before freeze"))
    with pytest.raises(ValueError, match="freeze"):
        study.run("transfer")
    monkeypatch.setattr(study, "manifest", dict)
    monkeypatch.setattr(study, "collect", lambda *args: ({"request": []}, {"duplicate"}))
    with pytest.raises(ValueError, match="multiple splits"):
        study.run("transfer")


def test_training_reader_verifies_exact_git_blob_before_using_a_cached_file(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "DATA", tmp_path)
    path = tmp_path / "train" / "dialogues_001.json"
    path.parent.mkdir()
    path.write_bytes(b"[]")
    digest = hashlib.sha1(b"blob 2\0[]").hexdigest()
    source = {"revision": "f" * 40, "split": "train", "git_blobs": {path.name: digest}}
    assert list(data.train_files(source, False)) == [[]]
    path.write_bytes(b"{}")
    with pytest.raises(ValueError, match="Changed"):
        list(data.train_files(source, False))
    with pytest.raises(ValueError, match="split"):
        list(data.train_files(source | {"split": "test"}, False))
    with pytest.raises(ValueError, match="file"):
        list(data.train_files(source | {"git_blobs": {"../file": digest}}, False))


def test_transaction_history_stops_at_current_user_turn():
    turns = [
        {"turn_id": "0", "speaker": "USER", "utterance": "Tell me about the trip."},
        {"turn_id": "1", "speaker": "SYSTEM", "utterance": "Want to reserve a place?"},
        {"turn_id": "2", "speaker": "USER", "utterance": "Book it now and give me the reference."},
        {"turn_id": "3", "speaker": "SYSTEM", "utterance": "That is complete."},
    ]
    (item,) = data.transactions({"dialogue_id": "sample", "turns": turns})
    assert item.key == "sample/2" and len(item.history) == 2
    assert item.history[-1] == Turn("assistant", turns[1]["utterance"])
    assert not item.supplied
