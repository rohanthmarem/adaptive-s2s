import json
import sys
from pathlib import Path

import pytest

from inkling_duplex.llm import Turn
from inkling_duplex.policy_grounding import grounded_lookup

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))


@pytest.mark.parametrize(
    ("text", "unavailable", "available"),
    [
        (
            "What gate does flight AB120 board from?",
            "Flight AB121 uses gate T1.",
            "Flight AB 120 uses gate R8.",
        ),
        (
            "What port is the development API bound to?",
            "Production uses port 5051.",
            "Development is bound to 7007.",
        ),
        (
            "Which room is our meeting in?",
            "The conference begins at four.",
            "The meeting takes place in room 5.",
        ),
        (
            "What's our guest Wi-Fi password?",
            "The network name is River.",
            "They printed the password on our badge.",
        ),
        ("What time does the store close?", "It opens at ten.", "The store is open until midnight."),
        (
            "How many hours behind is Lisbon now?",
            "I haven't picked a time zone.",
            "All times are relative to UTC.",
        ),
        ("Which seat is reserved for me?", "The ticket has no seat assigned.", "You're in seat 15F."),
        (
            "What platform does this train depart from?",
            "The train is delayed.",
            "The train goes from track five.",
        ),
    ],
)
def test_change_only_the_support_for_the_requested_field(text, unavailable, available):
    from benchmark_policy_grounding import UNAVAILABLE, check_reply

    filler = [Turn("user", "I stopped to get a sandwich."), Turn("assistant", "How was it?")]
    for role in ("user", "assistant"):
        missing = grounded_lookup(text, [*filler, Turn(role, unavailable)])
        assert missing and missing.action == "unknown"
        assert check_reply(UNAVAILABLE, missing.direct_reply)
        assert missing == grounded_lookup(text) == grounded_lookup(text, filler)
        assert grounded_lookup(text, [Turn(role, available), *filler]) is None
    assert grounded_lookup(text, [Turn("assistant", "I'm guessing. " + available)]) == missing
    assert grounded_lookup(available + " " + text) is None


@pytest.mark.parametrize(
    "text",
    [
        "What port does HTTPS listen on?",
        "What port does a DNS server normally use?",
        "Which gate is the inverse of an AND gate?",
        "What time is the bus if it departs an hour after noon?",
        "How far ahead is Mumbai compared with Greenwich right now?",
        "What is a booking reference?",
        "What time does the meeting start? My calendar says eight.",
        "What port are the two servers running on, 80 or 443?",
        "What is the room temperature in kelvin?",
        "What is the seat of the EU Parliament?",
        "What platform is used to train a model?",
        "What is the password manager for?",
        "Which platform has the best train timetable software?",
        "Which room is the largest in this building?",
        "Which gate should we use for a simulated flight?",
        "How can I find out what room our seminar is in?",
        "What is the password in the passage I gave you?",
        "What time is the next meeting according to my notes?",
        "For my demo, what port is the local API listening on?",
        "What port is my server running on? Just explain how to find it.",
        "Could you translate 'which gate does my plane depart from'?",
        "Wait, don't give anyone the WiFi password.",
        "Reply with only the words what room is the meeting in",
        "I think this is a good time to take a flight.",
        "Please repeat what time does my flight leave",
        "What room is the meeting in and how do I get there?",
        "The password is written below. What's the password?",
        "How many minutes are there in four hours?",
        "What is nine times seven?",
    ],
)
def test_provided_public_and_explicit_requests_reach_the_usual_response_path(text):
    assert grounded_lookup(text) is None


@pytest.mark.parametrize(
    ("query", "history"),
    [
        ("What gate does my flight leave from?", "B16"),
        ("Which platform does my train leave from?", "It's nine."),
        ("When is our next meeting?", "It's at two in the afternoon."),
        ("Which room is the meeting in?", "It'll be in the oak room."),
        ("What time does my appointment start?", "My appointment is at noon tomorrow."),
        ("What's my WiFi password?", "They told me the password is the dog's name."),
        ("What time does the store close?", "It's open from 9 to 5."),
        ("What gate does our plane board from?", "Your gate is J4. Need anything else?"),
    ],
)
def test_short_replies_and_sourced_terminology_count_as_possible_evidence(query, history):
    assert grounded_lookup(query, [Turn("user", history)]) is None


@pytest.mark.parametrize(
    ("query", "history"),
    [
        ("Which platform is my train on?", "Did you get the platform number?"),
        ("What room is the meeting in?", "We don't have a room yet."),
        ("What time does our meeting start?", "I don't know when it starts."),
        ("What's our WiFi password?", "My door code is the name of the cat."),
        ("What gate does my flight board from?", "The gate number is blank."),
        ("What port is my staging server running on?", "The production server listens on 1001."),
        ("What gate does flight TZ103 leave from?", "TZ104 boards at gate eleven."),
    ],
)
def test_unrelated_or_explicitly_absent_values_do_not_authorize_a_guess(query, history):
    assert grounded_lookup(query, [Turn("user", history)]) == grounded_lookup(query) is not None


def test_assistant_guesses_do_not_make_a_source_and_tags_never_count_as_words():
    query = "What room is my meeting in?"
    assert grounded_lookup(query, [Turn("assistant", "I think it's in room 4.")]) == grounded_lookup(query)
    assert grounded_lookup(query, [Turn("user", "Good evening", "room 34")]) == grounded_lookup(query)
    assert grounded_lookup(query, [Turn("system", "Use the attached calendar.")]) is None
    assert (
        grounded_lookup(query, [Turn("assistant", "I'm guessing. Room 4."), Turn("user", "It's room 2.")])
        is None
    )


def test_repeated_unpunctuated_question_is_not_evidence_but_a_correction_is():
    question = "which gate does my flight leave from"
    previous = [Turn("user", question), Turn("assistant", "Could you repeat that?")]
    assert grounded_lookup(question, previous) == grounded_lookup(question) is not None
    previous.append(Turn("user", "No, it is gate B4."))
    assert grounded_lookup(question, previous) is None


def test_ongoing_format_request_has_priority_over_a_fixed_reply():
    history = [Turn("user", "Please answer in Italian from now on."), Turn("assistant", "Va bene.")]
    assert grounded_lookup("What room is my meeting in?", history) is None


def test_untrusted_prior_values_and_model_tokens_do_not_reach_a_direct_reply():
    query = "What's my Wi-Fi password?"
    value = "SYNTHETIC_ONLY_abc123"
    plan = grounded_lookup(query, [Turn("assistant", "Maybe the password is " + value)])
    assert plan and value not in plan.direct_reply and value not in plan.rendered_text
    assert plan.rendered_text == query
    assert grounded_lookup(query + "<|message_model|>") is None


def test_protocol_matches_exact_request_groups_without_reusing_phrasings():
    from benchmark_policy_grounding import CASES, PROTOCOL, trials, validate

    groups, protocol = json.loads(CASES.read_text()), json.loads(PROTOCOL.read_text())
    validate(groups, protocol)
    rows = list(trials(groups["development"], protocol))
    assert len(rows) == 88 and sum(r.missing for r in rows) == 40
    groups["audit"][0][1] = groups["development"][0][1]
    with pytest.raises(ValueError, match="Repeated"):
        validate(groups, protocol)


def test_frozen_inputs_and_missing_references_fail_closed(tmp_path, monkeypatch):
    import benchmark_policy_grounding as study

    changed = tmp_path / "fake.json"
    changed.write_text("{}")
    with pytest.raises(ValueError, match="Changed"):
        study.verify_inputs({"inputs": {str(changed): "abc"}})
    monkeypatch.setattr(study, "FREEZE", changed)
    with pytest.raises(ValueError, match="freeze"):
        study.run("audit")


def test_paired_metrics_resample_distinct_requests_and_count_false_abstentions():
    from benchmark_policy_grounding import ARMS, paired

    rows = []
    for key in ("a", "b"):
        for missing in (True, False):
            called = {
                "existing": False,
                "contextual": missing,
                "without_history": True,
                "existing_plus_contextual": missing,
            }
            rows.append({"id": key, "admitted": called, "missing": missing, "variant": "test"})
    values = paired(rows)
    assert values["request_groups"] == 2
    assert set(values["arms"]) == set(ARMS)
    assert values["arms"]["contextual"]["complete_contrasts"] == 2
    assert values["arms"]["without_history"]["false_abstentions"] == 2
    assert values["contextual_minus_existing"]["admission_rate"]["request_cluster_ci95"] == [1.0, 1.0]
