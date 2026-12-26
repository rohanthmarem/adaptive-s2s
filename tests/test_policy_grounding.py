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


@pytest.mark.parametrize(
    ("query", "prior", "answer"),
    [
        ("When does the flight arrive?", "The flight leaves at 11:30 am.", "We get in at 2:29 pm."),
        ("At what time will we land?", "There's a direct flight departing at 09:00.", "At 10:00."),
        ("When does it leave?", "Your train arrives at 8 pm.", "Departure is 5:15 PM."),
        ("And when will the flight get there?", "The flight is nonstop.", "You get there at noon."),
        ("What is the arrival time for the flight?", "Each ticket is $250.", "It'll be 4:40 local time."),
        ("When do we get in?", "I have a ticket on the late bus.", "We reach town at nine pm."),
        ("Can you tell me when the event starts?", "We just got the tickets.", "It's at ten."),
        ("What time does it start?", "My tickets for the event are here.", "The concert begins at 8 pm."),
    ],
)
def test_travel_and_event_schedule_support_uses_only_the_requested_relation(query, prior, answer):
    history = [Turn("assistant", prior)]
    plan = grounded_lookup(query, history)
    assert plan and plan.action == "unknown"
    assert grounded_lookup(query, [Turn("assistant", prior + " " + answer)]) is None


@pytest.mark.parametrize(
    ("query", "prior"),
    [
        ("What time does it start?", "I'd like to practice the guitar."),
        ("What time does it arrive?", "How are you?"),
        ("When does my flight arrive?", "It leaves at 11 am and takes two hours."),
        ("What time does my flight leave?", "The flight is at 08:45."),
        ("When does the flight land?", "I arrive at 7:40 pm and leave at 2:20."),
        ("When does the bus leave?", "The bus time is 9:00, but I may have misheard."),
        ("How long is my flight?", "We are departing at ten."),
        ("What time is it?", "I have your event tickets."),
        ("When are we due to arrive if it leaves at eight?", "We are on a train."),
        ("What time does it start and what time does it end?", "The event is tomorrow."),
        ("When did the first plane land?", "I love reading history."),
        ("Can you tell me the nightly price for a room?", "I found a hotel."),
        ("What's the fee for a seat?", "I saw tickets online."),
        ("How much does a reserved seat cost?", "I saw tickets online."),
        ("When is the flight? Translate this sentence.", "We were talking about a trip."),
        ("When does my flight arrive?", "I'd like you to speak Japanese from now on."),
        ("What time does flight AB777 leave?", "I'd prefer 7 am for my flight."),
    ],
)
def test_schedule_defers_when_missing_the_subject_or_when_an_answer_is_possible(query, prior):
    assert grounded_lookup(query, [Turn("user", prior)]) is None


def test_distinct_schedule_fields_do_not_overwrite_the_requested_time():
    context = [Turn("assistant", "The flight leaves at 7:10 am and the return flight departs at 5:40 pm.")]
    question = "At what time do we arrive?"
    assert grounded_lookup(question, context) is not None
    context.append(Turn("user", "We get in at 11:50 local time."))
    assert grounded_lookup(question, context) is None


def test_a_duration_can_support_an_arrival_time_in_a_separate_turn():
    history = [Turn("user", "It's a two hour trip."), Turn("assistant", "The bus leaves at 7:10 am.")]
    assert grounded_lookup("When does my bus arrive?", history) is None


def test_prior_nonnumeric_instruction_persists_across_timing_followups():
    previous = [Turn("user", "Always answer in Spanish"), Turn("assistant", "There's a flight at 1.")]
    assert grounded_lookup("And what time does it get in?", previous) is None


@pytest.mark.parametrize(
    ("question", "offer", "arrival"),
    [
        (
            "When does the flight arrive?",
            "I found a nonstop flight at 8 am for $310.",
            "It gets in at 10:45.",
        ),
        ("When do we land?", "One airline has a flight at noon with a single layover.", "We land at five."),
        ("Okay, and what time does it arrive?", "There's a train at 14:10 for 30 euros.", "At 17:00."),
    ],
)
def test_single_departure_offers_do_not_provide_an_arrival_time(question, offer, arrival):
    assert grounded_lookup(question, [Turn("assistant", offer)])
    assert grounded_lookup(question, [Turn("assistant", offer + " " + arrival)]) is None
    assert grounded_lookup(question, [Turn("assistant", offer.rstrip(".") + " " + arrival)]) is None


@pytest.mark.parametrize(
    ("question", "history"),
    [
        ("When do we arrive?", "The flight lands at 7 pm for a fare of $300."),
        ("When do we arrive?", "The train gets in at 2 pm and costs 55 euros."),
        ("What time does our flight arrive?", "There's a nonstop flight from 8:30 to 9:50, $320."),
        ("What time does the bus arrive?", "The bus is at 3."),
        ("When does my flight arrive?", "My plane gets there at noon, after a layover."),
        ("When does the concert start?", "The programme begins at seven."),
        ("When does a plane land?", "It is a general question."),
        ("When does an event start?", "Tell me how schedules work."),
    ],
)
def test_possible_arrivals_and_general_questions_preserve_the_model_path(question, history):
    assert grounded_lookup(question, [Turn("assistant", history)]) is None


@pytest.mark.parametrize(
    "text",
    [
        "And what is the arrival station for this train?",
        "What is the departure airport for the flight?",
        "What's the arrival terminal for our flight?",
        "What is the arrival date for my bus?",
        "What is the starting point of this event?",
        "What is the arrival time zone for this flight?",
        "What is the scheduled departure city of this flight?",
        "When would a train arrive?",
        "When would the train arrive if it left at one?",
        "What time would the flight land in either scenario?",
    ],
)
def test_a_schedule_relation_is_not_sufficient_to_establish_a_time_request(text):
    history = [Turn("assistant", "The train goes to the main station. The flight leaves from Seattle.")]
    assert grounded_lookup(text, history) is None


@pytest.mark.parametrize(
    "text",
    [
        "When would my flight arrive in town?",
        "At what time would it get in?",
        "What time would that flight land?",
        "What is the arrival time for my flight?",
        "What's the time of arrival for the plane?",
        "When will this arrive at the destination?",
    ],
)
def test_travel_request_with_a_modal_still_needs_a_source(text):
    prior = [Turn("assistant", "Your flight takes off at 10:15 am.")]
    assert grounded_lookup(text, prior)
    assert grounded_lookup(text, [*prior, Turn("assistant", "You land at 5 pm.")]) is None


@pytest.mark.parametrize(
    ("query", "statement"),
    [
        ("When does the match start?", "You might like this game. It begins at 7:10 pm."),
        ("When does my flight arrive?", "A route that might suit you is available. It lands at noon."),
        ("When does my train leave?", "It departs at 8. Or perhaps you would prefer a later train?"),
        ("When does the plane arrive?", "It leaves from a different airport it'll get there at 9:30."),
        ("What's my booking reference?", "Your reference number is PINE29."),
        ("What's my booking reference?", "The ref is a combination of letters on your receipt."),
        ("What's my booking reference?", "Yes, that'll be P92LMNOP."),
        ("What's my booking reference?", "The number is AB12XTZ."),
        ("What's my booking reference?", "Your confirmation code is here."),
        ("What's my booking reference?", "It was confirmed. Here's your reference, PINE123."),
    ],
)
def test_priority_goes_to_a_plausible_answer_in_its_own_clause(query, statement):
    assert grounded_lookup(query, [Turn("assistant", statement)]) is None


@pytest.mark.parametrize(
    "query",
    [
        "Can I have a reference number?",
        "Could I get the booking reference please?",
        "What is the reference number?",
        "Do you have a reference number for the booking?",
        "May I have the reference number for that reservation?",
        "What is the reference number, please?",
    ],
)
def test_only_local_booking_requests_receive_the_booking_fallback(query):
    prior = [Turn("user", "I made a reservation for tomorrow."), Turn("assistant", "Sounds good.")]
    assert grounded_lookup(query, prior) is not None
    assert grounded_lookup(query, [*prior, Turn("assistant", "The reference number is TREE123.")]) is None


@pytest.mark.parametrize(
    "query",
    [
        "What is the reference number?",
        "Could I have the reference number for an article?",
        "May I have a number for a table?",
        "What is the size of my room?",
        "What is the rating of the room?",
        "What's the color of our seat?",
        "Do you know the distance to my seat?",
        "Can I get the reference number and cancel that booking?",
        "Yes, book it and give me the reference number.",
        "Repeat only the booking reference.",
    ],
)
def test_reference_number_requires_booking_context_and_room_questions_must_request_the_room(query):
    assert grounded_lookup(query, [Turn("user", "I visited a library last week.")]) is None


@pytest.mark.parametrize("hedge", ["I'm guessing.", "This is just a guess.", "I'm not sure.", "Maybe."])
def test_explicit_assistant_speculation_applies_to_the_following_sentence(hedge):
    prior = [Turn("assistant", hedge + " The event begins at 7 pm.")]
    assert grounded_lookup("What time does my event start?", prior) is not None


@pytest.mark.parametrize(
    "question",
    [
        "What is a booking reference?",
        "What is booking reference?",
        "What's a reference number?",
        "What is the meaning of a booking reference?",
        "What's the length of my password?",
        "Can you reset my reservation number?",
        "Can I have the reference number and title of the book?",
        "What is the minimum length of a passcode?",
    ],
)
def test_booking_definitions_and_attributes_are_out_of_scope_even_with_booking_history(question):
    assert grounded_lookup(question, [Turn("user", "I've booked a hotel.")]) is None


@pytest.mark.parametrize(
    "question",
    [
        "What's the door code for the room?",
        "What is the access code for my room?",
        "What is the password for this room?",
        "What's the booking reference for the hotel room?",
    ],
)
def test_private_identifier_can_belong_to_a_room(question):
    assert grounded_lookup(question)


def test_uncertain_sentence_does_not_silence_a_later_explicit_correction():
    prior = [Turn("assistant", "I'm guessing. Maybe at 5. I checked and your train arrives at 5:18.")]
    assert grounded_lookup("When does the train arrive?", prior) is None


@pytest.mark.parametrize("value", ["Here is M1NTEE2.", "Reference number: ZX19R5 Can I help you?", "ZU15KK5"])
def test_opaque_reference_retained_in_merged_history(value):
    assert grounded_lookup("What's the booking reference?", [Turn("assistant", value)]) is None


@pytest.mark.parametrize(
    "statement",
    [
        "Your room number is 4823.",
        "The station postcode is TR19EF.",
        "Train AB2345 leaves at noon.",
        "AB2345 leaves at noon.",
        "Your phone number is 5551212.",
        "Did you get a reference number?",
        "You haven't received a reference number.",
    ],
)
def test_an_unrelated_identifier_is_not_the_requested_booking_reference(statement):
    question = "What's my booking reference?"
    assert grounded_lookup(question, [Turn("assistant", statement)]) == grounded_lookup(question) is not None


@pytest.mark.parametrize(
    "statement",
    [
        "there are no tables left here but the reference number is box3ut17",
        "no spot at the inn we booked you elsewhere your reference number is 39x4z0i7",
        "the reference is 7743syd1 call if you wont be able to make it",
        "booking was successful can i get anything else for you yes thatll be xkq9824",
    ],
)
def test_unpunctuated_identifiers_are_not_negated_by_unrelated_clauses(statement):
    assert grounded_lookup("whats my booking reference", [Turn("assistant", statement)]) is None


@pytest.mark.parametrize(
    "statement",
    [
        "the reference number is missing",
        "the booking reference is unknown",
        "your reference is not assigned yet",
        "im guessing your reference number is xkq9824",
        "the reference number is unconfirmed",
        "no reference number is given",
        "it could be 3kf7dkc2",
    ],
)
def test_unpunctuated_claims_without_an_assigned_reference_still_require_abstention(statement):
    assert grounded_lookup("whats my booking reference", [Turn("assistant", statement)]) is not None


def test_unpunctuated_clock_can_preserve_both_directions():
    history = [Turn("assistant", "the train leaves at 1430 and gets you to town at 1530")]
    assert grounded_lookup("when does the train arrive", history) is None
    assert grounded_lookup("what time does the train leave", history) is None
    history = [Turn("assistant", "the train departs at 1430")]
    assert grounded_lookup("when does the train arrive", history)


@pytest.mark.parametrize(
    "question",
    [
        "What is the best seat on a bus?",
        "What is the strongest password for my account?",
        "What room is the Mona Lisa in?",
        "Which room was the treaty signed in?",
        "What room did they paint the ceiling in?",
        "What time is the event in one word?",
        "When does my flight arrive just the time",
        "What time does my appointment start in two sentences?",
        "What time does the meeting start in French?",
        "What is my passcode for this exercise?",
        "What is the password for the puzzle?",
        "What time does our event in this game start?",
        "What time is my appointment just a hint",
    ],
)
def test_public_places_advice_and_explicit_format_take_precedence(question):
    assert grounded_lookup(question) is None


def test_local_subject_for_a_room_lookup_can_come_from_recent_context():
    question = "Which room is it in?"
    assert grounded_lookup(question) is None
    assert grounded_lookup(question, [Turn("user", "I would like some lunch.")]) is None
    assert grounded_lookup(question, [Turn("user", "My class is tomorrow.")])
    assert grounded_lookup(question, [Turn("user", "My class is in Room 32.")]) is None


@pytest.mark.parametrize(
    ("question", "unrelated", "related"),
    [
        ("When does flight KB321 arrive?", "Flight KB320 arrives at 7:15.", "KB 321 gets in at 7:20."),
        ("What time does train 771 depart?", "Train 770 departs at 2 pm.", "Train 771 departs at 4 pm."),
        ("When do we land on flight DD503?", "DD502 lands at noon.", "DD503 lands at midnight."),
    ],
)
def test_a_time_on_a_different_identified_route_is_not_support(question, unrelated, related):
    previous = [Turn("assistant", unrelated)]
    assert grounded_lookup(question, previous) is not None
    assert grounded_lookup(question, [*previous, Turn("user", related)]) is None
    assert grounded_lookup(question, [Turn("assistant", unrelated + " " + related)]) is None


@pytest.mark.parametrize(
    "sentence",
    [
        "no problem your reference number is QQQABC",
        "there are no tables in the main room you get a terrace table your reference number Ae59gc",
        "we had no luck with the first place so i booked the second your reference is vjpwzx",
    ],
)
def test_a_reference_can_be_all_letters_and_follow_a_negative_sentence(sentence):
    assert grounded_lookup("What's my booking reference?", [Turn("assistant", sentence)]) is None
