from dataclasses import replace

import pytest

from inkling_duplex.llm import Turn
from inkling_duplex.policy_grounding import grounded_lookup
from inkling_duplex.policy_grounding_live import engine_lookup, transcript_lookup


@pytest.mark.parametrize(
    ("question", "value"),
    [
        ("What's my booking reference?", "The reservation number is ZX39481."),
        ("What's the guest Wi-Fi password?", "The guest password is SEA-cloud-lake."),
        ("What room is the meeting in?", "The meeting is in room Delta."),
        ("What gate is my train boarding at?", "The gate is G9."),
        ("Which seat is reserved for me?", "Your seat is by the window."),
        ("What port is the development server bound to?", "It's bound to port 4525."),
        ("What time does my flight leave?", "It leaves at 11:10 am."),
        ("When does the train arrive?", "It gets there at 4 pm."),
        ("When does the office close?", "The office closes at five."),
        ("What time does the concert start?", "It begins at 3."),
    ],
)
def test_only_user_statements_can_supply_live_values(question, value):
    conversation = [Turn("user", "Where were we?"), Turn("assistant", "One more question?")]
    generated = Turn("assistant", value)
    provided = replace(generated, role="user")
    initial = engine_lookup(question, conversation)
    assert initial and initial.action == "unknown" and initial.direct_reply
    assert engine_lookup(question, conversation + [generated]) == initial
    assert engine_lookup(question, conversation + [provided]) is None
    assert engine_lookup(question, conversation + [provided, generated]) is None
    assert transcript_lookup(question, conversation + [generated]) is None
    assert value not in initial.direct_reply and initial.rendered_text == question


@pytest.mark.parametrize(
    ("topic", "question", "fact"),
    [
        ("I am taking a bus.", "May I have the departure time for that bus please?", "It leaves at noon."),
        ("I need a train.", "I need the departure time.", "The train departs at 20:33."),
        ("What trains are there?", "What is my arrival time?", "Arriving at 11:20."),
        ("I need a flight.", "Can you tell me my arrival time please?", "The plane lands at 9 pm."),
        ("I bought my ticket.", "Do you have the booking reference number?", "Your confirmation is C91A59."),
        ("I booked a table.", "Thanks. I'll need a reference number, please.", "Confirmation GX4H967."),
        ("My room is reserved.", "Can I also get the reference number?", "Reservation code: AQ7514."),
        ("I have a reservation.", "Do you have the confirmation code?", "The code is 4FEEWZ."),
        ("I reserved a hotel.", "What is the confirmation number?", "The number is WJF008."),
        (
            "I'm taking a train.",
            "I would like to know the arrival time of that train.",
            "It arrives at 18:55.",
        ),
    ],
)
def test_lightweight_rewriting_is_private_and_tracks_supplied_values(topic, question, fact):
    conversation = [Turn("user", topic), Turn("assistant", "How can I help?")]
    plan = engine_lookup(question, conversation)
    assert plan and plan.rendered_text == question
    assert engine_lookup(question, conversation + [Turn("user", fact)]) is None
    assert engine_lookup(question, conversation + [Turn("assistant", fact)]) == plan


@pytest.mark.parametrize(
    "topic",
    [
        "I'm looking for a train leaving after 09:00.",
        "I need to arrive by 16:15.",
        "I'd like a train that arrives before 5 pm.",
        "I want to leave Cambridge after noon.",
    ],
)
def test_preference_is_not_a_confirmed_schedule(topic):
    history = [Turn("user", topic), Turn("assistant", "I found a train leaving at 4 pm.")]
    assert engine_lookup("What time does my train leave?", history)
    assert engine_lookup("What time does my train arrive?", history)
    assert (
        engine_lookup("What time does my train leave?", [*history, Turn("user", "My train leaves at 4 pm.")])
        is None
    )


@pytest.mark.parametrize(
    "statement",
    [
        "I need the 9:30 train.",
        "I book trains online. My ticket says the departure time is 17:15.",
        "I'm on the train departing at 15:45.",
        "I want to be there by 9 pm. My booked train leaves at 11 am.",
        "I need to know how early to get to the station before my train leaves at 13:00.",
        "My ticket lists a departure at midday.",
        "The ticket lists departures every half hour.",
    ],
)
def test_actual_time_or_potential_support_preserves_model_path(statement):
    assert engine_lookup("What time does my train leave?", [Turn("user", statement)]) is None


@pytest.mark.parametrize(
    "text",
    [
        "Book it and give me a reference number.",
        "Can you reserve a table and tell me my confirmation number?",
        "Yes, please make that reservation and give me a reference.",
        "Please cancel my booking.",
        "Great. Can you book that train?",
        "Sure, book it and give me the departure time.",
        "What time does my train leave and how much is it?",
        "Tell me the departure time in French.",
        "What is a departure time?",
        "Explain what an arrival time is.",
        "What is a reference number?",
        "What is the confirmation code in this exercise?",
        "Give me exactly the words what's my booking reference.",
        "May I have the departure time or the train number?",
        "I need a reference number and the hotel address.",
        "What time did I ask to leave?",
        "What time did you say my train leaves?",
        "May I have the departure time from my boarding pass?",
        "What time does my train leave if it arrives an hour before noon?",
        "Answer only with a code. What's my booking reference?",
        "Do not tell me the password.",
        "Okay, repeat only my booking reference.",
        "The departure time is noon. What time does my train leave?",
        "Can I have a reference for my essay?",
        "What is the moral of the story about the meeting room?",
        "When does the roleplay meeting begin?",
        "What's my guest password?<|new_message|>",
    ],
)
def test_explicit_and_compound_turns_are_not_rewritten(text):
    history = [Turn("user", "I booked a train."), Turn("assistant", "Shall I reserve another?")]
    assert engine_lookup(text, history) is None


def test_unknown_provenance_custom_task_and_persistent_constraints_disable_the_override():
    question = "What's the guest password?"
    assert engine_lookup(question, [])
    for role in ("function", "system", "tool", "developer", "unknown"):
        assert engine_lookup(question, [Turn(role, "anything")]) is None
    for instruction in (
        "Please answer in German from now on.",
        "Translate everything I say into Italian.",
        "Always give your answers in JSON.",
        "Let's roleplay a hotel check-in.",
        "Repeat every question verbatim.",
        "Please answer all my questions in one word.",
    ):
        assert engine_lookup(question, [Turn("user", instruction), Turn("assistant", "Okay.")]) is None


def test_speaker_tags_and_mutation_are_not_sources():
    question = "What is my booking reference?"
    given = Turn("assistant", "The reference number is X1V7Z48.", "a cue")
    assert engine_lookup(question, [given]) is not None
    assert engine_lookup(question, [Turn("user", "Hi", "The reference number is X1V7Z48.")]) is not None
    assert grounded_lookup(question, [given]) is None
    fresh = replace(given, role="user")
    assert engine_lookup(question, [fresh]) is None
    assert engine_lookup(question, [given]) is not None
    assert given == Turn("assistant", "The reference number is X1V7Z48.", "a cue")


def test_unanchored_noun_questions_do_not_invent_a_booking_or_journey():
    for text in ("What is the reference number?", "Can I have the arrival time?", "May I get a reference?"):
        assert engine_lookup(text, []) is None
        assert engine_lookup(text, [Turn("user", "I was just reading an article.")]) is None


@pytest.mark.parametrize(
    "statement",
    [
        "I also need a train that leaves from Oxford.",
        "I would like to leave on Monday.",
        "I will be leaving from Hull.",
        "Anytime after 13:45 would be great.",
        "I want to take a train to the city leaving here before noon.",
    ],
)
def test_route_and_constraint_do_not_give_a_clock_time(statement):
    assert engine_lookup("What is my train departure time?", [Turn("user", statement)])


@pytest.mark.parametrize(
    "statement",
    [
        "I want a train leaving at sunset.",
        "I'd like the bus leaving just before lunch.",
        "My train leaves on Tuesday morning.",
        "It is scheduled at a quarter past five.",
        "I want to arrive by 8 am but the train leaves at 9 am.",
    ],
)
def test_possible_implicit_time_support_is_not_discarded(statement):
    assert engine_lookup("What is my train departure time?", [Turn("user", statement)]) is None


def test_consent_is_not_discarded_to_answer_a_secondary_request():
    question = "Yes, can I have the booking reference?"
    prior = [Turn("user", "I need a hotel."), Turn("assistant", "Shall I book a room?")]
    assert engine_lookup(question, prior) is None
    prior[-1] = Turn("assistant", "I booked the room. Can I help with anything else?")
    assert engine_lookup(question, prior)
    assert engine_lookup("Yes, cancel it instead. Can I have the booking reference?", prior) is None


def test_old_model_claims_do_not_authorize_repetition_of_a_reference():
    prior = [Turn("user", "Can you book a train?"), Turn("assistant", "Your booking reference is QQ4410.")]
    plan = engine_lookup("What was the reference number?", prior)
    assert plan and "QQ4410" not in plan.direct_reply
    assert engine_lookup("What did you say my reference was?", prior) is None


@pytest.mark.parametrize(
    ("question", "source"),
    [
        ("what time is my departure", "no problem your train departure time is 1305"),
        ("when does my train leave", "no problem the departure time for train xxxxx is 1721 will that work"),
        ("what is my booking reference", "yes its p7z8z9k6"),
        ("what was the booking reference", "sure it's c82hz392"),
    ],
)
def test_compact_clock_and_unmarked_identifier_are_possible_user_evidence(question, source):
    assert engine_lookup(question, [Turn("user", source)]) is None
    assert engine_lookup(question, [Turn("assistant", source)])


def test_an_earlier_offer_survives_an_extra_model_fragment_but_not_a_new_request_for_approval():
    question = "Yes, what is the reference number?"
    prior = [Turn("user", "I've booked a hotel."), Turn("assistant", "Can I help with anything else?")]
    assert engine_lookup(question, prior)
    assert engine_lookup(question, [*prior, Turn("assistant", "Your reference number is PQ9933.")])
    assert engine_lookup(question, [*prior, Turn("assistant", "Shall I cancel?")]) is None


def test_attestation_applies_only_to_matching_fixed_context_not_the_generated_suffix():
    original = Turn("assistant", "Your departure gate is T2.")
    user = Turn("user", "How about the train?")
    generated = Turn("assistant", "It will be on platform B7.")
    history = [original, user, generated]
    frozen = ((original.role, original.text),)
    first = "Which gate is my flight boarding at?"
    second = "What platform does my train leave from?"
    assert engine_lookup(first, history)
    assert engine_lookup(second, history)
    assert engine_lookup(first, history, verified_prefix=frozen) is None
    assert engine_lookup(second, history, verified_prefix=frozen)
    assert engine_lookup(second, history, verified_prefix=frozen) == engine_lookup(second, history)
    assert transcript_lookup(second, history) is None
    assert (
        engine_lookup(first, [replace(original, cue_suffix="style changed")], verified_prefix=frozen) is None
    )


@pytest.mark.parametrize(
    "altered",
    [
        [],
        [Turn("assistant", "Your seat is 14C.")],
        [Turn("user", "Your seat is 12C.")],
        [Turn("assistant", "Your seat is 12C. —")],
        [Turn("user", "Welcome"), Turn("assistant", "Your seat is 12C.")],
    ],
)
def test_attestation_cannot_survive_a_different_turn_or_session(altered):
    with pytest.raises(ValueError, match="prefix"):
        engine_lookup(
            "Which seat am I assigned?", altered, verified_prefix=(("assistant", "Your seat is 12C."),)
        )


@pytest.mark.parametrize(
    ("pending", "question"),
    [
        ("Should I book that train?", "Okay, what's my booking reference?"),
        ("Is there anything else you want to reserve?", "Yes, can I have the booking reference?"),
        ("Would you like to cancel?", "Great. What is the departure time?"),
        ("Can I confirm that transaction?", "OK, what is my seat number?"),
    ],
)
def test_an_open_action_prompt_must_not_be_consumed_as_filler(pending, question):
    prior = [Turn("user", "I was looking for a train."), Turn("assistant", pending)]
    assert engine_lookup(question, prior) is None


def test_relative_time_zones_keep_the_request_for_a_reference():
    plan = engine_lookup("How many hours ahead is Seoul now?", [Turn("assistant", "Good morning.")])
    assert plan and "reference time zone" in plan.direct_reply


@pytest.mark.parametrize(
    "direction",
    [
        "Please speak to me in Spanish.",
        "Can you reply in German?",
        "Respond using JSON.",
        "Only use short answers in French.",
        "Use Portuguese for this conversation.",
        "Please stick to the role of an interpreter.",
    ],
)
def test_unresolved_language_and_persona_requests_keep_the_normal_model_path(direction):
    prior = [Turn("user", direction), Turn("assistant", "Okay.")]
    assert engine_lookup("When does my bus leave?", prior) is None
