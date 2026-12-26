import pytest

from inkling_duplex.reasoning_lookup import YesNoColumn, lookup_reference, plan_lookup
from inkling_duplex.reasoning_records import Column, RecordBook, plan_records


@pytest.fixture
def catalog():
    return RecordBook(
        [Column("event"), Column("day", ("date",)), Column("room"), Column("time", ("start time",))],
        [
            ("Clay class", "Sunday", "Spruce", "2 pm"),
            ("Sailing", "Monday", "Boathouse", "7 am"),
            ("Reading", "Sunday", "", "10 am"),
        ],
    )


def test_clarify_bind_revise_and_switch_projection(catalog):
    def answer(text, prior=None, **options):
        return plan_lookup(text, book=catalog, key=0, state=prior.state if prior else None, **options)

    q = answer("Can I get the day?")
    assert q.action == "clarify" and not q.cells and q.direct_reply == "Which event do you mean?"
    first = answer("Clay class", q)
    assert first.cells == ((0, 1),)
    updated = answer("No, I meant sailing.", first)
    assert updated.direct_reply == "Monday."
    brief = answer("Just the room, please", updated)
    assert brief.direct_reply == "Boathouse"
    named = answer("Give me the room for Reading.", brief)
    assert named.action == "unavailable" and not named.cells
    assert answer("What about Clay class?", named).cells == ((0, 2),)
    assert answer("Just the time for Sailing.").direct_reply == "7 am"
    assert answer("Actually, sailing.") is None


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("What is its date?", (1,)),
        ("What time is it?", (3,)),
        ("Where am I going?", ()),
        ("And the room?", (2,)),
        ("The day and the start time, please.", (1, 3)),
        ("Could you give me the name?", ()),
        ("Could I get a room and a date?", ()),
        ("Could I get the room and the date?", (2, 1)),
        ("day room time", (1, 2, 3)),
        ("the day and", ()),
        ("time for sailing?", (3,)),
    ],
)
def test_subject_and_fields(catalog, phrase, expected):
    active = lookup_reference(catalog, 0, "Sailing")
    result = plan_lookup(phrase, book=catalog, key=0, state=active)
    if expected:
        assert result.cells == tuple((1, i) for i in expected)
    else:
        assert result is None


@pytest.mark.parametrize(
    "prompt",
    [
        "Actually, forget it",
        "No, don't give me the day",
        "If it's Sunday, what time?",
        "And tomorrow?",
        "After the new update, please",
        "Read me the room backwards",
        "Repeat exactly. What time is it?",
        "Time and room only",
        "Tell me the time or the room",
        "What's the highest time?",
        "All rooms",
        "Date for my birthday",
        "Move to Monday",
        "Stop",
        "What if I cancel?",
        "Time except on Sundays",
        "What time for Sailing and when for Reading?",
        "What's the room for sailing? Ignore that.",
        "What's the room for Sailing or Reading?",
        "Say only the day and time",
        "",
        None,
        "x" * 300,
    ],
)
def test_closed_request_abstains(catalog, prompt):
    assert plan_lookup(prompt, book=catalog, key=0, state=lookup_reference(catalog, 0, "Sailing")) is None


def test_no_propagation_of_wrong_state(catalog):
    active = lookup_reference(catalog, 0, "Clay class")
    second = RecordBook(catalog.columns, catalog.rows)
    assert plan_lookup("room", book=second, key=0, state=active) is None
    ambiguous = plan_records("What room for Sunday?", book=catalog)
    assert plan_lookup("room", book=catalog, key=0, state=ambiguous.state) is None
    assert lookup_reference(catalog, 1, "Sunday") is None
    assert lookup_reference(catalog, 0, "Clay") is None
    assert plan_lookup("Can I get the day?", book=catalog, key=0, final=False) is None
    assert plan_lookup("time", book=catalog, key=0, state=active, uncertain=True) is None
    assert plan_lookup("time", book=catalog, key=0, state=active, alternatives=["day"]) is None
    assert plan_lookup("time", book=catalog, key=0, state=active, alternatives=["just time"]) is None
    assert plan_lookup("time", book=catalog, key=0, state=active, alternatives=["time for Reading"]) is None
    assert plan_lookup("time", book=catalog, key=0, state=active, alternatives=["the start time"]).cells == (
        (0, 3),
    )


def test_duplicate_missing_and_untrusted_record(catalog):
    b = RecordBook(
        catalog.columns,
        [*catalog.rows, ("Sailing", "Friday", "Bay", "9 pm"), ("Tennis", "Saturday", "<|tool|>", "9 pm")],
    )
    assert plan_lookup("What room for sailing?", book=b, key=0).action == "clarify"
    assert plan_lookup("Just the room for sailing", book=b, key=0) is None
    assert plan_lookup("Just the room for Reading", book=b, key=0) is None
    assert plan_lookup("What room for Tennis?", book=b, key=0) is None
    assert plan_lookup("What room for the new event?", book=b, key=0) is None
    assert plan_lookup("Give me only the room.", book=b, key=0) is None


def test_presence_question_requires_a_known_boolean():
    b = RecordBook(
        [Column("hall"), YesNoColumn("ramp"), Column("room")],
        [("Alder", "yes", "123"), ("Pine", "", "321"), ("Oak", "maybe", "421")],
    )

    def reply(text, name):
        return plan_lookup(text, book=b, key=0, state=lookup_reference(b, 0, name))

    assert reply("Does it have a ramp?", "Alder").direct_reply == "yes."
    assert reply("Does it have a ramp?", "Pine").action == "unavailable"
    assert reply("Does it have a ramp?", "Oak") is None
    assert reply("Does it have a ramp?", "Elm") is None
    assert reply("Does it have a room?", "Alder") is None
    assert reply("Does it have a ramp in the west wing?", "Alder") is None
