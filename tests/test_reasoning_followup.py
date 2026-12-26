import pytest

from inkling_duplex.reasoning_followup import plan_followup
from inkling_duplex.reasoning_lookup import lookup_reference
from inkling_duplex.reasoning_records import Column, RecordBook


@pytest.fixture
def book():
    return RecordBook(
        [Column("bus"), Column("stop"), Column("time"), Column("route")],
        [("Pine", "Hill", "4 pm", "East"), ("Sky", "Bay", "6 am", "West")],
    )


def follow(book, text, **options):
    return plan_followup(
        text, book=book, key=0, state=lookup_reference(book, 0, "Sky"), selectable=(3,), **options
    )


def test_closed_anchor_and_selection_ambiguity(book):
    assert plan_followup("What time for Sky?", book=book, key=0) is None
    assert follow(book, "route") is None
    assert follow(book, "I want the route.") is None
    assert follow(book, "What route is it?").cells == ((1, 3),)
    assert follow(book, "time").cells == ((1, 2),)
    assert follow(book, "What route is it?", alternatives=["route"]) is None


def test_nbest_must_preserve_the_semantic_request(book):
    variants = ["uh time", "could i have the the time", "and and the time"]
    assert follow(book, "What time is it?", alternatives=variants).cells == ((1, 2),)
    assert follow(book, "What time is it?", alternatives=variants, allow_disfluencies=False) is None
    assert follow(book, "Time", alternatives=["time for Pine"]) is None
    assert follow(book, "Time", alternatives=["route"]) is None
    assert follow(book, "Time", alternatives=["Time on Monday"]) is None
    assert follow(book, "Time", alternatives=["Only time"]) is None
    assert follow(book, "Time", alternatives=["don't say the time"]) is None
    assert follow(book, "Time", uncertain=True) is None
    assert follow(book, "Time", final=False) is None


def test_named_entities_arent_text_cleanup_targets():
    b = RecordBook(
        [Column("band"), Column("room")], [("The The Band", "Blue"), ("Um", "White"), ("Blue", "Black")]
    )

    def ask(text):
        return plan_followup(text, book=b, key=0, state=lookup_reference(b, 0, "Blue"))

    assert ask("Which room for The The Band?").cells == ((0, 1),)
    assert ask("Which room for Um?").cells == ((1, 1),)
    assert ask("Um room") is None
    assert ask("Which room for The?") is None
