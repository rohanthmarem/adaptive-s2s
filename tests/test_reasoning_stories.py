import pytest

from inkling_duplex.reasoning import plan_reasoning
from inkling_duplex.reasoning_semantic import analyze


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        ("Ines had 13 marbles. She lost 6 marbles. How many marbles does Ines have now?", "7 marbles"),
        (
            "Ravi has thirty tickets and then he buys another six tickets. How many tickets does he have left?",
            "36 tickets",
        ),
        (
            "Jo had 16 postcards, gave away 7 postcards and collected 12 postcards. How many postcards does Jo have now?",
            "21 postcards",
        ),
        (
            "Mila has four puzzles. Idris has eleven puzzles. How many more puzzles does Idris have than Mila?",
            "7 puzzles",
        ),
        ("Kim has 15 books and Sami has 9 books. How many fewer books does Sami have than Kim?", "6 books"),
        ("Kim has 15 books and Sami has 9 books. How many books do they have together?", "24 books"),
        ("Dan has 15 badges and Lin has 9 badges. How many badges do Lin and Dan have in all?", "24 badges"),
        ("There are 4 trays with 8 muffins each. How many muffins are there in total?", "32 muffins"),
        ("We have 5 cartons of 12 eggs. How many eggs do we have altogether?", "60 eggs"),
        (
            "The box contains 34 erasers. I remove 17 erasers. How many erasers are left in the box?",
            "17 erasers",
        ),
        (
            "I had 6 plates. I got 8 more plates and sold 3 plates. How many plates do I have now?",
            "11 plates",
        ),
    ],
)
def test_owner_and_count_nouns_are_bound_from_the_question(text, answer):
    trace = analyze(text)
    assert trace.program, trace.reason
    assert trace.conclusion.evidence.spoken() == answer
    assert plan_reasoning(text).direct_reply == f"That's {answer}."


@pytest.mark.parametrize(
    "text",
    [
        "Ines had 13 marbles. Ravi lost 6 marbles. How many marbles does Ines have now?",
        "Ines had 13 marbles. She lost 6 marbles. How many marbles did she have at first?",
        "Jo had 4 postcards. Jo gave away 6 postcards. How many postcards does Jo have left?",
        "Mila has four puzzles. Idris has eleven puzzles. How many more puzzles does Mila have than Idris?",
        "Kim has 15 books and Sami has 9 books. How many books do they have each?",
        "Kim has 15 books. Sami has 9 books. How many books do Kim and Sid have in all?",
        "Dan has 15 badges and Lin has 9 badges. How many books do Lin and Dan have in all?",
        "We have 12 trays and 6 muffins. How many muffins are there in total?",
        "The box contains 34 erasers. I remove 17 erasers. How many erasers are left in the bag?",
        "The box contains 34 erasers. I remove 17 erasers from a bag. How many erasers are left in the box?",
        "Jeff got 9 stickers and found 4 more. How many stickers did he have before?",
        "I had 8 postage stamps and I put 3 on envelopes. How many stamps do I have?",
        "There are 12 pills. I took 3 pills. How many pills should I take?",
        "I have 8 dollars. I spend 4 dollars. How many dollars would Annie have?",
        "If Ines has 8 tickets and she buys 6 tickets, how many tickets can she sell?",
    ],
)
def test_owner_or_inventory_changes_are_never_guessed(text):
    assert analyze(text).program is None
    assert plan_reasoning(text) is None


def test_alternative_owner_does_not_silently_pass_when_the_result_is_the_same():
    text = "Ines had 13 marbles. She lost 6 marbles. How many marbles does Ines have now?"
    assert plan_reasoning(text, alternatives=[text.replace("Ines", "Diana")]).action == "clarify"
    assert plan_reasoning(text, alternatives=[text.replace("13", "thirteen")]).action == "answer"
