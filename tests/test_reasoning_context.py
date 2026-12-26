from datetime import datetime, timedelta
from itertools import product

import pytest

from inkling_duplex.reasoning import plan_reasoning


@pytest.mark.parametrize(
    ("text", "decision", "fact"),
    [
        ("We set off at 10:48. The journey takes 32 minutes. Will we arrive by 11:20?", "Yes", "11:20"),
        ("We leave at noon. The walk takes 12 minutes. Do we get there before 12:12 pm?", "No", "12:12"),
        ("My lecture starts at 09:40 and runs for 80 minutes. Will it end before 11:05?", "Yes", "11:00"),
        ("If I start at 2:12 pm and work for 55 minutes, will I finish by 3 pm?", "No", "3:07"),
        ("Can we fit a half hour workout between 7:45 am and 8:15 am?", "Yes", "30 minutes"),
        ("Can I fit a 25-minute break from 17:10 to 17:31?", "No", "21 minutes"),
        ("Does a 90 minute session fit between 13:15 and 14:46?", "Yes", "91 minutes"),
        ("I have a doctor's appointment from 15:05 to 16:03. Is that over an hour?", "No", "58 minutes"),
        (
            "Our rehearsal runs from nine oh five AM to ten AM. Is it shorter than an hour?",
            "Yes",
            "55 minutes",
        ),
        ("It's 6:15 pm now. My shift begins at 7:00 pm. Do I have more than 45 minutes?", "No", "45 minutes"),
        (
            "The train departs at four forty. It's four ten now. Is that at least thirty minutes?",
            "Yes",
            "30 minutes",
        ),
        (
            "My ride comes at 7:45 in the morning. It's 7:15 in the morning now. Is that under half an hour?",
            "No",
            "30 minutes",
        ),
        (
            "My first class ends at 11:55 AM and the next one starts at 12:20 PM. Is there at least 25 minutes in between?",
            "Yes",
            "25 minutes",
        ),
        ("I have $19. If I spend $5 and then $8, will I have more than six dollars left?", "No", "6 dollars"),
        (
            "I've got 3 liters and use 250 ml and then 500 ml. Will I have at least 2 liters left?",
            "Yes",
            "2250 milliliters",
        ),
        ("There are 22 chairs left. We need 22. Do we have enough?", "Yes", "22 chairs"),
        ("I have 9 pencils and need 12 pencils. Do I have enough?", "No", "9 pencils"),
        ("Can two trays holding 15 each fit all thirty one cookies?", "No", "30"),
        ("Can five tables seating eight people each hold 40 guests?", "Yes", "40"),
        ("Is three packs of eight bottles each enough for 23 bottles?", "Yes", "24 bottles"),
        ("Could you tell me if 90 divided by ten is under ten?", "Yes", "9"),
        ("Is twice forty-five minutes longer than an hour and a half?", "No", "90 minutes"),
    ],
)
def test_spoken_constraints_bind_each_quantity_to_its_role(text, decision, fact):
    plan = plan_reasoning(text)
    assert plan is not None and plan.action == "answer"
    assert plan.direct_reply.startswith(decision + ",")
    assert fact in plan.direct_reply
    only = plan_reasoning(text + " Just yes or no.")
    assert only is not None and only.direct_reply == decision + "."


@pytest.mark.parametrize(
    "text",
    [
        "I leave at 5 pm. The drive usually takes 15 minutes. Will I make it by 5:20 pm?",
        "We leave at 11 am and the drive takes at least 35 minutes. Will we arrive before 11:45 am?",
        "The test begins at 9:00. Will I finish by 9:50?",
        "I leave at 18:00. The drive takes 20 minutes. Can I park before 18:25?",
        "Can I fit a run between 17:40 and 18:05?",
        "Can you fit a 10 minute meeting in my calendar between 7:05 and 7:15?",
        "My shift ends at 10:45. Can I make my 11:30 flight?",
        "There are 5 tickets. I need 4 seats. Do I have enough?",
        "There are 7 books and 5 tickets. We need 8. Do we have enough?",
        "I have 25 dollars. I need 10. Do I have enough for tax and fees?",
        "I have 15 dollars. If I spend $10 or $9, will I have at least $5 left?",
        "Can three boxes holding at most 6 each fit 18 mugs?",
        "Can 2 boxes holding 5 books each fit 7 shirts?",
        "Can two tables seating 8 people each hold 15 boxes?",
        "My bus goes at 7:40. It's 7:20 now but the schedule changed. Do I have at least 10 minutes?",
        "I have a call from 10:30 until 11:00, unless they cancel. Is it more than 15 minutes?",
        "Can you tell me if 15 is greater than 2? Answer only in German.",
        "If I leave at 2:00 and the drive takes 30 or 40 minutes will I arrive by 2:50?",
        "I have 30 minutes, is it safe to drive there now?",
    ],
)
def test_constraints_do_not_license_invented_context_actions_or_reassurance(text):
    assert plan_reasoning(text) is None


@pytest.mark.parametrize(
    ("text", "reply"),
    [
        ("Are five sessions of twelve minutes each shorter than one hour in total?", "No, that's 1 hour."),
        ("Is 14 squared more than 200?", "No, that's 196."),
        ("How much is 3.5 squared?", "That's 12.25."),
        ("Is 2.1 kg enough to cover 2100 grams?", "Yes, that's 2100 grams."),
        ("Is the gap between 08:12 and 08:30 exactly eighteen minutes?", "Yes, that's 18 minutes."),
        ("Is there a gap of over half an hour between 14:15 and 14:45?", "No, that's 30 minutes."),
        (
            "The class ends at 18:20. The movie starts at 18:45. Is there a break of at least twenty minutes?",
            "Yes, the gap is 25 minutes.",
        ),
        ("I have four bags of flour at 300 g each. Is that less than a kilogram?", "No, that's 1200 grams."),
        ("Do three bundles of nine pens give us enough for 28 pens?", "No, that's 27 pens."),
        (
            "Can I split 60 cards evenly among five friends so each friend gets at least 12?",
            "Yes, that's 12 cards.",
        ),
        (
            "If we share 35 apples equally between seven kids, does each kid get over five apples?",
            "No, that's 5 apples.",
        ),
        ("We have 16 seats and need 15. Will we have enough?", "Yes, that's 16 seats."),
        (
            "I have 21 tickets and sell 4 tickets. Will I have more than 16 tickets left?",
            "Yes, that's 17 tickets.",
        ),
        ("If I have 30 books and give away six books, how many books do I have left?", "That's 24 books."),
    ],
)
def test_grouping_and_repetition_conserve_units(text, reply):
    assert plan_reasoning(text).direct_reply == reply


@pytest.mark.parametrize(
    "text",
    [
        "I have a book and need 2 books. Do we have enough?",
        "Is five meters squared larger than 25 meters?",
        "Can we split nine tickets equally among four friends so each friend gets at least two?",
        "Can I split ten bottles evenly between five friends so each guest gets two?",
        "Can I share thirty cards between five friends so each friend gets at least four?",
        "If we split 12 apples equally among three kids, does each kid get over two mugs?",
        "Do two bundles of ten pens give us enough for 15 pencils?",
        "Are three shifts of 8 hours each less than 26 hours with another hour of overtime?",
        "I have four bags of flour at 300 dollars each. Is that over 900 grams?",
        "It is 6:00. My lecture is at 7:00. Could I make it to campus in under an hour?",
        "I have 20 pens and give away four pencils. How many pens do I have left?",
        "I have 20 pens and give away four pens. How many pencils do I have left?",
        "How much is 7 squared plus 3?",
    ],
)
def test_repetition_rejects_unstated_or_mismatched_conditions(text):
    assert plan_reasoning(text) is None


def test_deadlines_keep_strict_and_inclusive_boundaries_separate():
    for hour, duration, delta in product((6, 11, 16, 20), (4, 19, 60, 142), (-1, 0, 1)):
        start = datetime(2026, 5, 3, hour, 52)
        end = start + timedelta(minutes=duration)
        target = end + timedelta(minutes=delta)
        for relation, meets in (
            ("before", end < target),
            ("by", end <= target),
            ("at", end == target),
            ("after", end > target),
        ):
            text = (
                f"We leave at {start:%H:%M}. The trip takes {duration} minutes. "
                f"Will we arrive {relation} {target:%H:%M}?"
            )
            reply = plan_reasoning(text).direct_reply
            assert reply.startswith("Yes," if meets else "No,")
            assert end.strftime("%I:%M").lstrip("0") in reply


def test_amounts_are_checked_individually_even_when_totals_match():
    text = "I have $36. If I spend $4 and then $7, will I have more than $21 left?"
    alt = text.replace("$4 and then $7", "$6 and then $5")
    assert plan_reasoning(text, alternatives=[alt]).action == "clarify"
    assert plan_reasoning(text, alternatives=[text.replace("$7", "seven dollars")]).action == "answer"
    assert plan_reasoning(text, alternatives=[text.replace("$7", "7 grams")]) is None
    text = "Can seven boxes holding 8 books each fit 55 books?"
    assert plan_reasoning(text, alternatives=[text.replace("books", "cans")]).action == "clarify"
    assert plan_reasoning(text, alternatives=[text.replace("books", "cans", 1)]) is None


def test_group_boundaries_preserve_both_counts_and_their_units():
    for rows, size, delta in product((1, 2, 7, 18), (1, 5, 42), (-1, 0, 1)):
        count = rows * size + delta
        text = f"Can {rows} boxes holding {size} cards each fit {count} cards?"
        assert plan_reasoning(text).direct_reply.startswith("Yes," if delta <= 0 else "No,")
        assert plan_reasoning(text.replace("cards", "cans", 1)) is None
        assert plan_reasoning(text.replace("holding", "usually holding")) is None
