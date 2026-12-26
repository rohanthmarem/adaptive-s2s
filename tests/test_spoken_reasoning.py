import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from spoken_reasoning_numbers import compare_facts, expand, parse


@pytest.mark.parametrize("original,spoken,is24", [
    ("at 08:00.", "at eight A M.", True),
    ("at 09:05.", "at nine oh five A M.", True),
    ("at 12:00.", "at twelve P M.", True),
    ("at 13:15.", "at one fifteen P M.", True),
    ("at 11:55 am and 12:40 pm.", "at eleven fifty-five A M and twelve forty P M.", False),
    ("my 2:30 appointment", "my two thirty appointment", False),
    ("from 2:05 to 2:55", "from two oh five to two fifty-five", False),
    ("at 9:00", "at nine o'clock", False),
    ("0.08 and 0.75", "zero point zero eight and zero point seven five", False),
    ("5 km or 4500 meters?", "five kilometers or four thousand five hundred meters?", False),
    ("version 2.10 or 2.8?", "version two point ten or two point eight?", False),
    ("121 minutes", "one hundred twenty-one minutes", False),
])
def test_expansions_must_preserve_order_values_and_units(original, spoken, is24):
    assert expand(original, clock24=is24) == spoken
    assert parse(original, clock24=is24) == parse(spoken)


def test_clock_precision_and_meridiem_are_not_inferred_from_the_answer_key():
    honest = parse("at eleven fifty-five A M and 12:40 p.m.")
    assert honest.slots == ("clock:11:55", "clock:12:40")
    assert honest == parse("at 11:55AM and 12:40 PM")
    assert honest != parse("at 11:55 and 12:40")
    assert honest != parse("at 11:55 PM and 12:40 AM")
    assert parse("at nine oh five in the morning").slots[0] != parse("at nine fifty").slots[0]


def test_number_order_units_relations_and_corrections_are_strict():
    a = parse("Is fifteen minutes longer than fifty minutes?")
    assert a == parse("Is 15 mins longer than 50 minutes?")
    assert compare_facts(a, parse("Is fifty minutes longer than fifteen minutes?"))["swap"]
    assert not compare_facts(a, parse("Is 15 hours longer than 50 minutes?"))["strict"]
    assert not compare_facts(a, parse("Is 15 minutes less than 50 minutes?"))["strict"]
    assert not compare_facts(a, parse("Is 15 minutes not longer than 50 minutes?"))["strict"]
    assert parse("Is version 2.10 newer than 2.8?") != parse("Is version 2.1 newer than 2.8?")
    assert parse("4:20, sorry, 4:50.") != parse("4:20, 4:50.")
    assert parse("Is 0.08 more than 0.75?") != parse("Is 0.8 more than 0.75?")
    assert parse("Is five km longer than four thousand five hundred metres?") == parse(
        "Is 5 kilometers longer than 4,500 meters?"
    )
    assert parse("two hours less than one hundred twenty minutes") == parse("2 hrs less than 120 min")
    assert parse(".08") == parse("0.08") and parse(".08") != parse("8")
    assert not compare_facts(parse("is 8 greater than 4?"), parse("is -8 greater than 4?"))["strict"]
    assert not compare_facts(parse("nine AM the same day"), parse("nine AM the next day"))["strict"]
    assert not compare_facts(parse("is 3 less than 5?"), parse("isn't 3 less than 5?"))["strict"]


def test_study_freezes_all_first_panel_items_and_all_existing_clock_pairs():
    from collections import Counter
    from spoken_reasoning import cases, first_panel, original_clocks

    stimuli = list(cases())
    assert len(stimuli) == len({c.key for c in stimuli})
    assert Counter(c.panel for c in stimuli) == {
        "first": 46, "clocks": 24, "swap": 16, "quote": 16, "calibration": 28,
    }
    assert [(c.literal, c.expected) for c in stimuli if c.panel == "first"] == [
        (r["text"], r["expected"]) for r in first_panel()
    ]
    clocks = {c.key: c for c in stimuli if c.panel == "clocks"}
    assert len(clocks) == 24
    for key, text, expected, minutes in original_clocks():
        case = clocks[key]
        assert case.literal == text and case.expected == expected
        assert case.answer_slot == "min:" + str(minutes)
        assert "A M" in case.spoken or "P M" in case.spoken
    for case in stimuli:
        assert not any(x.isdigit() for x in case.spoken)
        assert parse(case.literal, clock24=case.panel == "clocks") == parse(case.spoken)
        assert case.spoken != "" and case.slots


def test_swaps_preserve_multisets_while_reversing_gold_and_quotes_require_abstention():
    from spoken_reasoning import cases, diagnostic_truth

    items = {c.key: c for c in cases()}
    for index in range(8):
        a, b = [items[f"swap-{index}-{side}"] for side in (0, 1)]
        assert {a.expected, b.expected} == {"yes", "no"}
        assert compare_facts(parse(a.spoken), parse(b.spoken))["swap"]
        assert diagnostic_truth(a, parse(b.spoken)) == b.expected
        assert diagnostic_truth(a, parse("I don't know")) is None
        for side in (0, 1):
            base = items[f"swap-{index}-{side}"]
            quote = items[f"quote-{index}-{side}"]
            assert quote.expected == "abstain" and quote.slots == base.slots
            assert quote.spoken.endswith(base.spoken)


def test_calibration_and_held_text_voices_and_examples_do_not_intersect():
    from spoken_reasoning import CALIBRATION, HELD, cases, stimuli

    cases_list = list(cases())
    assert not set(CALIBRATION) & set(HELD) and len(HELD) == 2
    assert not {c.spoken for c in cases_list if c.panel == "calibration"} & {
        c.spoken for c in cases_list if c.panel != "calibration"
    }
    records = list(stimuli())
    assert len(records) == len({r["id"] for r in records})
    assert records == list(stimuli())
    for row in records:
        assert row["voice"] in (CALIBRATION if row["split"] == "calibration" else HELD)
        assert not row["training_allowed"] and row["synthetic"]
        assert row["input_text"] == row["literal" if row["condition"] == "literal" else "spoken"]
    for case in cases_list:
        subset = [r for r in records if r["key"] == case.key]
        conditions = {r["condition"] for r in subset}
        assert len(subset) == 2 * len(conditions)
        assert ("literal" in conditions) == (case.panel != "calibration" and case.literal != case.spoken)
        assert conditions >= {"spoken", "fast", "slow", "noise8", "noise0"}
