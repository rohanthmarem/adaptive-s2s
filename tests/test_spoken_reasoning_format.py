import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from format_spoken_reasoning import contrast, numeric_spacing, variants
from score_spoken_reasoning import score


@pytest.mark.parametrize("joined,segment", [
    ("Is 0 .08 larger than 0 .8?", "Is 0.08 larger than 0.8?"),
    ("We start at 9 :05 a .m.", "We start at 9:05 a.m."),
    ("We start at 9 .05 P .M.", "We start at 9.05 P.M."),
    ("Is it 4 ,500 meters?", "Is it 4,500 meters?"),
    ("How about thirty -five?", "How about thirty-five?"),
])
def test_only_witnessed_numeric_spacing_can_change(joined, segment):
    assert numeric_spacing(joined, segment) == segment
    assert numeric_spacing(joined, joined) == joined
    assert numeric_spacing(joined, segment + " Please.") == joined
    assert numeric_spacing(joined, "") == joined
    assert numeric_spacing(segment, segment) == segment


@pytest.mark.parametrize("joined,segment", [
    ("12 :45", "12:54"),
    ("a .m.", "p.m."),
    ("twenty -one", "twenty-one?"),
    ("one -two", "one-two"),
    ("two -3", "two-3"),
    ("1 . 5", "1.5"),
    ("It 's three", "It's three"),
    ("Say only 4 ,5", "Say only 4,5"),
    ("0 .2 and 0 .3", "0.2 and 0.4"),
])
def test_other_transcript_differences_leave_live_words_unchanged(joined, segment):
    assert numeric_spacing(joined, segment) == joined


def test_independent_decimal_clock_and_group_separator_diagnostics():
    joined = "At 6 .05 a .m. I ran 2 ,500 meters in 11.4 minutes."
    text = "At 6.05 a.m. I ran 2,500 meters in 11.4 minutes."
    cases = variants(joined, text)
    assert cases["spacing"] == cases["segment"] == text
    assert cases["clock"] == text.replace("6.05", "6:05")
    assert cases["grouped"] == text.replace("2,500", "2500")
    assert cases["numeric"] == "At 6:05 a.m. I ran 2500 meters in 11.4 minutes."
    for text in ("At 1.62 am", "At 14.13 pm", "At 0.05", "version 2.10", "0,500 meters", "23,45 hours"):
        assert set(variants(text, text).values()) == {text}


def test_format_diagnostic_counts_a_new_wrong_answer_even_when_the_digit_edit_is_zero():
    raw = score("swap-3-0", "Is 0 .8 less than 0 .8?", condition="spoken")
    alt = score("swap-3-0", "Is 0.8 less than 0.8?", condition="spoken")
    assert contrast([raw], [alt])["new_wrong"] == 1
