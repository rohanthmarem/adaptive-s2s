import json
import sys
from itertools import product
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from policy_spoken_selective.ceiling.__main__ import LEVELS, allowance, ceiling


def test_acoustic_allowance_ignores_question_shape():
    for text in ("Okay.", "Who founded Rome?", "Is the terminal north of this point?"):
        examples = {
            "evidence=missing": "strict",
            "w1 terminal=flat length=usual rate=stable evidence=good": "strict",
            "evidence=noisy": "weak",
            "evidence=overlap": "weak",
            "w1 terminal=fall length=long rate=slower evidence=good": "delivery",
            "w1 tone=neutral evidence=good ; w1 tone=happy evidence=good": "affect",
            "w1 terminal=rise evidence=good": "unrestricted",
            "w1 tone=angry appeal=high evidence=good": "unrestricted",
        }
        for tags, expected in examples.items():
            assert allowance(text, json.dumps(text) + " " + tags) == expected
        with pytest.raises(ValueError):
            allowance(text, '"Something else" evidence=missing')


def test_possible_outcomes_agree_with_exhaustive_independent_switches():
    examples = [
        ("strict", False, True), ("weak", True, False), ("delivery", True, True),
        ("affect", False, True), ("unrestricted", True, False),
    ]
    for count, level in enumerate(LEVELS, 1):
        values = []
        for choices in product((False, True), repeat=count):
            flags = choices + (False,) * (len(examples) - count)
            values.append(sum(b if flag else a for (_, a, b), flag in zip(examples, flags, strict=True)))
        result = ceiling(examples, level)
        assert result["eligible"] == count
        assert result["upper_bound"] == max(values)
        assert result["lower_bound"] == min(values)
        assert result["always_plain_if_allowed"] == values[-1]
