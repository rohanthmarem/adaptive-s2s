from dataclasses import replace

import numpy as np
import pytest

from scripts import ears_results as report
from scripts.ears_protocol import Trial


def items():
    a = Trial("compare_delivery", 1, "style_clip", "which", ("a", "b"), ("a", "b"))
    b = replace(a, row=2, clips=("a", "c"))
    c = replace(a, row=3, clips=("x", "y"), options=("one", "two", "none"))
    return [a, b, c]


def test_uncertainty_is_paired_and_duplicates_travel_together():
    diff = np.array([1, -1, 0])
    assert report.interval(diff, [0, 0, 1], draws=1000) == [0, 0]
    assert report.interval(diff, [0, 1, 2], draws=1000) == [-1, 1]


def test_score_counts_fallback_and_mixed_option_counts():
    values = {"primary": [1, 0, 0], "baseline": [0, 0, 0], "silent": [1, 0, 2]}
    score = report.measure(items(), [1, 0, 2], values)
    assert score["chance"] == pytest.approx(4 / 9)
    assert score["n"] == 3 and score["groups"] == 2
    assert score["arms"]["primary"] == {"correct": 2, "accuracy": 2 / 3}
    assert score["primary_minus"]["baseline"]["improved"] == 1
    assert score["primary_minus"]["silent"]["lost"] == 1
    assert score["primary_minus"]["baseline"]["delta"] == pytest.approx(1 / 3)


def test_alignment_by_set_and_row_survives_input_order():
    a, b, c = items()
    d = replace(c, task="emphasis_clip", row=0)
    merged = report.combine(
        [d, b, a],
        {"focus": {"primary": [1]}, "voice": {"primary": [2, 0]}},
        ["primary"],
    )
    assert merged == {"primary": [1, 2, 0]}


def test_changed_sources_block_all_label_access(monkeypatch, tmp_path):
    import json

    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps({"parts": {}}))
    monkeypatch.setattr(report.ep, "SEAL", lock)
    monkeypatch.setattr(report.ep, "inventory", items)
    monkeypatch.setattr(
        report.ep, "verify", lambda rows, variants: ({"different": True}, {})
    )
    monkeypatch.setattr(report, "answers", lambda rows: pytest.fail("unsealed"))
    with pytest.raises(ValueError, match="lock"):
        report.run()
