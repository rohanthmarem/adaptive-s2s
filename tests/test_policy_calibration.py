import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from calibrate_policy_check import calibrate, crossfit, matched_swaps


def row(speaker, text="okay"):
    return {"speaker": speaker, "text": text, "voice": {"rise": 1}}


def test_all_eligible_wrong_assignments_sum_to_one_per_recipient():
    rows = [row("a"), row("b"), row("a"), row("a"), row("b"), row("b", "two words"), row("a", "hold on")]
    active, i, j, w = matched_swaps(rows)
    assert sorted(active) == list(range(5)) and len(i) == 8
    assert (i != j).all()
    for target in active:
        assert sum(w[i == target]) == pytest.approx(1)
        assert all(rows[k]["speaker"] == rows[target]["speaker"] for k in j[i == target])


def test_balancing_nats_reduces_worst_regret_without_seeing_external_speakers():
    rows = [row("a") for _ in range(20)]
    y = np.tile([0, 1], 10)
    z = calibrate(rows, y, np.zeros(20), (2 * y - 1) * 2.0, 1.0)
    assert 0 < z["strength"] < 1
    r = z["regret"]
    assert r["balanced"]["maximum_excess"] < min(r[k]["maximum_excess"] for k in ["text", "original"])
    excess = np.array(r["balanced"]["log_loss"]) - z["optimal_log_loss"]
    assert excess[0] == pytest.approx(excess[1], abs=1e-6)
    with pytest.raises(ValueError, match="only train"):
        crossfit([{"split": "test"}], {})


def test_frozen_reweighting_preserves_everything_except_voice_strength(tmp_path):
    import json
    from dataclasses import replace

    from calibrate_policy_check import export

    from inkling_duplex.policy_check import CheckPlanner

    folder = ROOT / "experiments/policy"
    original = folder / "check.json"
    calibration = json.loads((folder / "check_calibration.json").read_text())
    out = tmp_path / "balanced.json"
    export(original, calibration, out)
    before = CheckPlanner.from_file(original)
    after = CheckPlanner.from_file(out)
    assert 0 < after.strength < before.strength
    assert after == replace(before, strength=calibration["strength"])
    for text in ["okay", "yes really", "is this so", "hold on", "what's the time"]:
        assert before.plan(text) == after.plan(text)
    with pytest.raises(ValueError, match="unchanged"):
        export(original, calibration, original)
    with pytest.raises(ValueError, match="unchanged"):
        export(out, calibration, tmp_path / "other.json")


def test_natural_speech_uses_timed_lexical_spans_without_terminators_or_speaker_labels():
    from xml.etree.ElementTree import Element

    from benchmark_policy_check_transfer import ID, sentences

    def item(text, i, start=0, end=0, mark=False):
        e = Element("w", {ID: i, "starttime": str(start), "endtime": str(end)})
        e.text = text
        if mark:
            e.set("punc", "true")
        return e

    first = [item("It", "w1", 0.02, 0.18), item(",", "c", mark=True), item("does", "w2", 0.2, 0.47)]
    for marker, target in ((".", 0), ("?", 1)):
        assert list(sentences(first + [item(marker, "end", mark=True)], {})) == [
            ("end", 0.02, 0.47, "it does", target)
        ]
    gap = [item("anything", "w3", 2.0, 2.5), item("?", "end", mark=True)]
    assert not list(sentences(first + gap, {}))
    assert not list(sentences(first, {}))
    fixes = [item("later", "broken", 0.2, 19), item(".", "end", mark=True)]
    assert list(sentences(fixes, {"broken": 0.7})) == [("end", 0.2, 0.7, "later", 0)]
