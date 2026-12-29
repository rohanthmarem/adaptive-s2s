from copy import deepcopy

import pytest

from scripts import run_v6_context_reply as job
from scripts import v6_context_reply_report as report


def fixtures():
    def scores(size):
        return {"script": {k: {"both": size, "free": size} for k in "abc"}}

    def gain():
        return {"delta": 0.09, "interval": [0.02, 0.35]}

    arms = {
        k: scores(2) for k in ("anchor", "speech", "timing", "random", "off", "permuted", "uniform")
    }
    effects = {k: {"primary": {"free": gain(), "both": gain()}} for k in arms}
    arms["wide"] = scores(4)
    return arms, effects


def test_material_gain_and_both_intervals_required_for_each_causal_control():
    arms, effects = fixtures()
    gate = report.gate(arms, effects)
    assert gate["passed"] and gate["larger"] and not gate["promote"]
    for k in ("free", "both"):
        for name in ("anchor", "timing", "random", "off", "permuted"):
            for field, value in (("delta", 0.04999), ("interval", [0, 0.2])):
                x = deepcopy(effects)
                x[name]["primary"][k][field] = value
                assert not report.gate(arms, x)["passed"]
        x = deepcopy(effects)
        x["speech"]["primary"][k]["interval"][0] = -0.01
        signal = report.gate(arms, x)
        assert signal["passed"] and not signal["larger"]
        y = deepcopy(arms)
        for profile in "ab":
            y["wide"]["script"][profile][k] = 2
        assert not report.gate(y, effects)["passed"]


def test_audit_requires_complete_wiring_and_every_original_tensor():
    import pytest

    row = {
        "checked_training_slots": 1000,
        "initial": 0.4,
        "final": 0.1,
        "pairs": 16,
        "steps": 16,
        "start_and_disabled_exact": True,
    }
    frozen = {"speech": "2" * 64, "decoder": "f" * 64}
    record = {
        "original": {"identical": 110, "error": 0.0},
        "wiring": row,
        "unchanged": frozen,
        "targets": [str(i) for i in range(96)],
    }
    report.audit(record)
    for invalid in (
        {"original": {"identical": 109, "error": 0}},
        {"original": {"identical": 110, "error": 1e-3}},
        {"wiring": row | {"final": 0.401}},
        {"wiring": row | {"start_and_disabled_exact": False}},
        {"targets": ["same"] * 96},
    ):
        with pytest.raises(ValueError):
            report.audit(record | invalid)


def test_no_predictions_no_test_labels(monkeypatch, tmp_path):
    monkeypatch.setattr(job, "PREDICTIONS", tmp_path / "never.json")
    monkeypatch.setattr(
        report.ps, "committed", lambda p: (_ for _ in ()).throw(FileNotFoundError(p))
    )
    monkeypatch.setattr(report.prior, "held_panel", lambda *a: pytest.fail("Exposed test labels"))
    with pytest.raises(FileNotFoundError):
        report.score()
