from copy import deepcopy

import pytest

from scripts import run_v6_listener_reply as job
from scripts import v6_listener_reply_report as report


def fixtures():
    def scores(size):
        return {"script": {k: {"both": size, "free": size} for k in "abc"}}

    def gain():
        return {"delta": 0.09, "interval": [0.02, 0.35]}

    arms = {k: scores(2) for k in ("anchor", "converted", "timing", "random", "small")}
    effects = {k: {"primary": {"free": gain(), "both": gain()}} for k in arms}
    arms["compact"] = scores(4)
    return arms, effects


def test_gates_keep_model_scale_and_cue_quality_separate():
    arms, effects = fixtures()
    result = report.gate(arms, effects)
    assert result["passed"] and result["larger"]
    assert not result["promote"] and not result["confirmatory"]
    effects["anchor"]["primary"]["free"]["interval"] = [0, 0.2]
    result = report.gate(arms, effects)
    assert result["passed"] and not result["larger"]
    for key in ("both", "free"):
        for target in ("random", "timing", "small"):
            a, b = fixtures()
            b[target]["primary"][key]["delta"] = 0.049999
            decision = report.gate(a, b)
            assert not decision["passed"] and not decision["larger"]
            b[target]["primary"][key]["delta"] = 0.05
            assert report.gate(a, b)["passed"]
            b[target]["primary"][key]["interval"][0] = -0.001
            assert not report.gate(a, b)["passed"]


@pytest.mark.parametrize("key", ["both", "free"])
def test_two_independent_scenario_wins_on_each_outcome(key):
    arms, effects = fixtures()
    arms["compact"]["script"]["a"][key] = 2
    assert report.gate(arms, effects)["larger"]
    arms["compact"]["script"]["b"][key] = 2
    assert not report.gate(arms, effects)["passed"]


def test_adapter_matching_and_control_references():
    for name in job.PLAN["training"]:
        assert report.baseline(name) == "text_" + name
        assert report.baseline("text_" + name) == "text_" + name
    assert report.baseline("disabled") == "untuned_text"
    assert report.baseline("constant") == "text_compact"
    for invalid in ("paired", "text", "raw_", "small"):
        with pytest.raises(ValueError):
            report.baseline(invalid)


def test_trained_projection_counts_allow_only_input_width_change(monkeypatch):
    monkeypatch.setattr(report.tuned, "projections", lambda *args: True)
    hidden = report.prior.PLAN["frozen"]["projector_hidden"]
    arms = {}
    for key, width in job.PLAN["acoustic"]["widths"].items():
        n = 100 + width * hidden
        arms[key] = {"projection": n, "parameters": n + 1024, "seconds": 10, "peak_bytes": 128}
    record = {"arms": arms, "seconds": 120}
    report.projection_check(record)
    for key in ("raw", "timing", "compact"):
        for field in ("parameters", "projection"):
            corrupt = deepcopy(record)
            corrupt["arms"][key][field] += 1
            with pytest.raises(ValueError):
                report.projection_check(corrupt)
    del arms["converted"]
    with pytest.raises(ValueError):
        report.projection_check(record)


def test_no_predictions_no_test_labels(monkeypatch, tmp_path):
    monkeypatch.setattr(job, "PREDICTIONS", tmp_path / "never.json")
    monkeypatch.setattr(
        report.ps, "committed", lambda p: (_ for _ in ()).throw(FileNotFoundError(p))
    )
    monkeypatch.setattr(report.prior, "held_panel", lambda *a: pytest.fail("Exposed test labels"))
    with pytest.raises(FileNotFoundError):
        report.score()
