from copy import deepcopy

import pytest

from scripts import run_v6_guidance as job
from scripts import v6_guidance_report as report


def fixtures():
    def scores(size):
        return {
            "unique": {"empty": 0, "at_limit": 0},
            "script": {k: {"both": size, "free": size} for k in "abc"},
        }

    def gain():
        return {"delta": 0.09, "interval": [0.02, 0.35]}

    arms = {k: scores(2) for k in job.PLAN["arms"] + ["small"]}
    effects = {k: {"primary": {"free": gain(), "both": gain()}} for k in arms if k != "wf_gated"}
    arms["wf_gated"] = scores(4)
    return arms, effects


def test_material_gain_and_both_intervals_required_for_each_causal_control():
    arms, effects = fixtures()
    gate = report.gate(arms, effects)
    assert gate["passed"] and gate["larger"] and not gate["promote"]
    for k in ("free", "both"):
        for name in ("text", "legacy", "direction", "exchanged", "clock"):
            for field, value in (("delta", 0.04999), ("interval", [0, 0.2])):
                x = deepcopy(effects)
                x[name]["primary"][k][field] = value
                assert not report.gate(arms, x)["passed"]
        x = deepcopy(effects)
        x["small_contrast"]["primary"][k]["interval"][0] = -0.01
        signal = report.gate(arms, x)
        assert signal["passed"] and not signal["larger"]
        y = deepcopy(arms)
        for profile in "ab":
            y["wf_gated"]["script"][profile][k] = 2
        assert not report.gate(y, effects)["passed"]


def record():
    return {
        "targets": [str(i) for i in range(96)],
        "unchanged": {"speech": "0" * 64, "decoder": "1" * 64},
        "original": {"identical": 110, "error": 0.00001},
        "layout": (["linear_attention"] * 3 + ["full_attention"]) * 6,
        "arms": {k: {"rows": 110, "seconds": 1, "peak_bytes": 124} for k in job.PLAN["arms"]},
        "seconds": 20,
    }


@pytest.mark.parametrize(
    "item", ["model", "targets", "rows", "arms", "seconds", "checksum", "error", "peak", "names"]
)
def test_unchanged_parent_and_full_control_receipts_required(item):
    r = record()
    report.audit(r)
    if item == "model":
        r["layout"].reverse()
    elif item == "targets":
        r["targets"][0] = "1"
    elif item == "rows":
        r["arms"]["wf_gated"]["rows"] = 109
    elif item == "arms":
        del r["arms"]["reverse"]
    elif item == "seconds":
        r["seconds"] = 0
    elif item == "checksum":
        r["unchanged"]["decoder"] = "xyz"
    elif item == "error":
        r["original"]["error"] = 1.1e-5
    elif item == "peak":
        r["arms"]["legacy"]["peak_bytes"] = 0
    elif item == "names":
        r["arms"]["control"] = {}
    with pytest.raises(ValueError):
        report.audit(r)


@pytest.mark.parametrize(
    "name", ["guided_medium232", "permuted", "mv_wide", "reverse", "small_contrast"]
)
def test_no_scale_claim_without_every_structural_control(name):
    arms, effects = fixtures()
    effects[name]["primary"]["both"]["delta"] = 0.04
    gate = report.gate(arms, effects)
    assert gate["passed"]
    assert not gate["larger"]


@pytest.mark.parametrize("key", ["empty", "at_limit"])
def test_no_qualification_for_truncations_or_missing_responses(key):
    arms, effects = fixtures()
    arms["wf_gated"]["unique"][key] = 1
    assert not report.gate(arms, effects)["passed"]
    del arms["clock"]
    with pytest.raises(ValueError):
        report.gate(arms, effects)


def test_missing_scenarios_and_incomplete_controls_are_rejected():
    arms, effects = fixtures()
    del arms["clock"]["script"]["b"]
    with pytest.raises(ValueError):
        report.gate(arms, effects)
    arms, effects = fixtures()
    del effects["isolated"]
    with pytest.raises(ValueError):
        report.gate(arms, effects)
