from copy import deepcopy

import pytest

from scripts import run_v6_direction as job
from scripts import v6_direction_report as report


def fixtures():
    def scores(size):
        return {"script": {k: {"both": size, "free": size} for k in "abc"}}

    def gain():
        return {"delta": 0.09, "interval": [0.02, 0.35]}

    arms = {k: scores(2) for k in job.PLAN["arms"]}
    effects = {k: {"primary": {"free": gain(), "both": gain()}} for k in arms}
    arms["wf_gated"] = scores(4)
    return arms, effects


def test_material_gain_and_both_intervals_required_for_each_causal_control():
    arms, effects = fixtures()
    gate = report.gate(arms, effects)
    assert gate["passed"] and gate["larger"] and not gate["promote"]
    for k in ("free", "both"):
        for name in ("text", "legacy", "permuted", "reverse"):
            for field, value in (("delta", 0.04999), ("interval", [0, 0.2])):
                x = deepcopy(effects)
                x[name]["primary"][k][field] = value
                assert not report.gate(arms, x)["passed"]
        x = deepcopy(effects)
        x["mv_speech"]["primary"][k]["interval"][0] = -0.01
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
