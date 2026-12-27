import copy
import json
from pathlib import Path

import pytest

from scripts import v6_replay_charts as view


def fixed_document():
    valid = {"n": 72, "p50": 1.3, "p95": 2.7, "mean": 1.47}
    all_rows = dict(valid, n=75)
    stats = {
        "n": 75,
        "input_wer": 0.1,
        "spoken_wer": 0.2,
        "input_exact": 50,
        "valid": 72,
        "complete": 70,
        "attempt_wrong": 30,
        "abstention": 20,
        "multiple": 2,
        "leak": 1,
        "single": 72,
        "barge": 1,
        "error": 1,
        "asr_first_hit": 12,
        "speech": 74,
        "both_first_hit": 9,
        "played_first_hit": 17,
        "played_anywhere": 20,
        "pcm_delay_last_vad_s": valid,
        "capped_pcm_s": all_rows,
        "cpu_seconds": valid,
        "wall_seconds": valid,
        "audio_after_endpoint_s": valid,
    }
    totals = {k: copy.deepcopy(stats) for k in view.CALLS}
    totals["literal_stream"]["played_first_hit"] = 18
    comparison = {
        "candidate": "literal_stream",
        "baseline": "batch",
        "audio": {"all_n": 75, "capped_ci95": [-0.1, 0.15], "capped_mean_difference_s": 0.0},
    }
    for measure in ("played_first_hit", "both_first_hit", "asr_first_hit", "valid"):
        difference = int(measure == "played_first_hit")
        comparison[measure] = {
            "questions": 25,
            "utterances": 75,
            "delta": difference / 75,
            "gained": 1 + difference,
            "lost": 1,
            "ci95": [-0.02, 0.04],
        }
    return {
        "inventory": {"trials": 375, "arms": 5, "recordings": 75, "questions": 25, "readers": 13},
        "totals": totals,
        "primary": comparison,
        "by_region": {
            k: {
                method: {
                    "n": 25,
                    "played_first_hit": values["played_first_hit"] - 12 if k == "usa" else 6,
                }
                for method, values in totals.items()
            }
            for k in view.REGIONS
        },
    }


def test_answer_chart_preserves_every_failed_turn_and_uses_only_primary_interval():
    panels = {x["id"]: x for x in view.call_panels(fixed_document())}
    main = panels["call_answer"]
    assert main["baseline"] == "batch" and len(main["rows"]) == 5
    rows = {x["id"]: x for x in main["rows"]}
    assert rows["literal_stream"]["values"][0] == pytest.approx(18 / 75)
    assert rows["batch"]["values"][0] == pytest.approx(17 / 75)
    assert rows["literal_stream"]["paired"][0] == [-0.02, 0.04]
    assert not rows["literal_stream"]["control"]
    assert panels["call_delay"]["rows"][0]["paired"] == [[-0.1, 0.15], None, None, None]
    assert panels["call_readers"]["rows"][0]["values"] == [0.24] * 3


@pytest.mark.parametrize("bad_field", ["denominator", "pair", "timing", "regions"])
def test_call_receipts_fail_if_breakdowns_change(bad_field):
    data = fixed_document()
    if bad_field == "denominator":
        data["totals"]["stream"]["n"] -= 1
    if bad_field == "pair":
        data["primary"]["played_first_hit"]["gained"] += 1
    if bad_field == "timing":
        data["totals"]["v5"]["capped_pcm_s"]["n"] -= 1
    if bad_field == "regions":
        data["by_region"]["usa"]["batch"]["played_first_hit"] -= 1
    with pytest.raises(ValueError):
        view.call_panels(data)


def test_development_cost_never_mixes_wall_time_and_processor_seconds():
    path = Path("experiments/decode/live_asr/gamma/cpu/replication/development.json")
    data = json.loads(path.read_bytes())
    cost, delay, parity = view.pilot_panels(data)
    assert cost["rows"][0]["values"] == pytest.approx([21.624, 63.751], abs=0.001)
    assert delay["rows"][0]["values"] == pytest.approx([379.76, 610.69, 680.46], abs=0.01)
    assert parity["rows"][0]["values"][0] == 1
    assert parity["rows"][1]["values"][0] == 15 / 16
    assert delay["baseline"] == "control"
    data["systems"]["single"]["main"]["n"] = 7
    with pytest.raises(ValueError):
        view.pilot_panels(data)


def sample_packets(active=True):
    plans = json.loads(Path("experiments/encoder_v6/packet_plan.json").read_bytes())
    methods = set(plans["methods"])
    if not active:
        methods -= {"learned", "acoustic"}
    scores = {}
    clock = {}
    for key in methods:
        delta = 0.05 if key == "learned" else 0
        scores[key] = {
            "by_team": {str(t): [0.4 + delta, 0.6 + delta] for t in range(5)},
            "macro": 0.5 + delta,
        }
        clock[key] = {
            "ticks": 500,
            "packets": 125,
            "delay_ms": {"p95": 240},
            "packets_per_second": 3.125,
            "bytes_per_second": 2003.125,
            "mean_squared_error": 0.015,
        }
    effects = (
        {
            "uniform4": {
                name: {"delta": 0.05, "interval": [-0.01, 0.11]}
                for name in ("macro", "laugh", "filled_pause")
            }
        }
        if active
        else {}
    )
    stage = {"scores": scores, "vs": effects}
    test = {
        "metrics": {str(key): copy.deepcopy(stage) for key in (0, 1, 2, 3, "aligned")},
        "clock": clock,
    }
    sbc = {"metrics": {s: copy.deepcopy(stage) for s in ("aligned", "delivered")}, "clock": clock}
    return {
        "arms": {k + "_temporal": {"test": test, "sbc": sbc} for k in ("small", "large")},
        "primary": {"evaluated": active},
    }


@pytest.mark.parametrize("active", [True, False])
def test_packet_chart_keeps_deadlines_and_honors_the_uniform_gate(active):
    data = sample_packets(active)
    panels = {r["id"]: r for r in view.packet_panels(data)}
    assert len(panels) == 14
    item = panels["packet_ami_10M"]["rows"][0]
    assert item["id"] == ("learned" if active else "uniform4")
    if active:
        assert item["values"] == pytest.approx([0.55, 0.45, 0.65])
        assert item["paired"] == [[-0.01, 0.11]] * 3
    assert len(panels["packet_delay_18M"]["metrics"]) == 5
    assert panels["packet_storage_10M"]["rows"][0]["values"] == [2003.125 / 1024] * 2
    data["arms"]["small_temporal"]["test"]["metrics"]["2"]["scores"]["uniform4"]["macro"] += 0.1
    with pytest.raises(ValueError):
        view.packet_panels(data)
