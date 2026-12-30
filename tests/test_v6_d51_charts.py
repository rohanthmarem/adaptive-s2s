import json
from copy import deepcopy
from pathlib import Path

import pytest

from scripts import v6_d51_charts as charts


ROOT = Path("experiments/encoder_v6")
D51 = ROOT / "../decode/d51/summary.json"


@pytest.fixture(scope="module")
def panels():
    return {panel["id"]: panel for panel in charts.panels(ROOT)}


def by_arm(panels, key):
    return {row["id"]: row for row in panels["d51_" + key]["rows"]}


def test_membership_and_scope(panels):
    assert [key for group in charts.SUITES.values() for key in group] == list(panels)
    assert {"d51_deadlines", "d51_excess", "d51_endpoint", "d51_cpu"} <= panels.keys()
    for panel in panels.values():
        assert panel["baseline"] in {r["id"] for r in panel["rows"]}
        assert all(len(row["values"]) == len(panel["metrics"]) for row in panel["rows"])
    assert "out/decode" not in json.dumps(panels)


def test_next_arrival_and_all_packet_populations_differ(panels):
    gaps = by_arm(panels, "deadlines")
    assert [gaps[k]["values"][0] for k in ("wheel", "rebuilt", "staged")] == [47 / 392, 45 / 392, 36 / 392]
    assert gaps["staged"]["values"][1] == 0
    assert by_arm(panels, "excess")["staged"]["values"] == pytest.approx([2186.360334, 156.016334, 134.818167])
    assert "396" in by_arm(panels, "excess")["staged"]["detail"]


def test_endpoint_arm_and_paired_medians_remain_distinct(panels):
    times = by_arm(panels, "endpoint")
    assert times["staged"]["values"][:2] == pytest.approx([166.5074585, 211.682625])
    diff = times["staged"]["values"][0] - times["wheel"]["values"][0]
    assert diff == pytest.approx(-8.604708)
    assert "-8.60 ms" in times["wheel"]["detail"]
    assert "-9.98 ms" in times["rebuilt"]["detail"]


def test_cpu_gate_failure_remains_visible(panels):
    rows = by_arm(panels, "cpu")
    assert rows["staged"]["values"][:4] == pytest.approx([31.844872, 8.168907659, .047281584, 23.628682757])
    assert "+10.32%" in rows["wheel"]["detail"] and "+10.12%" in rows["rebuilt"]["detail"]
    assert "turn CPU" in rows["staged"]["detail"]


def test_d52_shapes_use_distinct_control_and_treatment_labels():
    data = json.loads(D51.read_bytes())
    data.update(study="D52")
    data["arms"]["parked"] = deepcopy(data["arms"]["rebuilt"])
    data["arms"]["parked_staged"] = deepcopy(data["arms"]["staged"])
    data["comparisons"]["parked"] = deepcopy(data["comparisons"]["rebuilt"])
    data["comparisons"]["staged"] = deepcopy(data["comparisons"]["wheel"])
    data["comparisons"]["staged"].update(paired_eof_p50_ns=0, paired_eof_worst_ns=0, paired_excess_improved=0)
    pages = charts.pages(data)
    assert [row["id"] for row in pages[0]["rows"]] == ["wheel", "rebuilt", "parked", "staged", "parked_staged"]
    assert pages[0]["baseline"] == "staged"
    assert all(p["id"].startswith("d52_") for p in pages)


def test_d52_paired_cost_and_missed_deadlines(panels):
    panel = panels["d52_deadlines"]
    assert panel["baseline"] == "staged"
    assert [r["values"][0] for r in panel["rows"]] == [n / 392 for n in (46, 44, 44, 37, 41)]
    assert "+11.02 ms" in panels["d52_endpoint"]["rows"][3]["detail"]
    assert "-4.12%" in panels["d52_cpu"]["rows"][3]["detail"]
    assert "median end" in panels["d52_cpu"]["rows"][4]["detail"]
    assert panels["d52_excess"]["rows"][4]["values"][0] == pytest.approx(2365.819250)


def test_missing_reports_and_source_drift(tmp_path):
    root = tmp_path / "encoder_v6"
    root.mkdir()
    assert charts.panels(root) == []
    local = root / "../decode/d51/summary.json"
    local.parent.mkdir(parents=True)
    local.write_bytes(D51.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Different chart source"):
        charts.panels(root)


@pytest.mark.parametrize("key", ["qualified", "promotion", "asr_only", "origin", "exposed_inputs"])
def test_claim_drift_is_rejected(key):
    data = json.loads(D51.read_bytes())
    data[key] = not data[key]
    with pytest.raises(ValueError):
        charts.pages(data)
