import json
import math
from pathlib import Path
from shutil import copyfile
from statistics import median

import pytest

from scripts import v6_delivery_charts as charts
from scripts import v6_delivery_receipt as receipt


ROOT = Path("experiments/encoder_v6")


@pytest.fixture(scope="module")
def pages():
    return {page["id"]: page for page in charts.panels(ROOT)}


def rows(pages, name):
    return {r["id"]: r for r in pages[name]["rows"]}


def test_delivery_registry_and_display_units(pages):
    ids = [name for names in charts.SUITES.values() for name in names]
    assert list(pages) == ids and len(set(ids)) == 14
    for page in pages.values():
        keys = [r["id"] for r in page["rows"]]
        assert len(keys) == len(set(keys)) and page["baseline"] in keys
        assert page["unit"] in {"ms", "seconds", "percent"}
        for row in page["rows"]:
            assert len(row["values"]) == len(page["metrics"]) == len(row["intervals"])
            assert all(math.isfinite(x) and x >= 0 for x in row["values"])
            assert page["unit"] != "percent" or max(row["values"]) <= 1
            assert not any(row["intervals"])
    rendered = json.dumps(pages, allow_nan=False)
    assert not any(token in rendered for token in ("/Users/", "out/decode", "trial_sha256", "prompt", "controller"))


@pytest.mark.parametrize("key", charts.REPORTS)
def test_only_present_reports_required_and_any_byte_change_rejected(tmp_path, key):
    root = tmp_path / "encoder_v6"
    root.mkdir()
    assert charts.panels(root) == []
    path = root / f"{key}.json"
    path.parent.mkdir(parents=True)
    copyfile(ROOT / f"{key}.json", path)
    isolated = charts.panels(root)
    expected = json.loads(path.read_bytes())["study"].lower()
    assert isolated and all(p["id"].startswith(expected + "_") for p in isolated)
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Different chart source"):
        charts.panels(root)


def test_t4_receipt_is_bound_and_only_publishes_summary_metrics(tmp_path):
    path = tmp_path / "record.json"
    path.write_bytes(b"not json")
    with pytest.raises(ValueError, match="Inconsistent D39B"):
        receipt.pinned(path, receipt.RECEIPT)
    report = json.loads((receipt.FOLDER / "summary.json").read_bytes())
    assert report["receipt_sha256"] == receipt.RECEIPT and report["plan_sha256"] == receipt.PLAN
    assert report["matched_accepted"] == report["matched_with_overlap"] == 8
    assert report["trials"] == 36 and report["observed_playback"] is False
    assert report["per_mode"] == {"accepted": 8, "incomplete": 3, "repeated_trigram": 1}
    assert report["modes"]["preview"]["discarded_calls"] == 4
    report["receipt_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="D39B"):
        charts.charts(report)


def test_t4_pairs_reverse_the_independent_median_comparison(pages):
    ready = rows(pages, "d39b_ready")
    split, preview = ready["split"]["values"], ready["preview"]["values"]
    assert preview == pytest.approx([9024.3369555, 25659.959093, 0, 1774.592253])
    assert preview[0] - split[0] == pytest.approx(46.710909)
    pairs = rows(pages, "d39b_pairs")["preview_minus_split"]
    assert pairs["values"] == [6 / 8, 1 / 8]
    assert "-739.1 ms" in pairs["detail"] and "+741.0 ms" in pairs["detail"]
    costs = rows(pages, "d39b_cost")["preview"]
    assert costs["values"] == pytest.approx([204.087389538, 236.037025554, 87.162734022, 162.78461432, 17.012934321])
    assert "4/22" in costs["detail"]


def test_stream_interruption_is_not_a_latency_or_a_pair(pages):
    arms = rows(pages, "d42_stream")
    assert set(arms) == {"stream"}
    assert arms["stream"]["values"] == pytest.approx([3.81445829, .70077308, 1.76022854, 3.8168655, 12.158706, 20.690435])
    assert "13.87 s" in arms["stream"]["detail"] and "no reply" in arms["stream"]["detail"]


def test_cold_publication_includes_stages_and_keeps_reference_cost(pages):
    cold = rows(pages, "d45_cold")
    assert cold["stream"]["values"][:2] == pytest.approx([11563.172792, 44048.483375])
    assert cold["replay"]["values"][:2] == pytest.approx([12929.255542, 22064.114959])
    assert cold["stream"]["values"][4] == pytest.approx(11405.780084)
    sealed = rows(pages, "d46_seal")
    assert sealed["sealed"]["values"][0] == pytest.approx(median([8949.149125, 8890.386459]))
    assert sealed["reference"]["values"][0] == pytest.approx(median([10550.1435, 10720.167625]))
    assert "1633.7 ms" in sealed["reference"]["detail"]
    assert "1601.0 / 1829.8 ms" in sealed["sealed"]["detail"]


def test_fresh_generator_and_scheduled_input_clocks_keep_both_differences(pages):
    warm, paced = rows(pages, "d45_warm"), rows(pages, "d47_paced")
    assert warm["whole"]["values"][0] == pytest.approx(2798.1870835)
    assert warm["preview"]["values"][0] == pytest.approx(1489.404146)
    assert "-462.4 / -450.0 ms" in warm["preview"]["detail"]
    assert paced["preview"]["values"][:2] == pytest.approx([1685.1123125, 158.048896])
    assert "24/378" in paced["whole"]["detail"]
    assert "-449.2 / -436.6 ms" in paced["preview"]["detail"]
    assert "+104.0 / +90.3 ms" in paced["preview"]["detail"]


@pytest.mark.parametrize(("study", "arm", "first", "second"), [
    ("d48", "worker", [37, 22, 37], [4, 17, 21]),
    ("d49", "tiles", [4, 17, 21], [4, 17, 21]),
    ("d50", "tiles", [8, 26, 32], [4, 23, 27]),
])
def test_next_arrival_misses_include_short_gap_and_exclude_final_push(pages, study, arm, first, second):
    key = study + "_deadlines"
    missed = rows(pages, key)
    assert missed[pages[key]["baseline"]]["values"] == [v / 248 for v in first]
    assert missed[arm]["values"] == [v / 248 for v in second]
    assert "of 248" in missed[arm]["detail"]


def test_foreground_improvement_and_request_tradeoffs_remain_separate(pages):
    worker = rows(pages, "d48_ready")["worker"]
    assert worker["values"][0] == pytest.approx(1689.396479)
    assert worker["values"][-1] == pytest.approx(31535.137)
    assert "+20.5 ms" in worker["detail"] and "+5.38%" in worker["detail"]
    assert "52.7 / 110.3 / 110.3 ms" in rows(pages, "d48_deadlines")["worker"]["detail"]
    tiles = rows(pages, "d49_ready")["tiles"]
    assert tiles["values"][-2:] == pytest.approx([10295.928, 33679.802])
    assert "-126.6 ms" in tiles["detail"] and "+25.44%" in tiles["detail"]
    fused = rows(pages, "d50_ready")
    assert fused["tiles"]["values"][0] - fused["control"]["values"][0] == pytest.approx(-160.414125)
    assert "-85.0 ms" in fused["tiles"]["detail"] and "+11.7 ms" in fused["tiles"]["detail"]
    assert "3/4 earlier" in fused["tiles"]["detail"] and "+22.04%" in fused["tiles"]["detail"]
    assert "1498.1 ms" in fused["control"]["detail"]


@pytest.mark.parametrize("change", ["origin", "count", "pair", "cost", "pcm", "gate", "anchor"])
def test_inconsistent_comparisons_cannot_be_relabelled(change):
    report = json.loads((ROOT / "../decode/d50/result.json").read_bytes())
    summary = report["summary"]
    if change == "origin":
        report["origin"] = "after_recognition"
    elif change == "count":
        summary["warm_counts"]["tiles"]["next_deadlines"] = 252
    elif change == "pair":
        summary["paired_ready_median_ns"] = -160414125
    elif change == "cost":
        summary["warm_total_ns"]["tiles"]["request_cpu"] += 1
    elif change == "pcm":
        report["pcm_sha256"] = "0" * 64
    elif change == "gate":
        report["failed_gates"] = []
    else:
        report["d49_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="D50"):
        charts.charts(report)
