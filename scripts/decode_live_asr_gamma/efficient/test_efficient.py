from __future__ import annotations

import os
import sys
from copy import deepcopy
from datetime import UTC, datetime, timedelta

import pytest
from decode_live_asr_gamma.efficient import design, native, report, run, weights


def control():
    return design.panel.read(design.ROOT.parent / "cpu/replication/development.json")["systems"]["control"]


def fast_pair():
    stock = control()
    fast = deepcopy(stock)
    fast["all"]["ms"]["cpu"]["total"] *= 0.74
    fast["worker_cpu_s"] *= 0.8
    return stock, fast


def test_dev_pairs_and_budget():
    assert design.sources()
    blocks = design.DESIGN["order"]
    assert blocks[0] == blocks[1][::-1] == ["stock", "native", "pack", "park4"]
    assert sum(run.budget(i) for i, _ in design.cases()) == pytest.approx(355.84)
    assert sum(len(design.pilot.rows(i)) for i, _ in design.cases()) == design.DESIGN["trials"]
    assert design.SPEC["promotion"] is False


def test_graph_evidence_totals():
    inventory = design.SPEC["graph_inventory"]
    counts = [pair for file in inventory["files"].values() for pair in file]
    assert [sum(column) for column in zip(*counts, strict=True)] == [inventory["nodes"], inventory["bytes"]]


def test_reject_non_ort_before_graph_access(tmp_path):
    invalid = tmp_path / "invalid.ort"
    invalid.write_bytes(b"bad data")
    with invalid.open("rb") as stream, pytest.raises(ValueError, match="FlatBuffer"):
        weights.OrtGraph(stream)


def test_source_change_limited_to_one_configuration_site():
    original = "before\n" + native.ANCHOR + "\nafter"
    changed = native.instrument(original)
    assert changed.count(native.CALL) == 1
    assert changed.split("\n", 1)[1].replace("\n" + native.CALL, "") == original
    for source in ("none", original * 2, changed):
        with pytest.raises(ValueError):
            native.instrument(source)


@pytest.mark.parametrize("arm", ["stock", "native", "pack", "park4"])
def test_private_api_precedes_wheel_only_for_native(monkeypatch, tmp_path, arm):
    api = tmp_path / "wheel"
    api.mkdir()
    stage = tmp_path / "private"
    monkeypatch.setattr(native, "WHEEL", api)
    monkeypatch.setattr(native, "STAGE", stage)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.delitem(sys.modules, "moonshine_voice", raising=False)
    monkeypatch.delenv(design.pilot.SINGLE, raising=False)
    monkeypatch.setenv(native.SETTING, "old")
    root = native.select(arm, api)
    assert root == (api if arm == "stock" else stage)
    assert sys.path[0] == str(root) and str(api) in sys.path
    assert os.environ.get(native.SETTING) == (None if arm == "stock" else arm)
    monkeypatch.setenv(design.pilot.SINGLE, "1")
    with pytest.raises(RuntimeError):
        native.select(arm, api)


def test_original_endpoint_and_material_cpu_required():
    stock, fast = fast_pair()
    assert report.contrast(stock, fast)["pass"]
    assert not report.contrast(stock, stock)["pass"]
    better_native = deepcopy(stock)
    better_native["all"]["ms"]["cpu"]["total"] *= 0.9
    assert not report.contrast(better_native, fast)["pass"]


@pytest.mark.parametrize("metric", ["raw_text_matches", "text_matches", "word_clock_matches", "frames"])
def test_changed_outputs_disqualify_either_side(metric):
    base, candidate = fast_pair()
    for system in [base, candidate]:
        system["all"][metric] -= 1
        assert not report.contrast(base, candidate)["pass"]
        system["all"][metric] += 1


@pytest.mark.parametrize(
    "group,metric,key",
    [("main", "ready", "median"), ("main", "ready", "p95"), ("all", "ready", "p95"), ("main", "backlog", "p95")],
)
def test_slow_endpoint_or_backlog_disqualifies(group, metric, key):
    base, candidate = fast_pair()
    candidate[group]["ms"][metric][key] += 0.001
    assert not report.contrast(base, candidate)["pass"]


def test_startup_cost_can_erase_cpu_win():
    base, candidate = fast_pair()
    candidate["worker_cpu_s"] = base["worker_cpu_s"] + 1
    assert not report.contrast(base, candidate)["checks"]["worker_cpu"]


def test_preflight_and_runtime_have_different_memory_floors():
    record = {
        "samples": 11, "stable_s": 10.5, "initial_swapouts": 1, "swapouts": 1,
        "available_gib": 11, "min_free_mib": 810, "pressure": 1, "growth_mib": 0,
        "launch_file_backed_gib": 5.4, "min_file_backed_gib": 5.4,
    }
    report.check_resource(record, preflight=True)
    running = record | {"min_file_backed_gib": 4.1, "growth_mib": 7}
    report.check_resource(running)
    with pytest.raises(ValueError):
        report.check_resource(running, preflight=True)
    for key, value in [
        ("swapouts", 2), ("growth_mib", 9), ("pressure", 2), ("min_free_mib", 799),
        ("launch_file_backed_gib", 5.2), ("min_file_backed_gib", 3.9), ("available_gib", 10.5),
    ]:
        with pytest.raises(ValueError):
            report.check_resource(running | {key: value})


def test_expired_slot_rejected(monkeypatch):
    now = datetime.now(UTC)
    for key, delta in [("FROM", 2), ("UNTIL", 1)]:
        monkeypatch.setenv(design.first.PREFIX + key, (now - timedelta(minutes=delta)).isoformat())
    with pytest.raises(SystemExit):
        design.slot()


def test_interruption_persists_and_cannot_be_repeated(monkeypatch, tmp_path):
    path = tmp_path / "0_pack.json"
    failure = {"status": -9, "stop": "memory_cap"}
    monkeypatch.setattr(run, "supervise", lambda *args: failure)
    with pytest.raises(SystemExit):
        run.launch(None, path, 0, "pack")
    assert design.panel.read(path.with_suffix(".interrupted.json")) == failure
    assert not path.exists()
    with pytest.raises(FileExistsError):
        run.launch(None, path, 0, "pack")
