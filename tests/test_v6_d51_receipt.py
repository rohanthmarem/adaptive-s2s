import json
from pathlib import Path

import pytest

from scripts import v6_d51_receipt as export


def stats(value, n=4):
    return dict(n=n, p50=value, p95=value, maximum=value, total=n * value, extra="not public")


def source():
    rows, pairs, workers = {}, {}, []
    for arm in ("wheel", "rebuilt", "staged"):
        cost = 111 if arm == "staged" else 100
        miss = 5 if arm == "staged" else 10
        clocks = {
            "turn_cpu": cost, "owner_cpu": 20, "foreground_cpu": 10, "excess": miss,
            "worst": miss, "eof_recognition": 10, "setup": 50,
        }
        rows[arm] = dict(deadlines=392, misses=miss, either_misses=miss, foreground_misses=0,
                         ns={k: stats(v) for k, v in clocks.items()}, packet_ns={"completion": stats(3, 396)})
        if arm != "staged":
            gates = dict(identity=True, misses=True, excess=True, paired=True, worst=True, median_eof=True,
                         worst_eof=True, turn_cpu=False, foreground=True)
            pairs[arm] = dict(control=dict(cpu=400, excess=40, worst=10, misses=10, foreground=0),
                              candidate=dict(cpu=444, excess=20, worst=5, misses=5, foreground=0),
                              delta_ns=dict(eof_recognition=[0] * 4, excess=[-5] * 4, turn_cpu=[11] * 4),
                              gates=gates, mismatches=[], passed=False)
    for i, arm in enumerate(("wheel", "rebuilt", "staged", "staged", "rebuilt", "wheel")):
        workers.append(dict(index=i, arm=arm, threads=1, status="complete", import_ns=12, cpu_ns=345,
                            wall_ns=789, peak_bytes=456, private="not public"))
    return dict(study="D51", aggregate=rows, pairs=pairs, exposed_inputs=4, asr_only=True,
                qualified=False, promotion=False, workers=workers, turns=["not public"])


def test_exports_only_whitelisted_aggregates_without_opening_inputs():
    result = export.project(source())
    assert "not public" not in json.dumps(result)
    assert result["qualified"] is False
    assert result["comparisons"]["wheel"]["failed"] == ["turn_cpu"]
    assert result["arms"]["staged"]["residual_cpu_ns"] == 324
    assert result["arms"]["wheel"]["workers_cpu_ns"] == 690
    assert result["arms"]["staged"]["misses"] == 5
    assert result["arms"]["staged"]["completion_p95_ns"] == 3


@pytest.mark.parametrize("change", ["denominator", "trial", "arithmetic", "gate", "identity", "claim",
                                    "time", "counter", "packet", "worker", "missing"])
def test_inconsistent_receipts_rejected(change):
    screen = source()
    pair = screen["pairs"]["wheel"]
    row = screen["aggregate"]["staged"]
    if change == "denominator":
        row["deadlines"] = 396
    elif change == "trial":
        pair["delta_ns"]["excess"].pop()
    elif change == "arithmetic":
        row["ns"]["turn_cpu"]["total"] += 1
    elif change == "gate":
        pair["gates"]["turn_cpu"] = True
    elif change == "identity":
        pair["mismatches"] = [{"id": "private"}]
    elif change == "claim":
        screen["qualified"] = True
    elif change == "time":
        row["ns"]["eof_recognition"]["p50"] = float("nan")
    elif change == "counter":
        row["misses"] = True
    elif change == "packet":
        row["packet_ns"]["completion"]["n"] = 392
    elif change == "worker":
        screen["workers"][-1]["arm"] = "staged"
    else:
        del pair["gates"]["paired"]
    with pytest.raises(ValueError):
        export.project(screen)


def test_export_never_overwrites_an_existing_different_summary(tmp_path):
    target = tmp_path / "summary.json"
    value = export.project(source())
    digest = export.publish(target, value, create=True)
    assert export.publish(target, value, create=False) == digest
    target.write_bytes(b"changed")
    with pytest.raises(ValueError):
        export.publish(target, value, create=True)
    assert target.read_bytes() == b"changed"


def test_real_qualification_stays_negative_in_public_summary():
    raw = Path("experiments/decode/d51/summary.json")
    data = json.loads(raw.read_bytes())
    assert data["study"] == "D51" and data["qualified"] is False
    assert set(data["comparisons"]) == {"wheel", "rebuilt"}
    assert all(c["failed"] == ["turn_cpu"] for c in data["comparisons"].values())
    assert all(c["identity"] for c in data["comparisons"].values())
    assert data["arms"]["staged"]["turn_cpu_ns"] == 31_844_872_000
    assert data["arms"]["staged"]["residual_cpu_ns"] == 23_628_682_757
    assert data["arms"]["staged"]["excess_ns"] == 2_186_360_334
    assert data["comparisons"]["wheel"]["paired_eof_p50_ns"] == -8_604_708
    assert not {"worker_sha256", "workers", "turns", "ids", "delta_ns"} & data.keys()
