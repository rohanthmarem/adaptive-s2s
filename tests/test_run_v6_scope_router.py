import hashlib
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from scripts import run_v6_scope_router as job
from scripts import v6_scope_router_inputs as inputs
from scripts import v6_scope_router_report as report
from scripts import v6_scope_router_tables as packets


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scores(panel):
    shapes = job.schema(panel)
    rows = {k: np.zeros(shape, np.float32) for k, shape in shapes.items()}
    rows["weights"][:] = 1 / shapes["weights"][-1]
    return rows


def test_protocol_pins_and_worker_boundary():
    plan = json.loads(job.PLAN.read_bytes())
    assert digest(job.PLAN) == job.PROTOCOL
    assert {k: digest(Path(k)) for k in plan["pins"]} == plan["pins"]
    assert tuple(plan["train"]["arms"]) == job.ARMS
    assert plan["panels"] == packets.ROWS
    assert set(plan["measurement"]["co_primary"]) == set(packets.PRIMARY)
    assert set(job.FILES) == {
        *job.WEIGHTS, *job.PINS, "run_v6_scope_router.py", "inkling_duplex/scope_router.py",
        "v6_scope_router_fit.py", "v6_scope_router_witness.py", "v6_scope_router_tables.py",
        *(f"{p}.npz" for p in packets.ROWS),
    }
    assert all(Path(f).is_file() for f in inputs.SOURCES)
    for p in packets.PANELS:
        assert packets.fields(p).keys() == {*packets.CHAT, "sentences", "request"}
    files = dict.fromkeys(job.FILES, "a" * 64) | job.PINS | job.WEIGHTS
    assert job.header(files, "b" * 64)["backbone"] == job.p48.BASE
    for name in ("answers.json", "v6_scope_router_data.py", "topic_names.txt", "v6_scope_router_evaluation.py"):
        with pytest.raises(ValueError):
            job.header(files | {name: "c" * 64}, "b" * 64)
    with pytest.raises(ValueError):
        job.header(files | {"cheap.pt": "c" * 64}, "b" * 64)


@pytest.mark.parametrize("panel", ("p48", "fresh", "alias", "decoy", "p43", "p44", "p45"))
def test_exact_replay_and_score_validation(panel):
    values = scores(panel)
    job.replay(panel, values, values)
    bad = deepcopy(values)
    bad["outcome"][0, 0] = 1
    with pytest.raises(ValueError, match="replay"):
        job.replay(panel, values, bad)
    for key, value in (
        ("unknown", values["routed"]),
        ("swap_values", values["routed"][:1]),
        ("weights", np.ones_like(values["weights"])),
        ("routed", np.ones_like(values["routed"])),
        ("routed", values["routed"].astype(np.float64)),
        ("drop_query", np.full_like(values["routed"], np.nan)),
    ):
        with pytest.raises(ValueError):
            job.validate(panel, values | {key: value})


def test_sealed_margin_packet_requires_every_panel_and_no_extras(tmp_path):
    path = tmp_path / "margins.npz"
    payload = {f"{p}_{k}": a for p in packets.PANELS for k, a in scores(p).items()}
    np.savez(path, **payload)
    assert set(job.read_margins(path)) == set(packets.PANELS)
    payload.pop("fresh_cue_swap")
    np.savez(path, **payload)
    with pytest.raises(ValueError, match="Missing"):
        job.read_margins(path)
    with pytest.raises(ValueError):
        job.folder("../not-a-run")


def receipt():
    digest_value = "a" * 64
    tables = {}
    proof = {k: {"sha": digest_value, "rows": n} for k, n in packets.ROWS.items()}
    for k, n in packets.ROWS.items():
        features = {"router": digest_value}
        if k in packets.PRIMARY:
            features["frozen"] = digest_value
        details = {"fit_seconds": 1} if k == "train" else {"replay_seconds": 1, "exact": True}
        tables[k] = {"rows": n, "seconds": 1, "features": features, **details}
    row = {
        "epochs": [{"epoch": i, "steps": 64, "loss": 0.25, "max_grad_norm": 1.5} for i in range(1, 13)],
        "parameters": 15370, "reload_exact": True, "steps": 768,
    }
    training = {k: [deepcopy(row) | {"seed": seed} for seed in job.SEEDS] for k in job.ARMS}
    outputs = {"margins.npz": digest_value, "router.pt": digest_value}
    record = {
        "study": job.STUDY, "job": "a" * 32, "source": digest_value, "device": "Tesla T4",
        "frozen": job.p48.BASE, "torch": job.TORCH, "transformers": job.p48.MODEL["transformers"],
        "peak_bytes": 1024, "seconds": 23, "seeds": list(job.SEEDS), "action_tokens": list(job.TOKENS),
        "tables": tables, "training": training, "outputs": outputs,
    }
    return record, ("a" * 32, digest_value, outputs, proof)


def test_receipt_requires_every_arm_and_full_budget():
    record, args = receipt()
    report.validate_record(record, *args)
    for change in (
        {"seconds": 0.25}, {"seconds": job.TIMEOUT + 1}, {"peak_bytes": 16 * 2**30},
        {"device": "L4"}, {"study": "wrong"}, {"torch": "other"}, {"outputs": {}},
    ):
        with pytest.raises(ValueError):
            report.validate_record(record | change, *args)
    for arm in job.ARMS:
        bad = deepcopy(record)
        bad["training"][arm][2]["epochs"][1]["steps"] = 63
        with pytest.raises(ValueError, match="budget"):
            report.validate_record(bad, *args)
    for field, value in (("features", {}), ("exact", False), ("rows", 959), ("seconds", float("nan"))):
        bad = deepcopy(record)
        bad["tables"]["fresh"][field] = value
        with pytest.raises(ValueError):
            report.validate_record(bad, *args)


def test_scoring_cannot_open_keys_until_prediction_seal(monkeypatch):
    def uncommitted(_):
        raise ValueError("Commit predictions first")

    monkeypatch.setattr(report, "committed", uncommitted)
    for fn in (report.score, report.link):
        with pytest.raises(ValueError, match="Commit predictions"):
            fn()


def test_receipts_never_overwrite(tmp_path):
    path = tmp_path / "receipt.json"
    report._write(path, {"state": "first"})
    with pytest.raises(FileExistsError):
        report._write(path, {"state": "second"})
    assert json.loads(path.read_bytes()) == {"state": "first"}


def synthetic_rows():
    table = {k: np.zeros(shape, dtype=dtype) for k, (dtype, shape) in packets.fields("fresh").items()}
    table["ids"][:] = -1
    table["ids"][:, :6] = np.arange(6)
    table["ids"][:, 1] = np.arange(960)
    table["prior"][:, 1:3] = True
    table["current"][:, 4:6] = True
    table["cue"][:] = np.arange(960) % 3
    table["sentences"][:] = -1
    table["sentences"][:, :4, 0] = np.arange(4)
    table["sentences"][:, 0, 0] = 100 + np.arange(960) // 6
    table["request"][:] = -1
    table["request"][:, 0] = 31 + np.arange(960) // 3 % 2
    return table


def test_unregistered_packet_fields_padding_and_alignment_rejected():
    rows = synthetic_rows()
    assert packets.validate("fresh", rows)["sentences"] == 163
    for name in ("source", "target", "shuffled", "fact", "support", "topic"):
        with pytest.raises(ValueError, match="schema"):
            packets.validate("fresh", rows | {name: np.zeros(960)})
    for field, index, value in (
        ("ids", (1, 0), 888), ("sentences", (7, 0, 0), packets.SPECIAL),
        ("request", (7, 2), 0), ("cue", 0, 1), ("current", (2, 2), True),
    ):
        changed = deepcopy(rows)
        changed[field][index] = value
        with pytest.raises(ValueError):
            packets.validate("fresh", changed)


def test_control_check_rejects_delivery_and_query_crosstalk():
    table = synthetic_rows()
    predictions = scores("fresh")
    job.verify_controls(table, predictions)
    for key in ("weights", "uniform", "values", "no_query", "drop_query", *packets.CONTROL):
        changed = deepcopy(predictions)
        changed[key][0, 1] += 1
        with pytest.raises(ValueError):
            job.verify_controls(table, changed)


def test_disjoint_checks_sentence_reordering_and_request_reuse(monkeypatch):
    monkeypatch.setattr(packets, "ROWS", {"train": 2, "p48": 2, "fresh": 2})
    monkeypatch.setattr(packets, "PANELS", ("p48", "fresh"))
    tables = {}
    for j, name in enumerate(packets.ROWS):
        table = {k: v[:2].copy() for k, v in synthetic_rows().items()}
        table["ids"][:, 1] += 10 * j
        table["sentences"][:, :4, 0] += 1000 * j
        table["request"][:, 0] += 100 * j
        tables[name] = table
    packets.disjoint(tables)
    fresh = tables["fresh"]
    request = fresh["request"].copy()
    fresh["request"] = tables["p48"]["request"]
    with pytest.raises(ValueError, match="leakage"):
        packets.disjoint(tables)
    fresh["request"] = request
    fresh["sentences"][:, :4] = tables["train"]["sentences"][:, 3::-1]
    with pytest.raises(ValueError, match="leakage"):
        packets.disjoint(tables)
