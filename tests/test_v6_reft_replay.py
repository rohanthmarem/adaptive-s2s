from copy import deepcopy
from pathlib import Path

import pytest
import test_v6_thinking_reft_report as fixtures
import torch

from scripts import v6_reft_draws as draws
from scripts import v6_reft_replay as replay

receipt = fixtures.run


@pytest.fixture
def remote(request):
    root, record, manifest = request.getfixturevalue("receipt")
    table = draws.generate(draws.SEED)
    name = "read"
    t = torch.frombuffer(bytearray(table[name]), dtype=torch.float32)
    t[0] += 1e-7
    table[name] = t.numpy().tobytes()
    record["wiring"]["before"] = draws.digest(table)
    record["versions"] = {"torch": "2.14.1+cu130"}
    evidence = {
        "seed": draws.SEED,
        "version": record["versions"]["torch"],
        "same": True,
        "platform": "x86_64",
        "before": draws.digest(table),
        "file": replay.ps.digest(Path(draws.__file__)),
        "raw": b"".join(table.values()).hex(),
    }
    cfg = replay.PLAN["initialization"] | {"expected": draws.digest(table)}
    return root, record, manifest, evidence, cfg


def test_original_witness_rejected_then_matched_without_changing_record(remote):
    root, record, manifest, evidence, cfg = remote
    initial = deepcopy(record)
    with pytest.raises(ValueError, match="mean or intervention initialization"):
        replay.parent.verify(root, record, manifest)
    proof, repeat = replay.verify(root, record, manifest, evidence, cfg)
    assert record == initial
    assert proof["remote"] == evidence["before"]
    assert proof["local"] == draws.digest(draws.generate(draws.SEED))
    assert proof["difference"]["read"]["count"] == 1
    assert 0 < proof["difference"]["read"]["maximum"] <= 1e-6
    assert repeat["comparisons"] == 16
    assert proof["status"] == "exact_trainer_draws_and_checked_local_replay"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("seed", 291411),
        ("version", "2.16.0"),
        ("platform", "arm64"),
        ("file", "0" * 64),
        ("raw", "00"),
        ("raw", "GG" * 16424),
        ("same", 1),
        ("same", False),
        ("before", "1" * 64),
        ("unknown", True),
    ],
)
def test_reject_unsupported_witness(remote, field, value):
    root, record, manifest, evidence, cfg = remote
    with pytest.raises(ValueError):
        replay.verify(root, record, manifest, evidence | {field: value}, cfg)


@pytest.mark.parametrize(
    "problem",
    [
        "record",
        "expectation",
        "trained",
        "shape",
        "positions",
        "anchor",
        "versions",
        "controls",
        "digest",
    ],
)
def test_receipt_change_rejected(remote, problem):
    root, record, manifest, evidence, cfg = remote
    if problem == "record":
        record["wiring"]["before"] = "0" * 64
    elif problem == "expectation":
        cfg["expected"] = "0" * 64
    elif problem == "trained":
        record["arms"]["context"]["trained"] = evidence["before"]
    elif problem == "shape":
        record["trainable"]["read"] -= 1
    elif problem == "positions":
        record["positions"]["zero"]["cached"] += 1
    elif problem == "anchor":
        record["anchor"] = "0" * 64
    elif problem == "versions":
        record["versions"]["torch"] = "2.16.0"
    elif problem == "controls":
        record["zero"]["greedy_identical"] = False
    elif problem == "digest":
        record["outputs"]["shift.npz"] = "0" * 64
    with pytest.raises(ValueError):
        replay.verify(root, record, manifest, evidence, cfg)


@pytest.mark.parametrize("delta", [0.0, float("inf"), float("nan"), 1e-5, -1e-4])
def test_even_an_internally_consistent_hash_has_a_componentwise_limit(remote, delta):
    root, record, manifest, evidence, cfg = remote
    raw = draws.generate(draws.SEED)
    r = torch.frombuffer(bytearray(raw["read"]), dtype=torch.float32)
    r[0] += delta
    raw["read"] = r.numpy().tobytes()
    cfg["expected"] = record["wiring"]["before"] = evidence["before"] = draws.digest(raw)
    evidence["raw"] = b"".join(raw.values()).hex()
    with pytest.raises(ValueError):
        replay.verify(root, record, manifest, evidence, cfg)


def test_exact_registered_commitments():
    assert replay.plan()["registered_job"] == replay.STOP["job"]
    assert replay.PLAN["evidence"] == replay.STOP["summary"]
    assert (
        replay.PLAN["initialization"]["expected"]
        == replay.STOP["diagnosis"]["registered_initial_hash"]
    )


def test_duplicate_fields(tmp_path):
    p = tmp_path / "evidence"
    p.write_text('{"same":false,"same":true}')
    with pytest.raises(ValueError):
        replay.document(p)
