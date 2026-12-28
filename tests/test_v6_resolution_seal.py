import copy
import json

import pytest
import torch

from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
from scripts import run_v6_resolution as job
from scripts import v6_resolution_gpu as worker
from scripts import v6_resolution_seal as seal


@pytest.fixture()
def sample(tmp_path):
    plan = json.loads(job.PLAN.read_bytes())
    plan["source"]["windows"] = 7
    plan["baseline"].update(width=24, features=6, taps=[1, 2, 3])
    plan["design"].update(width=24, hidden=24, substep=6, layers=2, heads=3)
    plan["optimizer"].update(epochs=2, batch=5, subset=6)
    parent = (
        StreamingAffect(EncoderConfig(features=6, width=24, layers=3, heads=3))
        .eval()
        .requires_grad_(False)
    )
    g = torch.Generator().manual_seed(7843)
    batch = {
        k: torch.randint(-120, 126, (7, 5, 96), generator=g, dtype=torch.int8)
        for k in ("speech", "mid")
    }
    batch.update(
        x=torch.randint(-120, 126, (7, 5, 4, 6), generator=g, dtype=torch.int8),
        final=torch.randn(7, 768, generator=g).half(),
    )
    trained, proof = worker.fit(parent, batch, plan, initial_scale=256)
    records = {}
    for k, m in trained.items():
        path = tmp_path / (k + ".pt")
        torch.save({"arm": k, "plan": "stamp", "weights": m.state_dict()}, path)
        records[k] = {"file": worker.digest(path), "state": worker.state_digest(m.state_dict())}
    req = job.manifest("0" * 32, {"resolution_plan.json": "stamp"})
    (tmp_path / "request.json").write_text(json.dumps(req))
    receipt = {
        "job": req["job"],
        "request": worker.digest(tmp_path / "request.json"),
        "gpu": "Tesla T4",
        "torch": "synthetic",
        "peak": 16,
        "seconds": 1.0,
        "outputs": records,
        "proof": proof,
    }
    return plan, tmp_path, req, receipt


def test_seal_paired_proof(sample):
    p, root, req, receipt = sample
    result = seal.verify(root, p, req, receipt)
    assert result["layers"] == 2 and result["updates"] == 4
    assert result["outputs"] == receipt["outputs"]


@pytest.mark.parametrize(
    "key",
    [
        "order",
        "training",
        "duration",
        "rank",
        "missing",
        "same",
        "nonfinite",
        "late",
        "parent",
        "gpu",
        "hash",
        "step",
        "scale",
        "count",
    ],
)
def test_corrupt_completion(sample, key):
    plan, root, req, r = sample
    proof = r["proof"]
    if key == "order":
        proof["epochs"][0]["order"] = "x"
    elif key == "training":
        proof["windows"] -= 1
    elif key == "duration":
        r["seconds"] = float("nan")
    elif key == "rank":
        proof["initial"] = "wrong"
    elif key == "missing":
        del r["outputs"]["shuffled"]
    elif key == "same":
        r["outputs"]["ordered"] = copy.deepcopy(r["outputs"]["mean"])
    elif key == "nonfinite":
        proof["epochs"][0]["loss"]["ordered"][3] = float("nan")
    elif key == "late":
        r["seconds"] = plan["optimizer"]["clock_cap_s"] + 1
    elif key == "parent":
        req["files"]["resolution_plan.json"] = "unrelated"
    elif key == "gpu":
        r["gpu"] = "CPU"
    elif key == "hash":
        r["outputs"]["ordered"]["file"] = "a" * 64
    elif key == "step":
        proof["updates"] -= 1
    elif key == "scale":
        proof["backoffs"].append(1)
    elif key == "count":
        proof["epochs"].pop()
    with pytest.raises(ValueError):
        seal.verify(root, plan, req, r)


def test_forged_state_is_rejected_even_if_outer_hash_changed(sample):
    plan, root, req, r = sample
    path = root / "ordered.pt"
    z = torch.load(path, weights_only=True)
    z["weights"][next(iter(z["weights"]))].fill_(float("inf"))
    torch.save(z, path)
    r["outputs"]["ordered"] = {
        "file": worker.digest(path),
        "state": worker.state_digest(z["weights"]),
    }
    with pytest.raises(ValueError):
        seal.verify(root, plan, req, r)
