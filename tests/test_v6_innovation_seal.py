import copy
import json

import pytest
import torch
from test_v6_innovation_gpu import example

from scripts import v6_innovation_gpu as worker
from scripts import v6_innovation_seal as seal


@pytest.fixture
def job(tmp_path):
    m, x, p = example()
    models, proof = worker.fit(m, x, p)
    path = tmp_path / "results"
    outputs = worker.save(path, models, "d" * 64)
    req = {"job": "a" * 32, "files": {"innovation_plan.json": "d" * 64}}
    (path / "request.json").write_text(json.dumps(req))
    record = {
        "gpu": "Tesla T4",
        "torch": "2.7",
        "seconds": 5.0,
        "peak": 300000,
        "outputs": outputs,
        "proof": proof,
        "job": req["job"],
        "request": seal.digest(path / "request.json"),
    }
    for entry in proof["epochs"]:
        entry["scale"] = 256
    return path, p, req, record


def test_check_all_four_update_streams_and_strictly_reload_paths(job):
    path, p, _req, record = job
    result = seal.verify(*job)
    assert result["updates"] == 6
    assert result["local_initial_match"] and result["branch"] == record["proof"]["branch"]
    arm = "wide_delta"
    student = seal.read_student(path / (arm + ".pt"), arm, p, "d" * 64, result["outputs"][arm])
    assert not student.training and all(not t.requires_grad for t in student.parameters())
    original = worker.initial(p)
    assert not torch.equal(
        student.change.layers[0].qkv.weight, original.change.layers[0].qkv.weight
    )
    assert record["outputs"] == result["outputs"]


@pytest.mark.parametrize(
    "change",
    [
        "misnamed",
        "tag",
        "request",
        "layers",
        "parameters",
        "shape",
        "initial",
        "same_weights",
        "state",
        "count",
        "permutation",
        "order",
        "missing",
        "loss",
        "scale",
        "no_updates",
        "wrong_loss",
        "backoff",
        "budget",
        "nonfinite",
    ],
)
def test_prune_incomplete_or_mixed_runs(change, job):
    root, p, _req, info = job
    proof = info["proof"]
    arm = "wide_delta"
    first = proof["epochs"][0]
    output = info["outputs"]
    if change == "misnamed":
        info["job"] = "f" * 32
    elif change == "tag":
        (root / "continued_level.pt").write_bytes((root / "wide_delta.pt").read_bytes())
        output["continued_level"] = copy.deepcopy(output[arm])
    elif change == "request":
        (root / "request.json").write_text("{}")
    elif change == "layers":
        p["design"]["layers"] += 1
    elif change == "parameters":
        proof["trainable"] += 1
    elif change in ("shape", "nonfinite", "initial"):
        model = worker.initial(p)
        values = model.state_dict()
        name = "change.norm.weight"
        if change == "shape":
            values[name] = values[name][1:]
        elif change == "nonfinite":
            values[name].fill_(torch.nan)
        path = root / (arm + ".pt")
        torch.save({"arm": arm, "plan": "d" * 64, "weights": values}, path)
        output[arm] = {"file": seal.digest(path), "state": worker.core.state_digest(values)}
    elif change == "same_weights":
        output[arm]["state"] = output["wide_level"]["state"]
    elif change == "state":
        output[arm]["state"] = "0" * 64
    elif change == "count":
        proof["windows"] -= 1
    elif change == "permutation":
        proof["permutation"] = "0" * 64
    elif change == "order":
        first["order"] = proof["epochs"][1]["order"]
    elif change == "missing":
        del first["loss"][arm]
    elif change == "loss":
        first["loss"][arm][1] = float("nan")
    elif change == "scale":
        first["scale"] = 128
    elif change == "no_updates":
        proof["updates"] = 0
    elif change == "wrong_loss":
        first["loss"][arm][0] += 0.12
    elif change == "backoff":
        proof["backoffs"] = [1] * 5
    elif change == "budget":
        info["seconds"] = 1 + p["optimizer"]["clock_cap_s"]
    with pytest.raises(ValueError):
        seal.verify(*job)
