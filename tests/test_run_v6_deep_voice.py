import json
from copy import deepcopy

import pytest
import torch

from scripts import run_v6_deep_voice as launch
from scripts import v6_deep_voice_gpu as gpu

JOB = "ab" * 16
DIGEST = "a" * 64


def manifest():
    shards = {f"features_{i:03}.npz": DIGEST for i in range(48)}
    items = {"n": 5778, "frames": 779792, "packs": shards}
    return items, {k: DIGEST for k in gpu.ASSETS}


def test_only_public_minimal_bundle():
    req = launch.request(*manifest(), JOB)
    assert req["shards"] == list(manifest()[0]["packs"])
    assert set(req["files"]) == set(manifest()[0]["packs"]) | gpu.ASSETS
    assert "speaker" not in json.dumps(req)
    assert all(not k.endswith((".csv", ".wav")) for k in req["files"])
    assert req["files"]["prefix.pt"] == DIGEST
    assert req["files"]["orders.npz"] == DIGEST


@pytest.mark.parametrize(
    "error",
    [
        "clips",
        "gaps",
        "wrong_job",
        "extra",
        "digest",
        "sha",
        "too_many",
        "no_teacher",
        "incomplete",
    ],
)
def test_invalid_assets(error):
    meta, assets = manifest()
    job = JOB
    if error == "clips":
        meta["n"] += 1
    elif error == "gaps":
        del meta["packs"]["features_037.npz"]
    elif error == "wrong_job":
        job = "not_an_id"
    elif error == "extra":
        assets["input/ids.json"] = DIGEST
    elif error == "digest":
        meta["packs"]["features_012.npz"] = "no"
    elif error == "sha":
        assets["orders.npz"] = "z" * 64
    elif error == "too_many":
        meta["packs"]["features_048.npz"] = DIGEST
    elif error == "no_teacher":
        del assets["prefix.pt"]
    else:
        meta["frames"] = 512
    with pytest.raises(ValueError):
        launch.request(meta, assets, job)


def test_parameter_key_range_and_number():
    schema = launch.schema()
    assert len(schema) > 100
    assert sum(t.numel() for t in schema.values()) == 2396352
    assert {int(n.split(".")[1]) for n in schema} == set(range(16, 24))
    assert all(n.startswith("blocks.") and not n.endswith("q.weight") for n in schema)


def receipt():
    trial = {
        "parameters": 2396352,
        "initial": DIGEST,
        "updates": 2172,
        "examples": 34668,
        "paired_groups": 17328,
        "backoffs": 0,
        "exposure": "3" * 64,
        "loss": [0.1] * 6,
        "matching": [0.1] * 6,
        "supervised": [0.0] * 6,
    }
    data = {}
    for i, name in enumerate(gpu.ARMS):
        item = deepcopy(trial)
        item["final"] = str(i) * 64
        item["head"] = 0 if i == 2 else 20488
        if i < 2:
            item.update(head_initial=DIGEST, supervised=[1.0] * 6, loss=[0.3] * 6)
        data[name] = item
    return data


def test_exposure_and_training_gate():
    launch.validate_runs(receipt(), launch.design())


@pytest.mark.parametrize(
    "field,bad",
    [
        ("loss", [1.0] * 6),
        ("loss", [float("nan")] * 6),
        ("backoffs", -1),
        ("updates", 2171),
        ("examples", 5778),
        ("exposure", "d" * 64),
        ("paired_groups", 0),
        ("initial", "0" * 64),
        ("final", "2" * 64),
        ("matching", []),
        ("supervised", [float("inf")] * 6),
        ("parameters", 20488),
        ("head", 0),
        ("head_initial", "7" * 64),
    ],
)
def test_invalid_runs(field, bad):
    data = receipt()
    data["pair"][field] = bad
    with pytest.raises(ValueError):
        launch.validate_runs(data, launch.design())


def test_adapter_cannot_carry_classifier(tmp_path):
    path = tmp_path / "bad.pt"
    torch.save({"head.weight": torch.zeros(8, 2048)}, path)
    with pytest.raises(ValueError):
        launch.check_adapter(path, receipt()["pair"])
