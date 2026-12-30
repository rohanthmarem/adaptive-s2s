import json
import math

import pytest

from scripts import run_v6_perceived_voice as stage
from scripts import v6_perceived_voice_gpu as gpu


def fake():
    return {
        key: {
            "initial": "a" * 64,
            "head_initial": "b" * 64,
            "final": str(i) * 64,
            "exposure": "c" * 64,
            "examples": 34668,
            "updates": 2172,
            "paired_groups": 17328,
            "parameters": 2396352,
            "head": 40976,
            "backoffs": 0,
            "loss": [0.55] * 6,
            "supervised": [1.0] * 6,
            "matching": [0.2] * 6,
        }
        for i, key in enumerate(gpu.ARMS)
    }


def test_shared_geometry_and_exposure():
    design = stage.design()
    assert sum(math.prod(x) for x in stage.prior.schema().values()) == 2396352
    assert stage.gpu.PLAN_SHA == stage.data.PLAN_SHA
    assert stage.ASSETS.keys() | {"orders.npz", "prefix.pt"} == gpu.ASSETS
    assert [p for p in stage.ASSETS.values() if not p.is_file()] == []
    stage.validate_runs(fake(), design)


@pytest.mark.parametrize(
    "field,value",
    [
        ("examples", 34666),
        ("examples", 34668.0),
        ("paired_groups", 17334),
        ("updates", 2171),
        ("head", 20488),
        ("parameters", 2396351),
        ("backoffs", -1),
        ("backoffs", 9000),
        ("loss", [0.55] * 5),
        ("loss", [0.53] * 6),
        ("loss", [float("inf")] * 6),
        ("matching", [-0.1] * 6),
        ("supervised", [0.0] * 6),
        ("supervised", [float("nan")] * 6),
        ("initial", "1" * 64),
        ("final", "2" * 64),
        ("final", "b" * 20),
        ("exposure", "d" * 64),
        ("head_initial", "e" * 64),
    ],
)
def test_unequal_or_incomplete_trials_fail(field, value):
    trials = fake()
    trials["individual"][field] = value
    with pytest.raises(ValueError):
        stage.validate_runs(trials, stage.design())


def test_missing_baseline():
    trials = fake()
    del trials["assigned"]
    with pytest.raises(ValueError):
        stage.validate_runs(trials, stage.design())


def test_wire_payload_only_contains_approved_assets():
    proof = {
        "packs": {f"features_{i:03}.npz": "2" * 64 for i in range(48)},
        "n": 5778,
        "frames": 779792,
    }
    job = "7" * 32
    files = {k: "f" * 64 for k in gpu.ASSETS} | {"plan.json": stage.data.PLAN_SHA}
    req = stage.request(proof, files, job)
    assert list(req["shards"]) == list(proof["packs"])
    assert set(req["files"]) == gpu.ASSETS | set(proof["packs"])
    assert req == json.loads(json.dumps(req))
    for bad in [
        files | {"plan.json": "f" * 64},
        files | {"orders.npz": "not a digest"},
        files | {"ids.npz": "a" * 64},
        {k: v for k, v in files.items() if k != gpu.PROGRAM},
    ]:
        with pytest.raises(ValueError):
            stage.request(proof, bad, job)
    with pytest.raises(ValueError):
        stage.request(proof, files, "0" * 33)
    with pytest.raises(ValueError):
        stage.request(proof | {"n": 1}, files, job)
