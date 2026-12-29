import json
import math

import pytest
import torch

from scripts import run_v6_gated as job


def inputs():
    return {
        "n": 5778,
        "frames": 779792,
        "packs": {"features_000.npz": "a" * 64, "features_001.npz": "b" * 64},
    }


@pytest.fixture
def assets():
    return {k: "e" * 64 for k in job.ASSETS}


def test_remote_input_files_are_allowlisted(assets):
    req = job.request(inputs(), assets, "c" * 32)
    assert req["shards"] == ["features_000.npz", "features_001.npz"]
    assert req["files"] == assets | inputs()["packs"]
    assert set(assets) == {
        "adaptive_s2s/chunk_teacher.py",
        "adaptive_s2s/gated_wave.py",
        "scripts/v6_chunk_gpu.py",
        "v6_gated_gpu.py",
        "plan.json",
    }
    assert "labels" not in json.dumps(req)
    assert "speaker" not in json.dumps(req)


@pytest.mark.parametrize(
    "bad",
    [
        {"n": 5800},
        {"frames": 779790},
        {"packs": {"features_001.npz": "a" * 64}},
        {"packs": {"features_000.npz": "b" * 62}},
        {"packs": {"../../other": "e" * 64}},
        {"packs": {}},
    ],
)
def test_refuse_partial_or_unsanctioned_pack(bad, assets):
    with pytest.raises(ValueError):
        job.request(inputs() | bad, assets, "c" * 32)


def test_request_is_tied_to_whitelisted_executable(assets):
    with pytest.raises(ValueError):
        job.request(inputs(), assets | {"answer.txt": "0" * 64}, "a" * 32)
    with pytest.raises(ValueError):
        job.request(inputs(), assets, "012")


def test_exact_coverage_and_replay_required(tmp_path):
    cfg = job.design()
    settings = cfg["training"]
    n = 5778
    name = "c" * 32
    folder = tmp_path / name
    folder.mkdir()
    torch.save({"x": torch.ones(9059712)}, folder / "adapter.pt")
    (folder / "request.json").write_text("{}")

    def stage(epochs):
        return {
            "updates": math.ceil(n / 16) * epochs,
            "examples": n * epochs,
            "loss": [0.123] * epochs,
            "backoffs": 0,
        }

    receipt = {
        "job": name,
        "request": job.digest(folder / "request.json"),
        "replay": "all_taps_equal",
        "adapter": job.digest(folder / "adapter.pt"),
        "seconds": 1000,
        "peak": 7712,
        "device": "Tesla T4",
        "training": {
            "parameters": 9059712,
            "position": stage(1),
            "full": stage(settings["epochs"]),
        },
    }
    job.validate(receipt, name, folder, cfg)
    for bad in [
        {"job": "e" * 32},
        {"seconds": 8500},
        {"peak": 0},
        {"device": "CPU"},
        {"adapter": "a" * 64},
        {"replay": "skipped"},
    ]:
        with pytest.raises(ValueError):
            job.validate(receipt | bad, name, folder, cfg)
    for phase in ("position", "full"):
        for bad in [
            {"updates": 0},
            {"loss": [float("nan")] * len(receipt["training"][phase]["loss"])},
            {"examples": 1},
            {"backoffs": -1},
        ]:
            metrics = receipt["training"]
            with pytest.raises(ValueError):
                job.validate(
                    receipt | {"training": metrics | {phase: metrics[phase] | bad}},
                    name,
                    folder,
                    cfg,
                )


def test_false_shape_with_correct_total_rejected(tmp_path):
    path = tmp_path / "adapter.pt"
    torch.save({"x": torch.zeros(9059712)}, path)
    with pytest.raises(ValueError):
        job.check_keys(path)
