import copy
import json
import runpy
from pathlib import Path

import numpy as np
import pytest
import torch

from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
from scripts import run_v6_adaptation as launch
from scripts import v6_adaptation_gpu as gpu
from scripts.v6_cache import digest


def metric(folder):
    module = runpy.run_path(str(launch.export(folder)))
    return tuple(module[name] for name in ("calibrate", "calibrated", "risk"))


def sample():
    n = 64
    rng = np.random.default_rng(26)
    ticks = rng.integers(4, 14, n)
    y = np.tile(np.arange(4), n // 4)
    return {
        "ticks": ticks,
        "classes": np.tile([6, 8, 8, 6], n // 4),
        "train": np.arange(n) < n // 2,
        "y": y,
        "votes": np.eye(8, dtype=np.float32)[y] * 0.9 + 0.1 / 8,
        "frames": rng.integers(-64, 64, (4 * ticks.sum(), 42), dtype=np.int8),
    }


def test_upload_strips_ids_teacher_and_unrelated_hashes(tmp_path):
    path = tmp_path / "input.npz"
    record = sample()
    np.savez(path, **record, ids=["x"], teacher=np.ones((64, 768)), sha="source")
    out = tmp_path / "examples.npz"
    assert launch.examples(path, out) == {"train": 32, "validation": 32}
    with np.load(out) as z:
        assert set(z.files) == set(record)
        for k, v in record.items():
            np.testing.assert_array_equal(z[k], v)
    first = digest(out)
    launch.examples(path, out)
    assert digest(out) == first


def test_source_fragments_must_be_complete(tmp_path):
    path = tmp_path / "weights.pt"
    path.write_bytes(b"unique123")
    expected = digest(path)
    path.unlink()
    (tmp_path / "weights.pt.part000").write_bytes(b"unique")
    last = tmp_path / "weights.pt.part002"
    last.write_bytes(b"123")
    with pytest.raises(ValueError, match="fragments"):
        gpu.restore(tmp_path, path.name, expected)
    last.rename(tmp_path / "weights.pt.part001")
    gpu.restore(tmp_path, path.name, expected)
    assert path.read_bytes() == b"unique123"
    with pytest.raises(ValueError, match="identity"):
        gpu.restore(tmp_path, path.name, "wrong")


def test_exported_development_metric_matches_local(tmp_path):
    from v6_evaluate import calibrate, calibrated

    from scripts.v6_transfer_fit import risk

    verify, mix, cost = metric(tmp_path)
    votes = sample()["votes"].astype(float)
    corpus = np.repeat(["cremad", "ravdess"], 32)
    a = 0.9 * votes
    b = 1.1 * votes + np.random.default_rng(3).normal(size=a.shape)
    result = verify(a, b, votes, corpus)
    assert result == calibrate(a, b, votes, corpus)
    logits = mix(a, b, result)
    np.testing.assert_array_equal(logits, calibrated(a, b, result))
    assert cost(logits, votes, corpus) == risk(logits, votes, corpus)


def synthetic_validation(tmp_path):
    functions = metric(tmp_path)
    votes = sample()["votes"].astype(float)
    corpus = np.repeat(["cremad", "ravdess"], 32)
    rng = np.random.default_rng(136)
    logits = np.stack(
        [
            np.stack(
                (
                    votes * 2 + rng.normal(0, s, votes.shape),
                    votes * 2 + rng.normal(0, s, votes.shape),
                ),
                axis=1,
            )
            for s in (1.25, 0.85, 0.85)
        ]
    ).astype(np.float32)
    logits[-1] = logits[1]
    grid = []
    for i, batch in enumerate(logits):
        a, b = batch.astype(float).swapaxes(0, 1)
        config = functions[0](a, b, votes, corpus)
        ce = functions[2](functions[1](a, b, config), votes, corpus)
        grid.append(
            {
                "epoch": i,
                "training": 0.8 if i else None,
                "calibration": config,
                "loss": ce,
            }
        )
    report = {"grid": grid, "selected": 1, "permutations": ["first", "second"]}
    return report, logits, grid[0]["loss"], {"epochs": 2}, functions, votes, corpus


def test_selection_keeps_first_lowest_epoch_and_recalculates_loss(tmp_path):
    args = synthetic_validation(tmp_path)
    assert launch.validate_grid(*args) == args[0]["grid"][1]
    wrong = copy.deepcopy(args[0])
    wrong["selected"] = 2
    with pytest.raises(ValueError, match="epoch"):
        launch.validate_grid(wrong, *args[1:])
    wrong = copy.deepcopy(args[0])
    wrong["grid"][0]["calibration"]["bias"][3] += 0.1
    with pytest.raises(ValueError, match="mismatch"):
        launch.validate_grid(wrong, *args[1:])
    args[1][0] = np.inf
    with pytest.raises(ValueError, match="Incomplete"):
        launch.validate_grid(*args)


@pytest.mark.parametrize("mode", ["all", "readout"])
def test_complete_release_only_restores_expected_keys(tmp_path, mode):
    model = StreamingAffect(EncoderConfig(width=16, layers=2))
    settings = launch.SPEC["train"]
    parent = {"config": vars(model.cfg), "weights": model.state_dict()}
    chosen = {
        "epoch": 0,
        "calibration": {"bias": [0.0] * 8, "temperature": 1, "listener_weight": 0.5},
    }
    snap = {
        "config": vars(model.cfg) | {"dropout": settings["dropout"]},
        "weights": {
            k: v
            for k, v in parent["weights"].items()
            if mode == "all" or k.split(".")[0] in settings["groups"][mode]
        },
        "calibration": chosen["calibration"],
    }
    path = tmp_path / "candidate.pt"
    torch.save(snap, path)
    result, params = launch.complete(path, parent, mode, chosen, digest(path), settings)
    model.load_state_dict(result["weights"], strict=True)
    assert params == sum(
        p.numel()
        for k, p in model.named_parameters()
        if k.split(".")[0] in settings["groups"][mode]
    )
    snap["weights"]["center"] = torch.ones_like(model.center)
    torch.save(snap, path)
    with pytest.raises(ValueError):
        launch.complete(path, parent, mode, chosen, digest(path), settings)


def test_plan_locks_mode_and_seed_cross_product():
    assert len(set(launch.keys())) == 16
    assert (
        json.loads(Path("experiments/encoder_v6/italian_plan.json").read_bytes())[
            "zero_shot"
        ]["stages"]["adaptation"]
        == launch.SPEC["models"]
    )
