import copy
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from adaptive_s2s import crosswave as wave
from scripts import run_v6_crosswave as launch
from scripts import v6_crosswave_gpu as gpu
from scripts import v6_gated_gpu as wf


@pytest.fixture
def teacher():
    torch.manual_seed(191)
    shape = wave.Geometry(
        stem=8, width=16, heads=4, groups=2, kernel=8, taps=(1, 2, 3, 4), rank=2
    )
    return wave.Context(shape).eval().requires_grad_(False)


@pytest.fixture
def layout():
    return gpu.shapes(width=16, stem=8, rank=2, groups=2, depth=4, kernel=8)


@pytest.fixture
def cfg(layout):
    return {
        **gpu.SETTINGS,
        "batch": 3,
        "epochs": 2,
        "expected_parameters": sum(math.prod(s) for s in layout.values()),
    }


@pytest.fixture
def samples():
    torch.manual_seed(192)
    return [torch.randn(4 * n, 8).half() for n in (1, 2, 3, 4, 3, 5, 4)]


def test_fixed_full_rank_adapter_layout():
    with torch.device("meta"):
        teacher = wave.Context().eval().requires_grad_(False)
        model = wave.convert(teacher)
    manifest = gpu.shapes()
    assert len(manifest) == 292
    assert len([k for k in manifest if k.endswith(".up.weight")]) == 108
    assert sum(math.prod(size) for size in manifest.values()) == 13385984
    assert manifest == {k: tuple(p.shape) for k, p in model.named_parameters() if p.requires_grad}
    assert sum(p.numel() for p in teacher.parameters()) == 367960064


def test_complete_wf_fit_replays_without_changing_teacher(teacher, samples, cfg, layout, tmp_path):
    before = copy.deepcopy(teacher.state_dict())
    model, result = gpu.fit(teacher, samples, cfg)
    assert result["position"]["examples"] == 7
    assert result["position"]["updates"] == 3
    assert result["full"]["examples"] == 14
    assert result["full"]["updates"] == 6
    assert result["parameters"] == cfg["expected_parameters"]
    assert all(torch.equal(t, before[k]) for k, t in teacher.state_dict().items())
    path = tmp_path / "adapter.pt"
    gpu.save(path, model, layout)
    launch.check_adapter(path, gpu.digest(path), layout)
    gpu.replay(path, teacher, model, samples, layout)
    with pytest.raises(FileExistsError):
        gpu.save(path, model, layout)
    another, second = gpu.fit(teacher, samples, cfg)
    assert result == second
    saved = torch.load(path, map_location="cpu", weights_only=True)
    assert all(torch.equal(t, saved[k]) for k, t in another.adaptation().items())
    saved["blocks.0.q.up.weight"].add_(0.01)
    changed = tmp_path / "different.pt"
    with changed.open("xb") as stream:
        torch.save(saved, stream)
    with pytest.raises(ValueError, match="tensor changed"):
        gpu.replay(changed, teacher, model, samples, layout)


def test_first_failed_phase_blocks_context_and_bad_teacher_never_starts(
    teacher, samples, cfg, monkeypatch
):
    calls = []

    def incomplete(model, source, values, settings, preliminary):
        calls.append(preliminary)
        return {"updates": 1, "examples": 3, "loss": [0.04], "backoffs": 0}

    monkeypatch.setattr(wf, "train_phase", incomplete)
    with pytest.raises(ValueError, match="parameter count"):
        gpu.fit(teacher, samples, {**cfg, "expected_parameters": 1})
    assert not calls
    with pytest.raises(ValueError, match="Incomplete"):
        gpu.fit(teacher, samples, cfg)
    assert calls == [True]
    with pytest.raises(ValueError):
        gpu.fit(teacher.train(), samples, cfg)
    assert calls == [True]


def test_nonfinite_data_stops_real_position_phase(teacher, samples, cfg):
    samples[0][0, 0] = torch.nan
    with pytest.raises((ValueError, FloatingPointError)):
        gpu.fit(teacher, samples, cfg)


@pytest.mark.parametrize("error", ["zero", "nan", "half", "missing", "extra", "shape", "order"])
def test_local_and_remote_reject_malformed_torch_archive(tmp_path, error):
    expected = {"a.up.weight": (4, 3), "b": (3,)}
    tensors = {key: torch.ones(size) for key, size in expected.items()}
    if error == "zero":
        tensors["a.up.weight"].zero_()
    elif error == "nan":
        tensors["b"][0] = torch.nan
    elif error == "half":
        tensors["b"] = tensors["b"].half()
    elif error == "missing":
        tensors.pop("b")
    elif error == "extra":
        tensors["c"] = torch.ones(1)
    elif error == "order":
        tensors = dict(reversed(tensors.items()))
    else:
        tensors["a.up.weight"] = tensors["a.up.weight"].view(3, 4)
    with pytest.raises(ValueError):
        gpu.check_values(tensors, expected)
    path = tmp_path / "invalid.pt"
    with path.open("xb") as stream:
        torch.save(tensors, stream, pickle_protocol=2)
    with pytest.raises(ValueError):
        launch.check_adapter(path, gpu.digest(path), expected)


def test_real_tensor_manifest_with_long_pickle_indices(tmp_path):
    layout = gpu.shapes(width=16, stem=8, rank=2, groups=2, depth=18, kernel=8)
    values = {k: torch.ones(size) for k, size in layout.items()}
    path = tmp_path / "full.pt"
    with path.open("xb") as stream:
        torch.save(values, stream, pickle_protocol=2)
    launch.check_adapter(path, gpu.digest(path), layout)
    with pytest.raises(ValueError, match="Changed"):
        launch.check_adapter(path, "a" * 64, layout)


def test_failed_input_receipt_retained_without_starting_gpu(tmp_path):
    gpu.store(tmp_path / "request.json", {"job": "a" * 32, "files": {}})
    with pytest.raises(ValueError, match="fields"):
        gpu.run(tmp_path, "a" * 32)
    path = tmp_path / "results" / "receipt.json"
    assert gpu.load(path) == {"stage": "inputs", "error": "ValueError"}
    with pytest.raises(ValueError, match="fresh"):
        gpu.run(tmp_path, "a" * 32)
    assert gpu.load(path)["stage"] == "inputs"


def test_pretrained_checks_fixed_revision_and_refuses_bad_payload(monkeypatch, tmp_path):
    import huggingface_hub

    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        path = Path(kwargs["local_dir"]) / kwargs["filename"]
        path.write_bytes(b"synthetic")
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    with pytest.raises(ValueError, match="Wrong size"):
        gpu.pretrained(tmp_path / "base")
    assert [item["filename"] for item in calls] == ["config.json"]
    for item in calls:
        assert item["token"] is False
        assert item["revision"] == "35eaea9a0ed0f97592277d79208e40ab8917d1e3"
        assert item["repo_id"] == "facebook/wav2vec2-xls-r-1b"


def test_remote_numeric_pack_checks_fail_before_fit(tmp_path):
    from scripts.v6_chunk_gpu import read_pack

    file = tmp_path / "features_000.npz"
    good = {"frames": np.ones((8, 512), np.float16), "lengths": np.array([4, 4], np.int64)}
    np.savez(file, **good)
    assert [x.shape for x in read_pack(file)] == [(4, 512), (4, 512)]
    for extra in (
        {"frames": np.full((8, 512), np.nan, np.float16)},
        {"lengths": np.array([3, 5])},
        {"frames": np.zeros((8, 512), np.float32)},
        {"raw": np.zeros((1280,), np.float32)},
    ):
        np.savez(file, **(good | extra))
        with pytest.raises(ValueError):
            read_pack(file)
