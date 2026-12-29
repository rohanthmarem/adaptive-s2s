from __future__ import annotations

import numpy as np
import pytest
import torch

from scripts import run_v6_long_speech as job

ID = "f" * 32


def receipt():
    return {
        "job": ID,
        "request": "5" * 64,
        "device": "Tesla T4",
        "n": 280,
        "ticks": 104299,
        "witness": [0, 139, 279],
        "full_repeat": [0.0] * 3,
        "outputs": {"hidden.npz": "d" * 64, "witness.npz": "b" * 64},
        "torch": "2.11.0+cu128",
        "numpy": "2.0.0",
        "seconds": 410.0,
        "setup": 40.1,
        "peak": 4_500_000_000,
    }


def test_accept_only_controlled_t4():
    job.validate(receipt(), ID, "5" * 64, 104299)


@pytest.mark.parametrize(
    ("k", "v"),
    [
        ("device", "cpu"),
        ("job", "a" * 32),
        ("request", "6" * 64),
        ("seconds", -1),
        ("seconds", 2300),
        ("setup", 412),
        ("peak", 0),
        ("peak", 18000000000),
        ("ticks", 104300),
        ("n", 281),
        ("witness", [0, 1, 2]),
        ("full_repeat", [0, 0, 1e-6]),
        ("full_repeat", [0, 0]),
        ("outputs", {}),
        ("numpy", ""),
        ("torch", None),
        ("hidden", "other"),
    ],
)
def test_bad_gpu_evidence(k, v):
    with pytest.raises(ValueError):
        job.validate(receipt() | {k: v}, ID, "5" * 64, 104299)


def test_avoids_model_labels_and_raw_recordings():
    assert set(job.assets()) == job.gpu.ASSETS
    assert len(job.gpu.PACKS) == 28
    assert all(name.endswith((".py", ".pt", ".json")) or name == "LICENSE" for name in job.assets())
    assert {k for k in job.assets() if k.endswith(".pt")} == {"prefix.pt", "pair.pt"}
    assert not set(job.assets()) & {
        "inputs.json",
        "train.json",
        "data.csv",
        "reference.wav",
        "vab.csv",
        "metadata.json",
    }


@pytest.mark.parametrize("name", [".", "../test", "c" * 31, "E" * 32, 1, None, "a" * 64])
def test_unsafe_job(name):
    with pytest.raises(ValueError):
        job.folder(name)


@pytest.mark.parametrize("file", ["extra", "empty", "symlink", "wrong", "duplicate"])
def test_corrupt_remote_witness(tmp_path, file):
    path = tmp_path / "witness.npz"
    values = {name: np.zeros((3, 2048), np.float32) for name in job.gpu.NAMES}
    if file == "extra":
        values["labels"] = np.ones(10, np.int32)
    if file == "empty":
        values.clear()
    if file == "duplicate":
        values.pop("raw16")
        values["other"] = next(iter(values.values()))
    np.savez(path, **values)
    sha = job.digest(path)
    if file == "symlink":
        path.rename(tmp_path / "other.npz")
        path.symlink_to(tmp_path / "other.npz")
    with pytest.raises(ValueError):
        job.load(path, sha if file != "wrong" else "3" * 64)


def test_cpu_check_reads_only_witnesses_and_called_in_order(monkeypatch):
    markers = []

    def path_for(root, lengths):
        k = job.gpu.PACKS.index(root.name)
        assert lengths == list(range(k * 10 + 1, k * 10 + 11))
        return [np.full((300, 1), v, dtype=np.float16) for v in lengths]

    monkeypatch.setattr(job.gpu, "unpack", path_for)

    def dummy(nets, frames, device):
        markers.append((frames.shape, device, float(frames[0, 0])))
        return {k: np.zeros(2048, np.float32) for k in job.gpu.NAMES}

    monkeypatch.setattr(job.gpu, "encode", dummy)
    proof = {name: np.zeros((3, 2048), np.float32) for name in job.gpu.NAMES}
    assert job.confirm({}, proof, list(range(1, 281))) == 0
    assert markers == [((128, 1), "cpu", float(v)) for v in (1, 140, 280)]
    proof["raw4"][2, 2] = 0.004
    with pytest.raises(ValueError):
        job.confirm({}, proof, list(range(1, 281)))


def test_superposition_has_no_future_or_cross_branch_contamination(monkeypatch):
    import dataclasses

    from adaptive_s2s import gated_wave as w

    small = dataclasses.replace(job.gpu.SHAPE, stem=8, width=8, heads=2, groups=2, kernel=4, rank=2)
    with torch.random.fork_rng():
        torch.manual_seed(741)
        source = w.GatedContext(small, causal=False).requires_grad_(False).eval()
        state = source.state_dict()
        before = {k: v.clone() for k, v in state.items()}

        def teacher(s, shape):
            net = w.GatedContext(shape, causal=False)
            net.load_state_dict({k: s[k] for k in net.state_dict()}, assign=True)
            return net.eval().requires_grad_(False)

        monkeypatch.setattr(job.gpu, "SHAPE", small)
        monkeypatch.setattr(w.GatedContext, "from_ssl", staticmethod(teacher))

        def parameters(part):
            train = w.convert(source)
            return {
                k: torch.randn_like(p) * 0.01
                for k, p in train.named_parameters()
                if p.requires_grad
                and (k.startswith("blocks.") and int(k.split(".")[1]) >= 16) == part
            }

        prefix = parameters(False)
        first = job.gpu.models(state, prefix, parameters(True), "cpu")
        x = torch.randn(1, 24, 8)
        with torch.inference_mode():
            a = first["adapted"](x)
            second = job.gpu.models(state, prefix, parameters(True), "cpu")
            b = second["adapted"](x)
            assert all(torch.equal(a[i], b[i]) for i in (0, 1, 2))
            assert not torch.equal(a[3], b[3])
            assert all(torch.equal(before[k], v) for k, v in state.items())
            assert all(
                torch.equal(x, y) for x, y in zip(first["raw"](x), second["raw"](x), strict=True)
            )


@pytest.mark.parametrize(
    "invalid",
    [
        "id",
        "order",
        "pack",
        "contents",
        "samples",
        "dtype",
        "ticks",
        "clock",
        "size",
        "payload",
        "tuning",
        None,
    ],
)
def test_frozen_job(tmp_path, monkeypatch, invalid):
    import json
    import shutil
    from pathlib import Path

    plan = json.loads(job.data.DESIGN.read_bytes())
    if invalid == "clock":
        plan["execution"]["cpu_replay_ticks"] = 128
    if invalid == "tuning":
        plan["inference"]["train"] = "fit"
    root = tmp_path
    files = {}
    for name in job.gpu.ASSETS | set(job.gpu.PACKS):
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if name == "plan.json":
            dest.write_text(json.dumps(plan))
        elif name == job.gpu.PROGRAM:
            shutil.copyfile(Path(job.gpu.__file__), dest)
        else:
            dest.write_text("fixture")
        files[name] = job.digest(dest)
    req = {
        "job": ID,
        "n": 280,
        "ticks": 560,
        "samples": [2500] * 280,
        "order": "f" * 64,
        "files": files,
    }
    if invalid == "id":
        req["job"] = "1" * 32
    if invalid == "order":
        req["order"] = "unsafe"
    if invalid == "size":
        req["n"] = 279
    if invalid == "ticks":
        req["ticks"] = 561
    if invalid == "pack":
        files.pop(job.gpu.PACKS[-1])
    if invalid == "contents":
        (root / "prefix.pt").write_text("corrupt")
    if invalid == "samples":
        req["samples"].pop()
    if invalid == "dtype":
        req["samples"][0] = True
    if invalid == "payload":
        files["labels.json"] = "a" * 64
    (root / "request.json").write_text(json.dumps(req))
    if invalid is None:
        assert job.gpu.configuration(root, ID) == req
    else:
        with pytest.raises(ValueError):
            job.gpu.configuration(root, ID)
