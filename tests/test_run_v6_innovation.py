import json
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
from scripts import run_v6_innovation as run
from scripts import v6_innovation_gpu as gpu


def toy(tmp_path):
    model = StreamingAffect(EncoderConfig(features=6, width=16, layers=3, heads=2, kernel=3))
    frozen = tmp_path / "frozen.pt"
    torch.save(
        {
            "config": asdict(model.cfg),
            "weights": model.state_dict(),
            "transcript": "not allowed",
            "metadata": [13],
        },
        frozen,
    )
    return model, frozen


def test_only_registered_numeric_arrays_and_stripped_frozen_encoders(tmp_path):
    m, src = toy(tmp_path)
    stripped = tmp_path / "continued.pt"
    a = run.export(src, stripped, run.digest(src), 16, 3, 6)
    assert a == run.export(src, stripped, run.digest(src), 16, 3, 6)
    assert set(torch.load(stripped, map_location="cpu", weights_only=True)) == {"config", "weights"}
    assert gpu.core.state_digest(m.state_dict()) == a["state"]
    x = torch.randn(1, 8, 6)
    y = gpu.read_parent(stripped, a)
    assert torch.equal(y.encode(x)[0], m.eval().encode(x)[0])
    assert not y.training and not any(p.requires_grad for p in y.parameters())
    with pytest.raises(ValueError):
        run.export(src, stripped, "a" * 64, 16, 3, 6)
    with pytest.raises(ValueError):
        run.export(src, stripped, run.digest(src), 32, 3, 6)
    with pytest.raises(ValueError):
        gpu.read_parent(stripped, a | {"state": "a" * 64})
    stripped.write_bytes(src.read_bytes())
    with pytest.raises(ValueError):
        run.export(src, stripped, run.digest(src), 16, 3, 6)


def test_no_anchors_private_material_evaluation_or_different_shards():
    plan = run.design()
    source = plan["source"]
    assert set(run.modules()) == {
        "adaptive_s2s/" + k + ".py"
        for k in ("streaming_affect", "innovation", "resolution", "resolution_loss")
    } | {"v6_resolution_gpu.py", "v6_innovation_gpu.py"}
    names = run.allowlist(plan)
    assert len(names) == source["shards"] + 10
    assert "guided_medium232.pt" not in names
    assert not any("test" in n or "dev" in n or "speech.wav" in n for n in names)
    assert {p for p in names if p.endswith(".pt")} == {"continued.pt", "wide.pt"}
    assert {p for p in names if p.endswith(".npz")} == {f"ssl_{i:03d}.npz" for i in range(99)}
    for invalid in ({"votes.csv"}, set(), {"../ssl_000.npz"}):
        with pytest.raises(ValueError):
            run.manifest(
                "a" * 32, {k: "b" * 64 for k in ((names - {"ssl_000.npz"}) | invalid)}, plan
            )


def test_local_wrapper_limits_downloads(monkeypatch, tmp_path):
    target = tmp_path / "path"

    def assemble(temp, dest, prefix, worker, sources, req, *, timeout):
        assert worker == "v6_innovation_gpu.py" and prefix == "innovation" and timeout == 20300
        return [
            "colab-pool",
            "run",
            "--account",
            "auto",
            "--download",
            f"/content/results:{dest}",
            "--download-on-fail",
        ]

    monkeypatch.setattr(run.remote, "assemble", assemble)
    cmd = run.command(tmp_path, target, {}, {})
    assert cmd.count("--download") == 5
    assert {
        Path(cmd[i + 1].split(":")[0]).name for i, item in enumerate(cmd) if item == "--download"
    } == {"receipt.json", *(k + ".pt" for k in gpu.ARMS)}


def test_remote_packet_rejects_unregistered_fields_before_execution(tmp_path):
    _, src = toy(tmp_path)
    spec = run.export(src, tmp_path / "continued.pt", run.digest(src), 16, 3, 6)
    (tmp_path / "wide.pt").write_bytes((tmp_path / "continued.pt").read_bytes())
    raw = b"registered"
    h = gpu.core
    for name in ["ssl_000.npz", "v6_innovation_gpu.py"]:
        (tmp_path / name).write_bytes(raw)
    sha = h.digest(tmp_path / "ssl_000.npz")
    (tmp_path / run.PLAN.name).write_text(json.dumps({"source": {"shards": 1, "windows": 1}}))
    orig = {
        "shards": [{"path": "ssl_000.npz", "sha256": sha, "examples": 1}],
        "plan": h.digest(tmp_path / run.PLAN.name),
        "modules": {"v6_innovation_gpu.py": sha},
        "parents": dict.fromkeys(("wide", "continued"), spec),
    }
    (tmp_path / run.INPUTS.name).write_text(json.dumps(orig))
    files = {p.name: h.digest(p) for p in tmp_path.iterdir() if p.name != src.name}
    req = {"files": files, "job": "1" * 32, "gpu": "T4", "purpose": "causal_innovation"}
    assert gpu.configuration(tmp_path, req["job"], req)[1]["plan"] == orig["plan"]
    with pytest.raises(ValueError):
        gpu.configuration(tmp_path, req["job"], req | {"files": files | {src.name: h.digest(src)}})
    for key, value in (("purpose", "other"), ("gpu", "CPU"), ("job", "a" * 32)):
        with pytest.raises(ValueError):
            gpu.configuration(tmp_path, req["job"], req | {key: value})
    (tmp_path / "ssl_000.npz").write_bytes(b"changed")
    with pytest.raises(ValueError):
        gpu.configuration(tmp_path, req["job"], req)
