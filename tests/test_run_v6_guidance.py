import json

import numpy as np
import pytest

from scripts import run_v6_guidance as job
from scripts import v6_direction_data as data

HEX = "a" * 32


@pytest.mark.parametrize("bad", ["", HEX.upper(), "../metadata", "0" * 31, HEX + "0", None])
def test_folder_never_resolves_arbitrary_jobs(bad):
    with pytest.raises(ValueError):
        job.folder(bad)
    assert job.folder(HEX) == data.ROOT / "guidance" / HEX


def assets(tmp_path, monkeypatch):
    values = tmp_path / "direction.npz"
    np.savez(values, small=np.ones(2))
    monkeypatch.setattr(data, "VALUES", values)
    monkeypatch.setattr(data, "prepare", lambda: {"payload": {"sha": job.ps.digest(values)}})
    monkeypatch.setattr(job.base.scale, "base", lambda: None)
    monkeypatch.setattr(job.origin, "checkpoint", lambda: tmp_path / "paired.pt")
    parts = {
        f"{split}_{key}.npz": tmp_path / f"{split}_{key}.npz"
        for split in job.PLAN["cohort"]
        for key in ("language", "small")
    }
    monkeypatch.setattr(job.base, "files", lambda _: parts)
    return parts


def test_test_inputs_only_with_no_targets_or_training_arrays(tmp_path, monkeypatch):
    initial = assets(tmp_path, monkeypatch)
    result = job.files()
    assert {k for k in result if k.endswith(".npz")} == {
        "test_small.npz",
        "test_language.npz",
        "direction.npz",
    }
    assert result["direction.npz"] == data.VALUES
    assert len([k for k in result if k.endswith(".pt")]) == 1
    assert len(initial) == 6
    assert "v6_context_reply_gpu.py" in result
    assert "inkling_duplex/speech_direction.py" in result
    assert "inkling_duplex/acoustic_guidance.py" in result
    assert result["guidance.json"] == job.DESIGN
    assert result["v6_guidance_gpu.py"] == job.TRAINER


@pytest.mark.parametrize(
    "extra",
    [
        "replies.npz",
        "ratings.npz",
        "unlabeled.pt",
        "frozen.pt",
        "slots.json",
        "v6_direction_gpu.py",
    ],
)
def test_unregistered_or_duplicate_inputs_rejected(extra, tmp_path, monkeypatch):
    initial = assets(tmp_path, monkeypatch)
    initial[extra] = tmp_path / extra
    with pytest.raises(ValueError):
        job.files()


def test_failed_inference_is_preserved_and_not_retried(monkeypatch):
    called = []

    def fail(command):
        called.append(command)
        raise RuntimeError("worker stopped before test")

    monkeypatch.setattr(job.base, "execute", fail)
    with pytest.raises(RuntimeError, match="worker stopped before test"):
        job.origin.execute(["colab-pool", "run", "--account", "auto", "--gpu", "T4"])
    assert len(called) == 1


@pytest.mark.parametrize(
    "command",
    [
        ["colab-pool", "run", "--account", "vm", "--gpu", "T4"],
        ["colab-pool", "run", "--account", "auto", "--gpu", "A100"],
        ["colab-pool", "run", "--account", "auto", "--gpu", "T4", "--account", "vm"],
    ],
)
def test_launch_rejects_device_or_slot_changes(command, monkeypatch):
    def unexpected(*a, **kwargs):
        pytest.fail("Should stop before dispatch")

    monkeypatch.setattr(job.base, "execute", unexpected)
    with pytest.raises(ValueError):
        job.origin.execute(command)


def test_previous_trial_immutable(monkeypatch, tmp_path):
    monkeypatch.setattr(job, "PREDICTIONS", tmp_path / "done.json")
    job.PREDICTIONS.write_text("{}")
    with pytest.raises(FileExistsError):
        job.launch(False)


@pytest.mark.parametrize(
    "alter", ["weights", "additional", "tamper", "missing", "other", "manifest", "corrupt"]
)
def test_download_requires_the_exact_predictions_and_source(tmp_path, alter):
    source = tmp_path / "source.json"
    source.write_text('{"frozen":true}')
    outputs = {}
    for name in job.PLAN["arms"]:
        p = tmp_path / (name + ".npz")
        p.write_text(name)
        outputs[p.name] = job.ps.digest(p)
    record = {"outputs": outputs, "source": job.ps.digest(source), "job": HEX}
    marker = tmp_path / "complete.json"
    marker.write_text(json.dumps(record))
    frozen = {"frozen": True}
    assert job.download(tmp_path, HEX, frozen) == record
    if alter == "weights":
        (tmp_path / "trained.pt").write_bytes(b"weights")
    if alter == "additional":
        (tmp_path / "extra.npz").write_bytes(b"data")
    if alter == "tamper":
        p.write_text("different")
    if alter == "missing":
        p.unlink()
    if alter == "other":
        record["job"] = "b" * 32
    if alter == "manifest":
        frozen["frozen"] = False
    if alter == "corrupt":
        del outputs[p.name]
    marker.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        job.download(tmp_path, HEX, frozen)
