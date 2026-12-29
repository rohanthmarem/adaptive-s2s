import numpy as np
import pytest

from scripts import run_v6_direction as job
from scripts import v6_direction_data as data

HEX = "a" * 32


@pytest.mark.parametrize("bad", ["", HEX.upper(), "../metadata", "0" * 31, HEX + "0", None])
def test_folder_never_resolves_arbitrary_jobs(bad):
    with pytest.raises(ValueError):
        job.folder(bad)
    assert job.folder(HEX) == data.ROOT / "jobs" / HEX


def assets(tmp_path, monkeypatch):
    values = tmp_path / "direction.npz"
    np.savez(values, small=np.ones(2))
    monkeypatch.setattr(data, "VALUES", values)
    monkeypatch.setattr(data, "prepare", lambda: {"payload": {"sha": job.ps.digest(values)}})
    monkeypatch.setattr(job.base.scale, "base", lambda: None)
    monkeypatch.setattr(job, "checkpoint", lambda: tmp_path / "paired.pt")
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
        job.execute(["colab-pool", "run", "--account", "auto", "--gpu", "T4"])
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
        job.execute(command)


def test_previous_trial_immutable(monkeypatch, tmp_path):
    monkeypatch.setattr(job, "PREDICTIONS", tmp_path / "done.json")
    job.PREDICTIONS.write_text("{}")
    with pytest.raises(FileExistsError):
        job.launch(False)
