import numpy as np
import pytest

from scripts import run_v6_context_reply as job
from scripts import v6_context_reply_data as data

HEX = "a" * 32


@pytest.mark.parametrize("bad", ["", HEX.upper(), "../metadata", "0" * 31, HEX + "0", None])
def test_folder_never_resolves_arbitrary_jobs(bad):
    with pytest.raises(ValueError):
        job.folder(bad)
    assert job.folder(HEX) == data.ROOT / "jobs" / HEX


def test_third_party_baseline_provides_only_shared_language_inputs(tmp_path, monkeypatch):
    panel = {"parts": {}}
    previous = {}
    for split in job.PLAN["cohort"]:
        lang = tmp_path / f"{split}_language.npz"
        np.savez(lang, text=np.arange(4))
        previous[lang.name] = lang
        owner = tmp_path / f"{split}_small.npz"
        owner.touch()
        previous[owner.name] = owner
        p = tmp_path / "inputs" / f"{split}_context.npz"
        p.parent.mkdir(exist_ok=True)
        np.savez(p, small=np.zeros((1, 1, 1284), np.float32))
        panel["parts"][split] = {"file": p.name, "sha": data.digest(p)}
    monkeypatch.setattr(job.base.scale, "base", dict)
    monkeypatch.setattr(job.base, "files", lambda stamp: previous)
    monkeypatch.setattr(data, "ROOT", tmp_path)
    monkeypatch.setattr(data, "seal", lambda verify: panel)
    checkpoint = tmp_path / "paired.pt"
    checkpoint.write_bytes(b"documented model")
    monkeypatch.setattr(job, "checkpoint", lambda: checkpoint)
    files = job.files()
    assert files["frozen.pt"] == checkpoint
    assert {k for k in files if k.endswith(".npz")} == {
        p + "_" + s + ".npz" for p in job.PLAN["cohort"] for s in ("language", "context")
    }
    previous["test_gold.npz"] = checkpoint
    with pytest.raises(ValueError):
        job.files()


def test_wrong_checkpoint_never_uploaded(monkeypatch, tmp_path):
    monkeypatch.setattr(
        job.base,
        "read",
        lambda arm: {"outputs": {"paired.pt": "wrong"}, "job": job.PLAN["ancestor"]["job"]},
    )
    with pytest.raises(ValueError):
        job.checkpoint()


def test_failed_training_is_preserved_and_not_retried(monkeypatch):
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
