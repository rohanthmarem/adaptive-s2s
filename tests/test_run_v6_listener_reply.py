import numpy as np
import pytest

from scripts import run_v6_listener_reply as job
from scripts import v6_listener_reply_data as data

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
        panel["parts"][split] = {}
        for name in data.WIDTHS:
            p = tmp_path / "inputs" / f"{split}_{name}.npz"
            p.parent.mkdir(exist_ok=True)
            np.savez(p, small=np.zeros((1, 1, data.WIDTHS[name] + 4), np.float32))
            panel["parts"][split][name] = {"file": p.name, "sha": data.digest(p)}
    monkeypatch.setattr(job.base.scale, "base", dict)
    monkeypatch.setattr(job.base, "files", lambda stamp: previous)
    monkeypatch.setattr(data, "ROOT", tmp_path)
    monkeypatch.setattr(data, "verify", lambda: panel)
    manifest = job.files()
    assert {key for key in manifest if key.endswith(".npz")} == {
        f"{part}_{name}.npz" for part in job.PLAN["cohort"] for name in [*data.WIDTHS, "language"]
    }
    assert job.TRAINER.name in manifest
    assert all(path != job.PREDICTIONS for path in manifest.values())
    previous["private.npz"] = owner
    with pytest.raises(ValueError):
        job.files()
    del previous["private.npz"]
    panel["parts"]["test"]["raw"]["sha"] = "d" * 64
    with pytest.raises(ValueError):
        job.files()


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
