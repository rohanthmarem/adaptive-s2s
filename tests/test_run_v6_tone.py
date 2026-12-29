import copy
import json
from pathlib import Path

import pytest

from scripts import run_v6_tone as job


def public_manifest():
    return {
        "cap": 192,
        "stops": [248046, 248044],
        "files": {
            k: {"file": k + "_tone.npz", "sha": "a" * 64, "shapes": {}} for k in job.worker.PARTS
        },
    }


def test_settings_are_a_positive_projection():
    marker = public_manifest()
    marker["files"]["local"] = {"file": "local_tone.npz"}
    marker["clusters"] = {"secret": 1}
    settings, manifest = job.remote_fields(marker)
    assert set(manifest) == {"cap", "stops", "files"}
    assert set(settings) == {
        "study",
        "backbone",
        "training",
        "decoding",
        "intervention",
        "prompt",
        "checks",
    }
    assert manifest == public_manifest()
    assert str(job.CFG["inputs"]["hide_seed"]) not in json.dumps((manifest, settings))
    cfg = job.worker.settings(settings, manifest)
    assert cfg["cap"] == 192
    assert cfg["temperature"] == 0.04
    assert job.CFG["decoding"]["temperature"] is None
    mutated = copy.deepcopy(settings)
    mutated["decoding"]["temperature"] = 0.7
    with pytest.raises(ValueError):
        job.worker.settings(mutated, manifest)


@pytest.mark.parametrize(
    "bad", ["cap", "labels", "permutation", "stops", "type", "unknown", "substitute"]
)
def test_workload_is_narrower_than_local_inputs(bad):
    cfg, meta = job.remote_fields(public_manifest())
    if bad == "cap":
        meta["cap"] = 255
    if bad == "labels":
        cfg["labels"] = job.CFG["labels"]
    if bad == "permutation":
        meta["order"] = [3, 2, 1, 0]
    if bad == "stops":
        meta["stops"] = [248044, 248046]
    if bad == "type":
        cfg["backbone"]["weights"] = "float32"
    if bad == "unknown":
        cfg["intervention"]["arms"] = ["zero"]
    if bad == "substitute":
        meta["files"]["dev"]["file"] = "local_tone.npz"
    with pytest.raises(ValueError):
        job.worker.settings(cfg, meta)


def test_allowlist_contains_only_three_numeric_assets_and_anonymous_metadata():
    assert {n for n in job.worker.FILES if not n.endswith(".py")} == set(
        job.CFG["execution"]["upload"]
    )
    assert not any("local" in n or "source.py" in n or "data.py" in n for n in job.worker.FILES)
    assert job.worker.FILES == {
        *job.worker.SOURCE,
        *(k + ".py" for k in job.worker.PROGRAMS),
        "inputs.json",
        "settings.json",
        "train_tone.npz",
        "dev_tone.npz",
        "initial_tone.npz",
    }
    assert job.worker.ARTIFACTS == {
        *(k + ".pt" for k in job.worker.ARMS),
        *(k + ".npz" for k in job.worker.OUTPUTS),
    }


def test_automatic_t4_and_bounded_uploads(tmp_path, monkeypatch):
    stage = tmp_path / "stage"
    target = tmp_path / "job"
    stage.mkdir()
    payload = {}
    for index, k in enumerate(sorted(job.worker.FILES)):
        path = tmp_path / str(index)
        path.write_bytes(k.encode())
        payload[k] = path
    payload[job.TRAINER.name] = job.TRAINER
    hashes = {k: job.ps.digest(v) for k, v in payload.items()}
    signature = {"files": hashes, "study": job.STUDY, "trainer": hashes[job.TRAINER.name]}
    monkeypatch.setattr(job, "signature", lambda work, locked: (payload, signature))
    tag = "a" * 32
    command = job.request(tmp_path, stage, target, tag)
    assert command[:6] == ["colab-pool", "run", "--account", "auto", "--gpu", "T4"]
    assert command.count("--upload") == len(
        {Path(p).parts[0] for p in job.worker.FILES} | {"source.json"}
    )
    assert command[command.index("--timeout") + 1] == "7200"
    with pytest.raises(ValueError):
        job.validate_command(command + ["--upload", "local_tone.npz"], stage, target, tag)
    altered = command.copy()
    altered[3] = "mac"
    with pytest.raises(ValueError):
        job.validate_command(altered, stage, target, tag)


@pytest.mark.parametrize("invalid", ["", "xyz", "a" * 31, "g" * 32, "../to", "/var/tmp", "a" * 33])
def test_job_path_requires_exact_hex(invalid):
    with pytest.raises(ValueError):
        job.folder(invalid)


def test_record_enforces_backbone_and_full_artifact_set():
    source = {"files": {"inputs.json": "f" * 64}, "design": "a" * 64}
    info = {
        "device": "Tesla T4",
        "hardware": job.hardware.profile("T4"),
        "source": "b" * 64,
        "study": job.STUDY,
        "job": "a" * 32,
        "plan": source["design"],
        "inputs": "f" * 64,
        "versions": {"transformers": "5.27.1"},
        "seconds": 76.0,
        "load_seconds": 10.0,
        "peak_bytes": 2**30,
        "parameters": 752393024,
        "model_sha": job.REFERENCE,
        "outputs": {key: "f" * 64 for key in job.worker.ARTIFACTS},
        "greedy_replay": True,
        "unchanged": True,
    }

    def check(receipt):
        job.authenticate(receipt, source, "a" * 32, "b" * 64)

    check(info)
    for key, val in [
        ("unchanged", False),
        ("model_sha", "d" * 64),
        ("greedy_replay", 0),
        ("parameters", 745000000),
        ("peak_bytes", 0),
        ("load_seconds", 78),
        ("seconds", float("nan")),
        ("job", "a" * 31),
        ("outputs", {}),
    ]:
        with pytest.raises(ValueError):
            check(info | {key: val})
    changed = copy.deepcopy(info)
    changed["outputs"]["dev_tone.npz"] = "a" * 64
    with pytest.raises(ValueError):
        check(changed)
