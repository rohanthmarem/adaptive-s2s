import json
from pathlib import Path

import pytest

from scripts import run_v6_native_code as job
from scripts import v6_native_code_gpu as gpu


def test_export_is_anonymous_and_contains_only_token_arrays_and_training_codes(tmp_path):
    root = tmp_path / "stage"
    root.mkdir()
    output = tmp_path / "out"
    command = job.request(tmp_path, root, output, "a" * 32)
    assert command[:6] == ["colab-pool", "run", "--account", "auto", "--gpu", "T4"]
    assert command.count("--account") == command.count("--gpu") == 1
    assert command[command.index("--study") + 1] == gpu.STUDY
    assert {x.name for x in root.glob("*.npz")} == {f"{split}_code.npz" for split in gpu.PARTS}
    assert not list(root.rglob("*.pt"))
    config = json.loads((root / "settings.json").read_bytes())
    assert set(config) == {"study", "labels", "training", "backbone", "decoding", "test_bank"}
    manifest = json.loads((root / "inputs.json").read_bytes())
    assert set(manifest["files"]["test"]["shapes"]) == {"audio", "text", "candidates"}
    for name in ("source.json", "inputs.json", "settings.json"):
        content = (root / name).read_text()
        for word in (
            "wav_path",
            "script_id",
            "speaker_id",
            "target_reply",
            "test_pairs",
            "actor_id",
            "human_agree_acted",
        ):
            assert word not in content
    record = json.loads((output / "source.json").read_bytes())
    assert config == job.settings()
    assert gpu.configuration(root, record, gpu.STUDY) == (config, manifest)
    changed = root / "train_code.npz"
    changed.write_bytes(changed.read_bytes() + b"changed")
    with pytest.raises(ValueError):
        gpu.configuration(root, record, gpu.STUDY)


def test_no_manual_account_or_hardware_substitution():
    prefix = ["colab-pool", "run", "--account", "auto", "--gpu", "T4"]
    args = prefix + ["--study", gpu.STUDY, "--timeout", str(job.TIMEOUT)]
    job.validate_command(args)
    for bad in (
        args + ["--account", "vm"],
        args + ["--gpu", "L4"],
        args[:-1] + ["0"],
        args[:3] + ["mac"] + args[4:],
        args[:5] + ["A100"] + args[6:],
    ):
        with pytest.raises(ValueError):
            job.validate_command(bad)


def test_local_identity_is_bounded_to_one_job():
    assert job.folder("9" * 32) == job.data.ROOT / "jobs" / ("9" * 32)
    for key in (".", "b" * 33, "z" * 32, "a" * 31, "A" * 32, Path("foo"), "../run"):
        with pytest.raises(ValueError):
            job.folder(key)


def test_staged_imports_resolve_with_no_repo_path(tmp_path):
    import os
    import subprocess
    import sys

    root = tmp_path / "new"
    root.mkdir()
    job.request(tmp_path, root, tmp_path / "returned", "c" * 32)
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    result = subprocess.run(
        [sys.executable, "-B", gpu.__name__.split(".")[-1] + ".py", "--help"],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
        check=True,
    )
    assert "--source" in result.stdout
