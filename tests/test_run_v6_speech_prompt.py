import json
import shutil
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from scripts import run_v6_speech_prompt as job
from scripts import v6_speech_prompt_gpu as gpu


@pytest.fixture(scope="module")
def assets(tmp_path_factory):
    return job.files(tmp_path_factory.mktemp("registered"))


def test_payload_is_public_and_excludes_listener_assignments(assets):
    assert {f for f in assets if not f.endswith(".py")} == {
        "transfer.json",
        "adapters.json",
        "centroids_inputs.json",
        "inputs.json",
        "settings.json",
        "train_code.npz",
        "val_code.npz",
        "test_code.npz",
        "frozen.pt",
        "centroids.npy",
    }
    assert {f for f in assets if f.endswith(".pt")} == {"frozen.pt"}
    assert set(
        gpu.qa.verified(assets["test_code.npz"], job.ps.digest(assets["test_code.npz"]))
    ) == {"audio", "text", "candidates"}
    assert job.ps.digest(assets["frozen.pt"]) == job.PLAN["ancestor_sha"]
    assert not any(asset.is_symlink() for asset in assets.values())


def test_stage_pins_every_asset_and_previews_on_cpu(tmp_path):
    name = "a" * 32
    stage = tmp_path / "stage"
    stage.mkdir()
    out = tmp_path / "receipt"
    command = job.request(tmp_path, stage, out, name)
    assert command[:6] == ["colab-pool", "run", "--account", "auto", "--gpu", "T4"]
    assert command[command.index("--timeout") + 1] == "7200"
    assert command[command.index("--study") + 1] == gpu.STUDY
    assert "speechprompt-" + name[:8] in command
    assert command.count("--download") == 1
    assert command[command.index("--study") - 1] == name
    marker = json.loads((stage / "source.json").read_bytes())
    assert marker == json.loads((out / "source.json").read_bytes())
    assert marker["hardware"] == gpu.native.hardware.profile("T4")
    job.preview(stage, marker)
    _, _, manifest, cfg = gpu.configuration(stage, marker, gpu.STUDY)
    assert cfg["parameters"] == 5120
    assert (
        gpu.native.cross(gpu.native.load(stage, manifest["files"]["test"], "test", cfg))[
            "codes"
        ].tolist()
        == list(range(5)) * 3
    )
    assert (
        len(
            torch.load(stage / "frozen.pt", weights_only=True, map_location="cpu")["adapters"][
                "names"
            ]
        )
        == 96
    )


@pytest.mark.parametrize(
    "fault",
    [
        "archive",
        "disclosure",
        "partial",
        "mirror",
        "control",
        "test",
        "source",
        "prompt",
        "file",
        "study",
        "parent",
    ],
)
def test_reject_program_or_payload_substitution(tmp_path, fault, assets):
    stage = tmp_path / "bundle"
    stage.mkdir()
    marker = deepcopy(job.signature(assets))
    for name, path in assets.items():
        (stage / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, stage / name)
    if fault == "archive":
        (stage / "frozen.pt").write_bytes(b"foreign")
        marker["files"]["frozen.pt"] = job.ps.digest(stage / "frozen.pt")
    if fault == "disclosure":
        (stage / "classes.npy").write_bytes(b"")
        marker["files"]["classes.npy"] = job.ps.digest(stage / "classes.npy")
    if fault == "partial":
        del marker["files"]["centroids_inputs.json"]
    if fault == "mirror":
        file = stage / "centroids.npy"
        file.unlink()
        file.symlink_to(assets["centroids.npy"].resolve())
    if fault == "control":
        marker["trainer"] = "x" * 64
    if fault == "test":
        marker["files"]["test_code.npz"] = "a" * 64
    if fault == "source":
        marker["files"]["v6_native_code_gpu.py"] = "2" * 64
    if fault == "prompt":
        marker["design"] = "6" * 64
    if fault == "file":
        (stage / "centroids.npy").write_bytes(b"altered")
    if fault == "study":
        marker["study"] = "other"
    if fault == "parent":
        (stage / "adapters.json").write_bytes(b"{}")
        marker["files"]["adapters.json"] = job.ps.digest(stage / "adapters.json")
    with pytest.raises(ValueError):
        gpu.configuration(stage, marker, gpu.STUDY)


@pytest.mark.parametrize("name", ["", None, "../run", "0" * 31, "A" * 32, "-" * 32, "f" * 33])
def test_bound_job_names(name):
    with pytest.raises(ValueError):
        job.folder(name)


@pytest.mark.parametrize(
    "fault", ["slip", "extra", "moved", "checkpoint", "trainer", "redirect", "substitute"]
)
def test_exact_paths_and_pinned_file_hashes(tmp_path, fault, assets):
    assets = assets.copy()
    if fault == "slip":
        assets["../public.py"] = job.TRAINER
    if fault == "extra":
        assets["held.json"] = job.DESIGN
    if fault == "moved":
        assets["centroids.npy"] = assets["inputs.json"]
    if fault == "checkpoint":
        assets["frozen.pt"] = assets["train_code.npz"]
    if fault == "trainer":
        assets[job.TRAINER.name] = assets["v6_native_code_gpu.py"]
    if fault == "redirect":
        link = tmp_path / "mock.py"
        link.symlink_to(job.TRAINER.resolve())
        assets[job.TRAINER.name] = link
    if fault == "substitute":
        assets["inkling_duplex/speech_prompt.py"] = Path("src/inkling_duplex/reply_lora.py")
    with pytest.raises(ValueError):
        job.signature(assets)


def test_once_sealed_cannot_launch(monkeypatch, tmp_path):
    receipt = tmp_path / "predictions.json"
    receipt.write_text("{}")
    monkeypatch.setattr(job, "PREDICTIONS", receipt)
    with pytest.raises(FileExistsError):
        job.launch(False)


@pytest.mark.parametrize("mutation", ["trailer", "duplicate_key"])
def test_only_canonical_training_settings_can_leave_host(assets, tmp_path, mutation):
    original = assets["settings.json"].read_bytes()
    path = tmp_path / "settings.json"
    if mutation == "duplicate_key":
        path.write_bytes(b'{"study":"unregistered hidden value",' + original[1:])
    else:
        path.write_bytes(original + b" \t \n")
    assert json.loads(path.read_bytes()) == job.parent.settings()
    with pytest.raises(ValueError):
        job.signature(assets | {"settings.json": path})
