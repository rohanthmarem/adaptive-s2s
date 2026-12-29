import copy
import json
from pathlib import Path

import pytest

from scripts import run_v6_prompt_precision as job
from scripts import v6_prompt_precision_gpu as gpu


def archives(tmp_path):
    return {
        k: tmp_path / k
        for k in gpu.ARCHIVES
        | {"v6_speech_prompt_gpu.py", job.TRAINER.name, "inkling_duplex/anchored_prompt.py"}
    }


@pytest.mark.parametrize(
    "name",
    [
        "train_code.npz",
        "val_code.npz",
        "voters.npz",
        "text.wav",
        "decoder.npz",
        "/session.py",
        "../marker",
        "odd/new.py",
        "inkling_duplex/unused.py",
    ],
)
def test_rejects_unregistered_files(name, tmp_path):
    files = archives(tmp_path)
    allowed = set(files)
    job.allowed(files, allowed)
    with pytest.raises(ValueError):
        job.allowed(files | {name: tmp_path / "leak"}, allowed)


@pytest.mark.parametrize("name", sorted(gpu.ARCHIVES))
def test_rejects_missing_inputs(name, tmp_path):
    files = archives(tmp_path)
    expected = set(files)
    del files[name]
    with pytest.raises(ValueError):
        job.allowed(files, expected)


def command():
    return [
        "colab-pool",
        "run",
        "--account",
        "auto",
        "--gpu",
        "T4",
        "--download",
        "/content/results:local",
        "--timeout",
        "1100",
        "--study",
        gpu.STUDY,
    ]


@pytest.mark.parametrize("tag", ["--timeout", "--study", "--account", "--gpu"])
def test_fixed_machine_and_budget(tag):
    values = command()
    job.validate_command(values)
    for attempt in (
        values + [tag, values[values.index(tag) + 1]],
        values + ["--download", "/content/more"],
    ):
        with pytest.raises(ValueError):
            job.validate_command(attempt)
    values[values.index(tag) + 1] = "other"
    with pytest.raises(ValueError):
        job.validate_command(values)


@pytest.mark.parametrize(
    "field", ["new_fit", "rows", "candidates", "timeout", "target", "strict_model_hash"]
)
def test_inference_only(field):
    plan = copy.deepcopy(job.DESIGN)
    job.rules(plan)
    plan["execution"][field] = "different"
    with pytest.raises(ValueError):
        job.rules(plan)


def test_stop_receipt_bound():
    job.rules(job.DESIGN)
    assert job.STOP.is_file() and job.DESIGN["pins"][str(job.STOP)] == job.ps.committed(job.STOP)
    assert job.PATH == Path("experiments/encoder_v6/prompt_precision_plan.json")
    assert job.DESIGN["endpoint"] == job.prior.PLAN["evaluation"]


def test_undeclared_legacy_failure_cannot_be_swallowed():
    def good():
        return {}

    def wrong():
        raise ValueError("other")

    def stopped():
        raise ValueError("Template scores or ordering differ")

    job.accept_stop(stopped)
    for fn in (wrong, good):
        with pytest.raises(ValueError):
            job.accept_stop(fn)


@pytest.mark.skipif(
    not (job.folder(job.DESIGN["job"]) / "complete.json").exists(),
    reason="Local frozen response artifacts required",
)
def test_bound_selection_replays_exact_frozen_failure_and_stages_held_only(tmp_path):
    target = tmp_path / "target"
    stage = tmp_path / "stage"
    stage.mkdir()
    job.request(tmp_path, stage, target, "a" * 32, locked=False)
    record = json.loads((target / "source.json").read_bytes())
    assert {k for k in record["files"] if not k.endswith(".py")} == gpu.ARCHIVES
    assert all(not (stage / (k + "_code.npz")).exists() for k in ("train", "val"))
    job.preview(stage, record)
    for key in (
        "reverse.pt",
        "frozen.pt",
        "adapters.json",
        "test_code.npz",
        "precision.json",
        "stop.json",
    ):
        path = stage / key
        saved = path.read_bytes()
        path.write_bytes(saved + b" ")
        with pytest.raises(ValueError):
            gpu.configuration(stage, record, gpu.STUDY)
        path.write_bytes(saved)
