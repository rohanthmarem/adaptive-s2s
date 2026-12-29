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


def inference(tmp_path):
    root = tmp_path / "outputs"
    root.mkdir()
    (root / "source.json").write_text("{}")
    job_id = "b" * 32
    files = {}
    for k in gpu.names():
        path = root / k
        path.write_bytes(k.encode())
        files[k] = job.ps.digest(path)
    data = {"job": job_id, "outputs": files}
    (root / "complete.json").write_text(json.dumps(data))
    return root, job_id, data


def test_archive_only_does_not_require_training_checkpoint(tmp_path):
    root, uid, data = inference(tmp_path)
    with pytest.raises(RuntimeError):
        job.prior.parent.verify_download(root, uid)
    assert job.inference_receipt(root, uid) == data


@pytest.mark.parametrize(
    "bad",
    [
        "missing",
        "digest",
        "unlisted",
        "unexpected",
        "extra",
        "trained",
        "job",
        "malformed",
        "link",
        "link_marker",
        "link_root",
        "traversal",
    ],
)
def test_frozen_only_artifacts_are_mandatory(tmp_path, bad):
    root, uid, data = inference(tmp_path)
    name = next(iter(data["outputs"]))
    path = root / name
    marker = root / "complete.json"
    if bad == "missing":
        path.unlink()
    if bad == "digest":
        path.write_bytes(b"different")
    if bad == "unlisted":
        del data["outputs"][name]
    if bad == "unexpected":
        (root / "unexpected.npz").touch()
    if bad == "extra":
        data["outputs"]["train.npz"] = "x"
    if bad == "trained":
        data["outputs"]["training.pt"] = "x"
    if bad == "job":
        data["job"] = "0" * 32
    if bad == "malformed":
        data["outputs"] = sorted(data["outputs"])
    if bad == "traversal":
        data["outputs"]["../prefix.npy"] = data["outputs"].pop(name)
    marker.write_text(json.dumps(data))
    if bad.startswith("link"):
        target = {"link": path, "link_marker": marker, "link_root": root}[bad]
        backup = tmp_path / "archive"
        target.rename(backup)
        target.symlink_to(backup)
    with pytest.raises(ValueError):
        job.inference_receipt(root, uid)


def test_strict_current_materials(tmp_path):
    expected = {"checks": {job.RUNNER.name: "a", "another": "b"}, "files": {"x": "1"}}
    source = tmp_path / "source.json"
    source.write_text(json.dumps(expected))
    job.check_source(tmp_path, "a" * 32, expected)
    for key in (job.RUNNER.name, "another"):
        modified = copy.deepcopy(expected)
        modified["checks"][key] = "z"
        source.write_text(json.dumps(modified))
        with pytest.raises(ValueError):
            job.check_source(tmp_path, "a" * 32, expected)


@pytest.mark.skipif(
    not (job.folder("eed7f7247d6c4accbdf1f0d907cb1ade") / "complete.json").is_file(),
    reason="Frozen predictions not installed",
)
def test_archive_only_first_download_is_recovered_exactly(tmp_path):
    uid = "eed7f7247d6c4accbdf1f0d907cb1ade"
    record = job.outputs(uid)
    assert set(record["outputs"]) == gpu.names() and len(record["outputs"]) == 25
    root = job.folder(uid)
    observed = json.loads((root / "source.json").read_bytes())
    expected = copy.deepcopy(observed)
    expected["checks"][job.RUNNER.name] = job.ps.digest(job.RUNNER)
    job.check_source(root, uid, expected)
    for key in ("files", "checks"):
        altered = copy.deepcopy(expected)
        name = next(k for k in altered[key] if k != job.RUNNER.name)
        altered[key][name] = "0" * 64
        with pytest.raises(ValueError):
            job.check_source(root, uid, altered)
        assert altered[key][name] == "0" * 64
    with pytest.raises(ValueError):
        job.check_source(root, "a" * 32, expected)
    for name in ("source.json", "complete.json"):
        (tmp_path / name).write_bytes((root / name).read_bytes() + b" ")
    with pytest.raises(ValueError):
        job.check_source(tmp_path, uid, expected)
