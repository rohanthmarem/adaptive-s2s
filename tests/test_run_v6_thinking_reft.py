import json
import shutil
from itertools import combinations

import numpy as np
import pytest

from scripts import run_v6_thinking_reft as job
from scripts import v6_thinking_reft_gpu as worker


def make_archive(root, part, offset):
    start, slot, end = worker.MARKERS
    sizes = [5] * 6 + [4] if part == "train" else [4, 5]
    rows = []
    codes = []
    pairs = []
    for i, n in enumerate(sizes):
        lo = len(rows)
        pairs.extend(combinations(range(lo, lo + n), 2))
        rows.extend([[12, offset + i, start, *([slot] * 8), end, 3, 8]] * n)
        codes.extend(range(n))
    path = root / f"{part}_code.npz"
    arrays = {
        "audio": np.array(rows, np.int32),
        "pairs": np.array(pairs, np.int64),
        "codes": np.array(codes, np.int64),
        "target": np.array([[i + 20, 4] for i in range(len(rows))], np.int32),
    }
    np.savez(path, **arrays)
    return {
        "file": path.name,
        "sha": job.ps.digest(path),
        "shapes": {k: list(v.shape) for k, v in arrays.items()},
    }


def sample(work, monkeypatch):
    monkeypatch.setattr(job, "ROOT", work / "parent")
    monkeypatch.setattr(job.data.source, "path", lambda p: work / f"{p}_code.npz")
    receipt = {
        "parent": job.CFG["inputs"]["parent_index_sha256"],
        "files": {
            part: make_archive(work, part, offset)
            for part, offset in [("train", 101), ("val", 320)]
        },
        "stops": [4, 248044],
        "local": {"private": "attachments"},
        "tokenizer": {"config.json": "b" * 64},
    }
    monkeypatch.setattr(job.data, "frozen", lambda: receipt)
    return receipt


def build(work, monkeypatch):
    sample(work, monkeypatch)
    src = work / "stage"
    src.mkdir()
    job_id = "a" * 32
    target = job.folder(job_id)
    command = job.request(work, src, target, job_id, locked=False)
    return src, json.loads((target / "source.json").read_bytes()), command


def test_only_needed_arrays_and_programs_leave_the_machine(tmp_path, monkeypatch):
    src, head, cmd = build(tmp_path, monkeypatch)
    assert cmd[:6] == ["colab-pool", "run", "--account", "auto", "--gpu", "T4"]
    assert "--keep" not in cmd and cmd.count("--download") == 1
    assert cmd[cmd.index("--timeout") + 1] == "7200"
    assert cmd[cmd.index("--study") + 1] == "thinking_reft_validation"
    assert head["files"][job.TRAINER.name] == head["trainer"]
    assert head["tokenizer"] == {"config.json": "b" * 64}
    assert {k: v for k, v in head["files"].items() if k.endswith(".py")} == job.CFG["worker_pins"]
    assert {k for k in head["files"] if not k.endswith(".py")} == set(job.CFG["inputs"]["remote"])
    assert (src / "settings.json").read_bytes() == job.PLAN.read_bytes()
    c, m = worker.configuration(src, head, job.STUDY)
    assert set(m) == {"design", "files", "stops"} and set(m["files"]) == {"train", "val"}
    assert c == job.CFG and head["design"] == m["design"]
    cfg = worker.settings(c, m)
    assert all(worker.language(src, m, k, cfg)["audio"].shape[1] == 4 for k in worker.PARTS)
    job.validate_stage(src, head)


@pytest.mark.parametrize("fault", ["parent", "setup", "more", "swapped", "stale", "stops"])
def test_only_approved_data(tmp_path, monkeypatch, fault):
    record = sample(tmp_path, monkeypatch)
    if fault == "parent":
        record["parent"] = "x" * 64
    elif fault == "setup":
        record["files"]["train"]["file"] = "local.npz"
    elif fault == "more":
        record["files"]["test"] = record["files"]["val"]
    elif fault == "swapped":
        record["files"]["val"] = record["files"]["train"]
    elif fault == "stale":
        record["files"]["val"]["sha"] = "f" * 64
    else:
        record["stops"] = [4, 5]
    with pytest.raises(ValueError):
        job.signature(tmp_path, False)


def test_unchanged_ids_detected_before_training(tmp_path, monkeypatch):
    record = sample(tmp_path, monkeypatch)
    record["files"]["val"] = make_archive(tmp_path, "val", 101)
    stage = tmp_path / "stage"
    stage.mkdir()
    job.request(tmp_path, stage, job.folder("f" * 32), "f" * 32, locked=False)
    head = json.loads((stage / "source.json").read_bytes())
    with pytest.raises(ValueError):
        job.validate_stage(stage, head)


@pytest.mark.parametrize(
    "field",
    [
        "--account",
        "--gpu",
        "--study",
        "--timeout",
        "--job",
        "--download",
        "--session",
        "--source",
        "--keep",
        "--upload",
    ],
)
def test_command_integrity(tmp_path, monkeypatch, field):
    src, _, cmd = build(tmp_path, monkeypatch)
    if field == "--keep":
        cmd.append(field)
    else:
        cmd[cmd.index(field) + 1] = "unknown"
    with pytest.raises(ValueError):
        job.validate_command(cmd, src, job.folder("a" * 32), "a" * 32)


@pytest.mark.parametrize(
    "field",
    [
        "test",
        "private",
        "absolute",
        "traversal",
        "renamed",
        "upload",
        "design",
        "trainer",
        "run",
        "digest",
        "extra",
        "extra_program",
    ],
)
def test_worker_rejects_extra_or_changed_payload(tmp_path, monkeypatch, field):
    src, head, _ = build(tmp_path, monkeypatch)
    files = head["files"]
    if field in ("test", "private", "extra_program"):
        key = {"test": "test_code.npz", "private": "local.npz", "extra_program": "extraneous.py"}[
            field
        ]
        shutil.copyfile(src / "val_code.npz", src / key)
        files[key] = files["val_code.npz"]
    if field == "absolute":
        files[str((src / "val_code.npz").resolve())] = files["val_code.npz"]
    if field == "traversal":
        files["../stage/val_code.npz"] = files["val_code.npz"]
    if field == "renamed":
        files["private.npz"] = files.pop("val_code.npz")
        (src / "val_code.npz").rename(src / "private.npz")
    if field == "upload":
        (src / "train_code.npz").write_bytes(b"x")
    if field == "design":
        head["design"] = "wrong"
    if field == "trainer":
        head["trainer"] = "wrong"
    if field == "run":
        head["study"] = "wrong"
    if field in ("digest", "extra"):
        path = src / "inputs.json"
        stamp = json.loads(path.read_bytes())
        if field == "extra":
            stamp["actor"] = 123
        else:
            stamp["files"]["val"]["sha"] = "changed"
        path.write_text(json.dumps(stamp))
        files[path.name] = job.ps.digest(path)
    with pytest.raises(ValueError):
        worker.configuration(src, head, job.STUDY)


@pytest.mark.parametrize("bad", [None, "", "a" * 31, "x" * 32, "/" + "a" * 32, "B" * 32, "../"])
def test_directory_traversal_rejected(bad):
    with pytest.raises(ValueError):
        job.folder(bad)


def test_refuse_a_repeat_after_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(job, "PRED", tmp_path / "marker")
    job.PRED.touch()
    with pytest.raises(FileExistsError):
        job.launch(False)
