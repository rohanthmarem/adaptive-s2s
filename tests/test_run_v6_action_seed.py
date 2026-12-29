import json
import shutil

import pytest
from test_v6_action_seed_gpu import arrange

from scripts import run_v6_action_seed as job
from scripts import v6_action_seed_gpu as worker


def build(work, monkeypatch):
    monkeypatch.setattr(job.data, "ROOT", work / "parent")
    _, c, s = arrange(work)
    for split in ("train", "val"):
        item = s["files"][split]
        assert (work / item["file"]).exists()
    monkeypatch.setattr(job.data, "WORDS", work / "initial.npz")
    monkeypatch.setattr(job.data.source, "path", lambda p: work / f"{p}_code.npz")
    monkeypatch.setattr(job.data, "settings", lambda: c)
    stamp = s | {
        "design": job.ps.committed(job.data.PLAN),
        "local": {"private": "attachments"},
        "tokenizer": {"config.json": "b" * 64},
    }
    monkeypatch.setattr(job.data, "frozen", lambda: stamp)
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
    assert cmd[cmd.index("--study") + 1] == "action_seed_validation"
    assert head["files"][job.TRAINER.name] == head["trainer"]
    assert head["tokenizer"] == {"config.json": "b" * 64}
    assert "inkling_duplex/action_seed.py" in head["files"]
    assert "v6_native_code_gpu.py" in head["files"]
    assert {k for k in head["files"] if not k.endswith(".py")} == {
        "initial.npz",
        "train_code.npz",
        "val_code.npz",
        "inputs.json",
        "settings.json",
    }
    c, m = worker.configuration(src, head, job.STUDY)
    for forbidden in (
        "clips",
        "private",
        "speaker_id",
        "test",
        "local",
        "donors",
        "initialization",
        "units",
    ):
        assert forbidden not in c and forbidden not in m and forbidden not in m["files"]
    cfg = worker.settings(c, m)
    for split in ("train", "val"):
        worker.native.load(src, m["files"][split], split, cfg)
    worker.read_bank(src, m["initial"])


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
        (src / "initial.npz").write_bytes(b"x")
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
            stamp["initial"]["sha"] = "changed"
        path.write_text(json.dumps(stamp))
        files[path.name] = job.ps.digest(path)
    with pytest.raises(ValueError):
        worker.configuration(src, head, job.STUDY)


@pytest.mark.parametrize("bad", [None, "", "a" * 31, "x" * 32, "/" + "a" * 32, "B" * 32, "../"])
def test_directory_traversal_rejected(bad):
    with pytest.raises(ValueError):
        job.folder(bad)


def test_refuse_a_repeat_after_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(job.data, "PRED", tmp_path / "marker")
    job.data.PRED.touch()
    with pytest.raises(FileExistsError):
        job.launch(False)
