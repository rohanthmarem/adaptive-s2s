from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile

import pytest
from test_run_v6_crosswave_export import (
    ADAPTER,
    RUN,
    SHA,
    Encoder,
    calibration,
    segment,
)

from scripts import run_v6_crosswave_aligned as job
from scripts import run_v6_crosswave_export as old
from scripts import v6_crosswave_assignment as remote


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(job, "OUTPUT", tmp_path / "aligned")
    monkeypatch.setattr(job, "REPORTS", tmp_path / "plans")
    job.OUTPUT.mkdir()
    job.REPORTS.mkdir()
    monkeypatch.setattr(job, "committed", old.sha)
    values = {
        k: Path(k) if k.startswith("scripts/") else Path("src") / k for k in old.PINS
    }
    values[old.HERE.name] = old.HERE
    for i, k in enumerate(old.PARTS):
        path = tmp_path / k
        path.write_bytes(bytes([i]))
        values[k] = path
    original = dict.fromkeys({*old.SOURCE_KEYS, *job.ORACLES}, SHA)
    monkeypatch.setattr(
        job,
        "registered",
        lambda: (values.copy(), ADAPTER, original.copy(), calibration()),
    )
    return tmp_path


def simulate(config, signature, root, tmp):
    source = old.sha(root / "source.json")
    completed = {
        "job": RUN,
        "source": source,
        "split": config["split"],
        "study": job.STUDY,
        "calibration": calibration(),
        "seconds": 540.0,
        "calibration_s": 539.5,
        "peak_bytes": 5 * 2**30,
        "capacity": 15 * 2**30,
        "transformers": old.VERSION,
        "blocks": old.extract(Encoder(), config["packets"], tmp, root),
    }
    old.write(root / "complete.json", completed)
    old.write(job.attempt(config["split"]), signature)
    return completed


def test_calibration_is_distinct_fixed_and_replayable(fixture):
    sources, meta = job.inputs("calibration")
    assert meta["protocol"] == job.PROTOCOL == old.sha(job.PLAN)
    assert meta["study"] != "crosswave_numeric" and not meta["packets"]
    assert set(sources) == {*job.CODE, *old.PARTS, job.HERE.name}
    assert set(sources) == set(meta["files"])
    assert all(
        old.sha(Path(k) if k.startswith("scripts/") else Path("src") / k) == v
        for k, v in job.CODE.items()
    )
    assert job.attempt("development") != old.attempt("development")
    assert job.receipt("calibration") != old.receipt("calibration")
    work = fixture / "files"
    work.mkdir()
    root = job.folder(RUN)
    cmd, pin = job.command(work, root, RUN, sources, meta)
    assert cmd[:7] == [
        "colab-pool",
        "run",
        "--account",
        "auto",
        "--gpu",
        "T4",
        "--session",
    ]
    assert cmd.count("--download") == 1 and cmd.count("--upload") == 5
    assert cmd[cmd.index("--timeout") + 1] == "3600"
    with ZipFile(work / "code.zip") as z:
        assert set(z.namelist()) == {*job.CODE, job.HERE.name, "source.json"}
    saved = simulate(meta, job.reservation(RUN, "calibration", pin), root, work)
    job.freeze(RUN)
    assert job.frozen("calibration") == {
        "receipt": old.sha(job.receipt("calibration")),
        "blocks": [],
    }
    with pytest.raises(FileExistsError):
        job.freeze(RUN)
    with pytest.raises(FileExistsError):
        job.may_start("calibration")
    (root / "other").write_bytes(b"x")
    with pytest.raises(ValueError):
        job.frozen("calibration")
    (root / "other").unlink()
    saved["calibration"]["probes"]["296501"]["gpu_states_sha"] = "a" * 64
    (root / "complete.json").unlink()
    old.write(root / "complete.json", saved)
    with pytest.raises(ValueError):
        job.frozen("calibration")


@pytest.mark.parametrize(
    "field",
    [
        "adapter",
        "protocol",
        "trainer",
        "study",
        "gpu",
        "reference",
        "split",
        "extra",
        "files",
        "lineage",
    ],
)
def test_reject_foreign_manifest(fixture, field):
    _, meta = job.inputs("calibration")
    if field == "files":
        meta["files"]["scripts/v6_crosswave_aligned.py"] = "b" * 64
    elif field == "lineage":
        meta["lineage"]["unapproved"] = SHA
    elif field == "reference":
        meta["reference"]["probes"]["296502"]["reload"] = False
    else:
        meta[field] = "bad"
    with pytest.raises(ValueError):
        job.structure(meta)


def test_development_requires_fresh_sealed_calibration(fixture):
    with pytest.raises((ValueError, FileNotFoundError)):
        job.inputs("development")
    with pytest.raises(ValueError):
        job.receipt("../cremad")
    with pytest.raises(ValueError):
        job.folder("q" * 32)
    with pytest.raises(ValueError):
        job.reservation("g" * 32, "ravdess", SHA)


@pytest.mark.parametrize("capacity", [True, False])
def test_attempt_consumed_only_on_runtime_assignment(fixture, monkeypatch, capacity):
    root = job.folder(RUN)
    root.mkdir()
    path = root / "source.json"
    old.write(path, {"test": True})
    error = remote.NoCapacity if capacity else RuntimeError

    def stop(cmd):
        raise error(SHA)

    monkeypatch.setattr(remote, "execute", stop)
    with pytest.raises(error):
        job.dispatch(["colab-pool"], RUN, "calibration", old.sha(path))
    assert job.attempt("calibration").exists() is not capacity
    assert (root / "unassigned.json").exists() is capacity
    assert (root / "abort.json").exists()
    if not capacity:
        with pytest.raises(FileExistsError):
            job.may_start("calibration")


def test_anonymous_holdout_rejects_changed_calibration_fit_and_packets(
    fixture, monkeypatch
):
    from scripts import v6_crosswave_portable as portable

    segments = [segment(fixture, 0, [1, 3, 4]), segment(fixture, 3, [7, 8])]
    monkeypatch.setattr(old, "layout", lambda s: iter([(0, 3), (3, 5)]))
    monkeypatch.setattr(portable, "segments", lambda split: segments)
    monkeypatch.setattr(portable, "FIT", fixture / "fit.json")
    monkeypatch.setattr(
        portable, "receipt", lambda split: fixture / ("input_" + split + ".json")
    )
    old.write(portable.FIT, {"train": 1})
    old.write(portable.receipt("cremad"), {"panel": 1})
    for name in ("calibration", "development"):
        lineage = dict.fromkeys({*old.SOURCE_KEYS, *job.ORACLES}, SHA)
        if name == "development":
            lineage.update(
                calibration=old.sha(job.receipt("calibration")), portable=SHA
            )
        old.write(
            job.receipt(name),
            {
                "split": name,
                "protocol": job.PROTOCOL,
                "lineage": lineage,
                "trainer": old.sha(job.HERE),
                "record": {"calibration": calibration()},
            },
        )
    sources, meta = job.inputs("cremad")
    assert len(meta["packets"]) == 2
    assert not any(k.endswith(".json") for k in sources)
    root = job.folder(RUN)
    work = fixture / "stage"
    work.mkdir()
    cmd, pin = job.command(work, root, RUN, sources, meta)
    assert cmd.count("--download") == 2
    assert job.verify_files(work, pin) == meta
    signature = job.reservation(RUN, "cremad", pin)
    result = simulate(meta, signature, root, work)
    job.freeze(RUN)
    assert [(a, b) for a, b, _, _ in job.frozen("cremad")["blocks"]] == [(0, 3), (3, 5)]
    corrupt = deepcopy(result)
    corrupt["blocks"][0]["evidence"]["replay"] = False
    with pytest.raises(ValueError):
        job.audit(meta, corrupt, RUN, pin)
    portable.FIT.write_bytes(b"{}")
    with pytest.raises(ValueError):
        job.frozen("cremad")
    segments[0][0].write_bytes(b"changed")
    with pytest.raises(ValueError):
        job.inputs("cremad")
