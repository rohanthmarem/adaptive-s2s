import itertools
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts import run_v6_crosswave_windows as job

D = "a" * 64
R = "b" * 32


def original(split="development"):
    layout = list(job.old.layout(split))
    rows = [
        {
            "lo": lo,
            "hi": hi,
            "ticks": 36 * (hi - lo),
            "path": f"frames_{i // 4:03d}/{lo:05d}.npz",
            "sha": f"{i:064x}",
        }
        for i, (lo, hi) in enumerate(layout)
    ]
    if split == job.DEV:
        for row in rows:
            row["ticks"] += 60
        rows[-1]["ticks"] += 468136 - sum(r["ticks"] for r in rows)
    files = {
        **job.a.CODE,
        **dict.fromkeys(job.old.PARTS, D),
        job.a.HERE.name: D,
        **{r["path"]: r["sha"] for r in rows},
    }
    return {
        "study": job.a.STUDY,
        "split": split,
        "protocol": job.a.PROTOCOL,
        "trainer": D,
        "lineage": dict.fromkeys(job.old.lineage_keys(split) | job.a.ORACLES, D),
        "gpu": "T4",
        "files": files,
        "reference": {},
        "adapter": D,
        "packets": rows,
    }


@pytest.fixture(autouse=True)
def mock_oracle():
    with patch.object(job.export, "verify"):
        yield


def source(part=1, split="development"):
    full = original(split)
    return job.window(full, part, D, D, [D] * part)


@pytest.mark.parametrize(
    "split,edges",
    [
        ("development", [0, 56, 112, 156, 199]),
        ("cremad", [0, 24]),
        ("ravdess", [0, 5]),
        ("italian", [0, 21]),
    ],
)
def test_packets_roundtrip(split, edges):
    full = original(split)
    all_paths = []
    for part, (start, stop) in enumerate(itertools.pairwise(edges)):
        data = source(part, split)
        job.structure(data)
        local = data["packets"]
        assert len(local) == stop - start
        assert local[0]["lo"] == 0
        assert [r["sha"] for r in local] == [
            r["sha"] for r in full["packets"][start:stop]
        ]
        assert sum(k.endswith(".npz") for k in data["files"]) == len(local)
        assert tuple(job.old.stream(local))
        assert all(data["files"][r["path"]] == r["sha"] for r in local)
        paths = [
            (r["lo"], r["hi"], Path(str(start + k)), r["sha"])
            for k, r in enumerate(local)
        ]
        all_paths.extend(job.restore(data, paths))
    job.coverage(full, all_paths)
    assert [(a, b) for a, b, _, _ in all_paths] == list(job.old.layout(split))
    for bad in (
        all_paths[:-1],
        all_paths[::-1],
        all_paths + [all_paths[-1]],
        all_paths[:1] + all_paths[:-1],
        [all_paths[0][:2] + all_paths[1][2:]] + all_paths[1:],
    ):
        with pytest.raises(ValueError):
            job.coverage(full, bad)


@pytest.mark.parametrize("part", [-1, 4, False, 1.0, "1"])
def test_index(part):
    with pytest.raises(ValueError):
        job.bounds(job.DEV, part)


@pytest.mark.parametrize(
    "case",
    [
        "copy",
        "gap",
        "file",
        "foreign",
        "unstaged",
        "order",
        "adapter",
        "part",
        "earlier",
        "unlocked",
        "trainer",
        "time",
        "device",
        "lo",
        "protocol",
        "malformed",
        "extra",
    ],
)
def test_refuse_unregistered_inputs(case):
    data = source()
    rows = data["packets"]
    if case == "copy":
        rows[1] = deepcopy(rows[0])
    if case == "gap":
        rows.pop()
    if case == "file":
        data["files"][rows[1]["path"]] = D
    if case == "foreign":
        data["files"]["secrets"] = D
    if case == "unstaged":
        data["aligned"]["packets"][-1]["sha"] = D
    if case == "order":
        rows[0], rows[1] = rows[1], rows[0]
    if case == "adapter":
        data["adapter"] = "f" * 64
    if case == "part":
        data["part"] = 2
    if case == "earlier":
        data["previous"] = []
    if case == "unlocked":
        data["sources"] = "bad"
    if case == "trainer":
        data["trainer"] = "f" * 64
    if case == "time":
        data["seconds"] += 1
    if case == "device":
        data["aligned"]["gpu"] = "L4"
    if case == "lo":
        rows[0]["lo"] = False
    if case == "protocol":
        data["protocol"] = D
    if case == "malformed":
        data["previous"] = [None]
    if case == "extra":
        data["label"] = D
    with pytest.raises(ValueError):
        job.structure(data)


def test_paired_calibration_and_exact_budget():
    data = source()
    info = {
        "study": job.STUDY,
        "split": job.DEV,
        "part": 1,
        "job": R,
        "source": D,
        "capacity": 15 * 2**30,
        "transformers": job.VERSION,
        "seconds": 8078.3,
        "calibration_s": 709.0,
        "calibration": {},
        "peak_bytes": 5 * 2**30,
        "blocks": [
            {"lo": r["lo"], "hi": r["hi"], "sha": D, "evidence": {}}
            for r in data["packets"]
        ],
    }
    with (
        patch.object(job.pool, "verify") as proof,
        patch.object(job.old, "calibrated") as cal,
    ):
        job.audit(data, info, R, D)
        cal.assert_called_once_with(data["aligned"], {})
        assert proof.call_count == len(data["packets"])
        for key, x in [
            ("calibration_s", 8800),
            ("seconds", 10800.001),
            ("seconds", float("nan")),
            ("capacity", 22 * 2**30),
            ("part", True),
            ("job", "0" * 32),
            ("source", "f" * 64),
            ("blocks", info["blocks"][1:]),
            ("transformers", "9.99"),
        ]:
            with pytest.raises(ValueError):
                job.audit(data, info | {key: x}, R, D)
        with (
            patch.object(job.pool, "verify", side_effect=ValueError("mismatch")),
            pytest.raises(ValueError, match="mismatch"),
        ):
            job.audit(data, info, R, D)


def test_fresh_reservation_and_no_restarts(tmp_path, monkeypatch):
    from scripts import v6_crosswave_assignment as remote

    monkeypatch.setattr(job, "OUTPUT", tmp_path)
    monkeypatch.setattr(job, "REPORTS", tmp_path)
    q = job.folder(R)
    q.mkdir()
    job.write(q / "source.json", source(0))
    pin = job.sha(q / "source.json")
    with (
        patch.object(remote, "execute", side_effect=RuntimeError("numerics")),
        pytest.raises(RuntimeError),
    ):
        job.dispatch([], R, job.DEV, 0, pin)
    with pytest.raises(FileExistsError):
        job.may_start(job.DEV, 0)
    assert job.attempt(job.DEV, 0).exists() and not (q / "unassigned.json").exists()


def test_no_assignment_preserves_marker(tmp_path, monkeypatch):
    from scripts import v6_crosswave_assignment as remote

    monkeypatch.setattr(job, "OUTPUT", tmp_path)
    monkeypatch.setattr(job, "REPORTS", tmp_path)
    q = job.folder(R)
    q.mkdir()
    job.write(q / "source.json", source(0))
    pin = job.sha(q / "source.json")
    with (
        patch.object(remote, "execute", side_effect=remote.NoCapacity(D)),
        pytest.raises(remote.NoCapacity),
    ):
        job.dispatch([], R, job.DEV, 0, pin)
    assert not job.attempt(job.DEV, 0).exists()
    assert job.read(q / "unassigned.json") == job.reservation(R, job.DEV, 0, pin)


def test_staged_payload_roundtrip_without_a_runtime(tmp_path):
    from zipfile import ZipFile

    full = original()
    files = {
        k: Path("src", k) if k.startswith("adaptive_s2s/") else Path(k)
        for k in job.a.CODE
    }
    files[job.a.HERE.name] = job.a.HERE
    parts = tmp_path / "source"
    parts.mkdir()
    for part in job.old.PARTS:
        path = parts / part
        path.write_bytes(part.encode())
        files[part] = path
    for i, row in enumerate(full["packets"]):
        path = parts / f"sample_{i}"
        path.write_bytes(str(i).encode())
        files[row["path"]] = path
        row["sha"] = job.sha(path)
    full["files"] = {name: job.sha(path) for name, path in files.items()}
    full["trainer"] = full["files"][job.a.HERE.name]
    work = tmp_path / "work"
    work.mkdir()
    destination = tmp_path / "download"
    staged, meta = job.inputs((files, full, D, job.sha(job.HERE)), 2, [D, "1" * 64])
    cmd, pin = job.command(work, destination, R, staged, meta)
    assert cmd[:6] == ["colab-pool", "run", "--account", "auto", "--gpu", "T4"]
    assert cmd[cmd.index("--timeout") + 1] == "10800"
    assert cmd.count("--download") == 7
    assert job.sha(destination / "source.json") == pin
    remote = tmp_path / "remote"
    remote.mkdir()
    for i, flag in enumerate(cmd):
        if flag != "--upload":
            continue
        source, device = cmd[i + 1].split(":")
        origin = Path(source)
        assert device == "/content/" + origin.name
        assert origin.stat().st_size <= job.old.MAX_TRANSFER
        if origin.suffix == ".zip":
            with ZipFile(origin) as z:
                for entry in z.namelist():
                    assert entry in {*staged, "source.json"}
                    assert not (remote / entry).exists()
                z.extractall(remote)
        else:
            (remote / origin.name).write_bytes(origin.read_bytes())
    assert job.verify_files(remote, pin) == meta
    assert {str(p.relative_to(remote)) for p in remote.rglob("*") if p.is_file()} == {
        *staged,
        "source.json",
    }
    assert (remote / meta["packets"][0]["path"]).read_bytes() == b"112"
    assert (remote / meta["packets"][-1]["path"]).read_bytes() == b"155"
    (remote / meta["packets"][0]["path"]).write_bytes(b"0")
    with pytest.raises(ValueError, match="Changed staged file"):
        job.verify_files(remote, pin)


def test_verified_tree_and_parent_bindings(tmp_path, monkeypatch):
    monkeypatch.setattr(job, "OUTPUT", tmp_path)
    root = job.folder(R)
    root.mkdir()
    data = source(1)
    job.write(root / "source.json", data)
    pin = job.sha(root / "source.json")
    job.write(job.attempt(job.DEV, 1), job.reservation(R, job.DEV, 1, pin))
    job.write(root / "complete.json", {"blocks": []})
    blocks = []
    for j, r in enumerate(data["packets"]):
        path = root / job.old.target(j, r["lo"])
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(f"{j}".encode())
        blocks.append((r["lo"], r["hi"], path, job.sha(path)))
    with (
        patch.object(job, "inputs", return_value=({}, data)),
        patch.object(job, "audit"),
        patch.object(job.old, "blocks", return_value=blocks),
    ):
        proof, paths = job.verified(None, 1, [D], R)
        assert proof["first"] == 3584 and proof["end"] == 7106
        assert paths[0][:2] == (3584, 3648) and paths[-1][:2] == (7104, 7106)
        rogue = root / "spare"
        rogue.touch()
        with pytest.raises(ValueError, match="output tree"):
            job.verified(None, 1, [D], R)
        rogue.unlink()
        blocks[0][2].unlink()
        blocks[0][2].symlink_to(blocks[1][2])
        with pytest.raises(ValueError, match="output tree"):
            job.verified(None, 1, [D], R)
        job.attempt(job.DEV, 1).write_text("{}")
        with pytest.raises(ValueError, match="metadata"):
            job.verified(None, 1, [D], R)


def test_archive_windows_require_previous_commits(tmp_path, monkeypatch):
    monkeypatch.setattr(job, "REPORTS", tmp_path)
    base = ({}, original(), D, D)
    with pytest.raises(ValueError):
        job.chain(base, 1)
    with pytest.raises(ValueError):
        job.inputs(base, 2, [D])
    with pytest.raises(ValueError):
        job.bounds(job.CALIBRATION, 0)
