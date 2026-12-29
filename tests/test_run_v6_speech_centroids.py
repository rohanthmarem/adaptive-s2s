import json

import pytest

from scripts import run_v6_speech_centroids as job


def test_verified_source_and_assets_only(monkeypatch):
    paths = {
        "test_small.npz": "x",
        "test_language.npz": "x",
        "direction.npz": "x",
        "frozen.pt": "x",
    }
    monkeypatch.setattr(job.origin, "files", lambda: paths)
    monkeypatch.setattr(job.centroids, "prepare", lambda: {"table": {"sha": "123"}})
    monkeypatch.setattr(job.ps, "digest", lambda _: "123")
    supplied = job.files()
    assert set(supplied) - set(paths) == {
        "centroids.json",
        "centroids.npy",
        "centroids_inputs.json",
        "inkling_duplex/speech_centroids.py",
        "v6_speech_centroids_gpu.py",
    }
    monkeypatch.setattr(job.ps, "digest", lambda _: "456")
    with pytest.raises(ValueError):
        job.files()


@pytest.mark.parametrize(
    "extra",
    ["train_small.npz", "held.wav", "p.npy", "label.pt", "private.safetensors", "centroids.json"],
)
def test_no_other_assets(monkeypatch, extra):
    paths = {
        "test_small.npz": "x",
        "test_language.npz": "x",
        "direction.npz": "x",
        "frozen.pt": "x",
        extra: "x",
    }
    monkeypatch.setattr(job.origin, "files", lambda: paths)
    monkeypatch.setattr(job.centroids, "prepare", lambda: {"table": {"sha": "a"}})
    monkeypatch.setattr(job.ps, "digest", lambda _: "a")
    with pytest.raises(ValueError):
        job.files()


@pytest.mark.parametrize("value", [".", "../x", "0" * 31, 7, "", "aaaa-bbb-ccc", "A" * 32])
def test_job_identity(value):
    with pytest.raises(ValueError):
        job.folder(value)
    assert job.folder("1" * 32).name == "1" * 32


def outputs(tmp_path):
    signature = {"files": {"frozen.pt": "abc"}}
    marker = tmp_path / "source.json"
    marker.write_text(json.dumps(signature))
    files = {}
    for key in job.worker.output_names(job.PLAN):
        name = key + ".npz"
        path = tmp_path / name
        path.write_bytes(b"example")
        files[name] = job.ps.digest(path)
    record = {"job": "a" * 32, "source": job.ps.digest(marker), "outputs": files}
    (tmp_path / "complete.json").write_text(json.dumps(record))
    return record, signature


def test_download(tmp_path):
    receipt, expected = outputs(tmp_path)
    assert job.download(tmp_path, receipt["job"], expected) == receipt


@pytest.mark.parametrize("change", ["source", "job", "extra", "missing", "hash", "link", "oracle"])
def test_fail_closed_on_payload_drift(tmp_path, change):
    receipt, expected = outputs(tmp_path)
    path = tmp_path / "legacy.npz"
    if change == "source":
        expected["study"] = "different"
    if change == "job":
        receipt["job"] = "b" * 32
    if change == "extra":
        (tmp_path / "extra").touch()
    if change == "missing":
        path.unlink()
    if change == "hash":
        path.write_bytes(b"more")
    if change == "link":
        path.unlink()
        path.symlink_to(tmp_path / "grid.npz")
    if change == "oracle":
        (tmp_path / "oracle.npz").touch()
    with pytest.raises(ValueError):
        job.download(tmp_path, receipt["job"], expected)


def test_overwrite_denied(tmp_path, monkeypatch):
    monkeypatch.setattr(job, "PREDICTIONS", tmp_path)
    with pytest.raises(FileExistsError):
        job.launch(False)


def test_local_trajectory_is_bound_by_its_digest_separately_from_git(monkeypatch, tmp_path):
    matrix = tmp_path / "centroids.npy"
    matrix.write_bytes(b"never-versioned")
    spec = {"file": matrix.name, "sha": job.ps.digest(matrix)}
    data = {
        "centroids.npy": matrix,
        "frozen.pt": "local",
        "centroids_inputs.json": tmp_path / "r.json",
    }

    def parent(entries):
        assert "centroids.npy" not in entries
        assert entries == {"centroids_inputs.json": tmp_path / "r.json", "frozen.pt": "local"}
        return {
            "files": {"centroids_inputs.json": "stub", "frozen.pt": "prior"},
            "checks": {},
            "runner": "parent",
            "trainer": "trainer",
        }

    monkeypatch.setattr(job.origin, "source", parent)
    monkeypatch.setattr(job.ps, "committed", lambda _: "stub")
    monkeypatch.setattr(job.centroids, "TABLE", matrix)
    monkeypatch.setattr(job.centroids, "INPUTS", data["centroids_inputs.json"])
    monkeypatch.setattr(job.ps, "checked", lambda *_: {"table": spec})
    expected = job.source(data)
    assert expected["files"]["centroids.npy"] == spec["sha"]
    assert data["centroids.npy"] == matrix
    for bad in (
        data | {"centroids.npy": tmp_path / "wrong"},
        {k: v for k, v in data.items() if k != "centroids.npy"},
    ):
        with pytest.raises(ValueError):
            job.source(bad)
    matrix.write_bytes(b"changed")
    with pytest.raises(ValueError):
        job.source(data)
