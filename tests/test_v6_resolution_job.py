import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts import run_v6_resolution as job
from scripts import v6_resolution_gpu as gpu


@pytest.fixture()
def tiny(tmp_path):
    spec = json.loads(job.PLAN.read_bytes())
    a = spec["source"]
    a.update(windows=5, shards=2, path=str(tmp_path))
    entries = []
    for i, n in enumerate((3, 2)):
        path = tmp_path / f"ssl_{i:03d}.npz"
        np.savez_compressed(
            path,
            **{
                k: np.full((n, *shape), i, dtype=dtype)
                for k, (dtype, *shape) in a["inputs"].items()
            },
        )
        entries.append({"examples": n, "path": path.name, "sha256": gpu.digest(path)})
    record = {
        "version": "window64-centred-teachers-projection96-1",
        "teacher": a["teacher"],
        "wavlm": a["wavlm"],
        "seconds": dict.fromkeys(a["collections"], a["seconds_per_window"]),
        "records": {"someone": {"identity": "pii", "sample": "must-not-send"}},
        "shards": entries,
    }
    (tmp_path / "ssl.json").write_text(json.dumps(record))
    a["sha"] = gpu.digest(tmp_path / "ssl.json")
    return spec, record, tmp_path


def test_strip_private_index_and_tensor_order(tiny):
    p, d, folder = tiny
    rows = job.index_rows(p)
    assert rows == d["shards"]
    assert not re.search(r"records|someone|pii|must-not-send", json.dumps(rows))
    arrays = gpu.load_data(folder, p, rows, "cpu")
    assert set(arrays) == {"x", "speech", "mid", "final"}
    assert arrays["x"].shape == (5, 64, 4, 42)
    assert arrays["x"][:3].count_nonzero() == 0 and arrays["x"][3:].min() == 1
    assert arrays["final"].dtype == torch.float16


@pytest.mark.parametrize(
    "key",
    [
        "extra",
        "order",
        "name",
        "sum",
        "dtype",
        "shape",
        "values",
        "duplicate",
        "count",
        "traversal",
        "hash",
    ],
)
def test_preupload_rejection(tiny, key):
    p, d, folder = tiny
    rows = d["shards"]
    path = folder / rows[0]["path"]
    if key in ("dtype", "extra", "values", "shape"):
        with np.load(path, allow_pickle=False) as z:
            data = dict(z)
        if key == "dtype":
            data["speech"] = data["speech"].astype(np.float32)
        if key == "shape":
            data["x"] = data["x"].reshape(3, 64, 42, 4)
        if key == "values":
            data["final"][0, 0] = np.nan
        if key == "extra":
            data["speaker_id"] = np.zeros(3)
        np.savez(path, **data)
        rows[0]["sha256"] = gpu.digest(path)
    elif key == "name":
        rows[0]["path"] = "customer.npz"
    elif key == "sum":
        d["seconds"]["ami"] += 1
    elif key == "order":
        rows.reverse()
    elif key == "hash":
        rows[1]["sha256"] = "0" * 64
    elif key == "count":
        rows[0]["examples"] += 1
    elif key == "duplicate":
        rows[1] = rows[0].copy()
    elif key == "traversal":
        rows[0]["path"] = "../ssl_000.npz"
    manifest = folder / "ssl.json"
    manifest.write_text(json.dumps(d))
    p["source"]["sha"] = gpu.digest(manifest)
    with pytest.raises(ValueError):
        job.index_rows(p)


def test_upload_reassembly_and_hash_lock(tmp_path):
    expected = hashlib.sha256(b"abc").hexdigest()
    dst = tmp_path / "net.pt"
    for i, block in enumerate((b"a", b"bc")):
        (tmp_path / f"net.pt.part{i:03d}").write_bytes(block)
    gpu.restore(tmp_path, "net.pt", expected)
    assert dst.read_bytes() == b"abc"
    dst.write_bytes(b"changed")
    with pytest.raises(ValueError):
        gpu.restore(tmp_path, "net.pt", expected)
    with pytest.raises(ValueError):
        gpu.restore(tmp_path, "../net.pt", expected)


def test_never_collects_unregistered_outputs(tmp_path):
    run = "e" * 32
    folder = tmp_path / "tmp"
    folder.mkdir()
    src = folder / "main.py"
    src.write_text("raise SystemExit(0)")
    files = {src.name: src}
    manifest = {"job": run, "files": {src.name: gpu.digest(src)}}
    cmd = job.command(folder, tmp_path / "result", files, manifest, program=src.name)
    assert cmd[:6] == ["colab-pool", "run", "--account", "auto", "--gpu", "T4"]
    expected = {"ordered.pt", "mean.pt", "shuffled.pt", "receipt.json"}
    assert {
        Path(cmd[i + 1].split(":")[0]).name for i, k in enumerate(cmd) if k == "--download"
    } == expected
    assert cmd[cmd.index("--timeout") + 1] == "20300"
    assert cmd.count("--download-on-fail") == 1


def test_registered_index_is_fixed(tiny):
    p, d, folder = tiny
    (folder / "ssl.json").write_text(json.dumps(d) + " ")
    with pytest.raises(ValueError):
        job.index_rows(p)
