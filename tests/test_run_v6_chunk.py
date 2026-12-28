import json
from pathlib import Path

import numpy as np
import pytest

from scripts import run_v6_chunk as run
from scripts import v6_chunk_gpu as gpu


def records():
    train, val, hold, more = [
        {
            "id": str(i),
            "corpus": "cremad",
            "n_ticks": i + 1,
            "speaker": f"p{i}",
            "fold": fold,
            "label": "secret",
            "path": "hidden",
        }
        for i, fold in enumerate([2, 4, -1, 0])
    ]
    index = {"processed": 3, "ids": ["0", "1", "3"], "encoder": "pinned"}
    return [train, val, hold, more], index


def test_training_slices_advance_over_validation_but_not_absent_test():
    rows, index = records()
    a = np.repeat([2, 4, 0], [4, 8, 16]).astype(np.float16)
    source = np.broadcast_to(a[:, None], (28, 512))
    intervals = run.selection(rows, index, source, "pinned")
    assert intervals == [(0, 4), (12, 28)]


@pytest.mark.parametrize(
    "fault",
    [
        "duplicate",
        "held",
        "ordering",
        "length",
        "private",
        "missing",
        "identity",
        "encoder",
        "shape",
        "dtype",
    ],
)
def test_row_filter_fails_on_mixups(fault):
    rows, index = records()
    source = np.ones((28, 512), dtype=np.float16)
    if fault == "duplicate":
        rows[2]["id"] = rows[1]["id"]
    if fault == "held":
        rows[0]["speaker"] = rows[2]["speaker"]
    if fault == "ordering":
        index["ids"].reverse()
    if fault == "length":
        rows[0]["n_ticks"] = 0
    if fault == "private":
        rows[0]["corpus"] = "personal"
    if fault == "missing":
        index["processed"] = 2
    if fault == "identity":
        rows[0]["fold"] = 9
    if fault == "encoder":
        index["encoder"] = "wrong"
    if fault == "shape":
        source = source[:-1]
    if fault == "dtype":
        source = source.astype(np.float32)
    with pytest.raises(ValueError):
        run.selection(rows, index, source, "pinned")


def test_shard_exact_contents_and_constant_replay(tmp_path):
    rows, index = records()
    source = np.repeat([2, 4, 0], [4, 8, 16]).astype(np.float16)
    x = np.broadcast_to(source[:, None], (28, 512))
    intervals = run.selection(rows, index, x, "pinned")
    files = run.export(x, intervals, tmp_path, 18000)
    assert len(files) == 2
    assert files == run.export(x, intervals, tmp_path, 18000)
    samples = [s for name in files for s in gpu.read_pack(tmp_path / name)]
    assert [len(t) for t in samples] == [4, 16]
    assert [int(s.max()) for s in samples] == [2, 0]
    (tmp_path / next(iter(files))).write_bytes(b"changed")
    with pytest.raises(ValueError):
        run.export(x, intervals, tmp_path, 18000)


def test_request_uses_only_file_hashes_and_counts():
    job = "0" * 32
    proof = {
        "n": 5778,
        "frames": 779792,
        "packs": {"features_000.npz": "a" * 64},
        "sensitive": "never",
    }
    inputs = {
        "plan.json": "c" * 64,
        "v6_chunk_gpu.py": "d" * 64,
        "adaptive_s2s/chunk_teacher.py": "e" * 64,
    }
    req = run.request(proof, inputs, job)
    assert req == {
        "job": job,
        "shards": list(proof["packs"]),
        "n": 5778,
        "frames": 779792,
        "files": inputs | proof["packs"],
    }
    for bad in ("../oops", "private.npz", "features_001.npz", "request.json"):
        with pytest.raises(ValueError):
            run.request(proof | {"packs": {bad: "a" * 64}}, inputs, job)
    with pytest.raises(ValueError):
        run.request(proof, inputs | {"meta.json": "b" * 64}, job)


def test_protocol_is_pinned():
    cfg = json.loads(Path("experiments/encoder_v6/chunk_teacher_plan.json").read_bytes())
    assert run.design() == cfg
    assert run.design()["data"]["training_folds"] == [0, 1, 2, 3]
