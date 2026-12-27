import hashlib
import json

import numpy as np
import pytest

from scripts import run_v6_paper_nv as combine


def test_export_reuses_the_unmodified_benchmark_readout_and_splits(tmp_path):
    program = combine.export(tmp_path)
    compiled = program.read_text()
    assert "def run_fold" in compiled and "class Readout" in compiled
    assert "def clip_folds" in compiled and "def speaker_folds" in compiled
    assert "torch.randperm(len(train), device=y.device)" in compiled
    assert "def aligned" not in compiled
    assert "def require_independent" not in compiled
    with pytest.raises(ValueError, match="source"):
        combine.export(tmp_path, {k: "e" * 64 for k in combine.SPEC["shared"]})


def test_study_excludes_acted_pretraining_and_audits_fold_coverage():
    assert combine.SPEC["select"] is False
    assert combine.SPEC["scope"] == "additional_automatic_supervision"
    assert combine.SPEC["primary"] == ["joint", "frozen12"]
    indices = np.arange(8)
    parts = [
        (np.array([4, 5, 6, 7]), np.array([0, 0, 0, 0])),
        (indices[:4], np.zeros(4, int)),
    ]
    assert combine.gather(parts, 8).tolist() == [0] * 8
    for bad in (
        parts[:1],
        parts * 2,
        [(indices, indices + 1)],
        [(indices, np.zeros(8, bool))],
    ):
        with pytest.raises(ValueError):
            combine.gather(bad, 8)


def test_local_and_cuda_libraries_must_use_the_same_clip_order(tmp_path):
    values = {"ids": ["a", "b"], "labels": [2, 3], "actors": ["a", "b"]}
    path = tmp_path / "audio.npz"
    np.savez(path, **values)
    ids = hashlib.sha256(json.dumps(values["ids"]).encode()).hexdigest()
    assert combine.alignment(path, ids)[0].tolist() == [2, 3]
    with pytest.raises(ValueError, match="order"):
        combine.alignment(path, "d" * 64)
