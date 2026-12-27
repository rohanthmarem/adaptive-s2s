import json

import numpy as np
import pytest

from scripts import v6_nv_hold as study


def sample():
    return {
        "phase": "dev",
        "protocol": study.digest(study.GROWTH),
        "supervision": "automatic",
        "primary": study.SPEC["evaluation"]["primary"],
        "studies": {"x": {"outputs": {k + ".pt": k for k in study.SPEC["arms"]}}},
        "all": {
            "arms": {key: {"score": n / 10} for n, key in enumerate(study.SPEC["arms"])}
        },
    }


def test_freeze_uses_only_predeclared_mean_score_and_requires_each_baseline(tmp_path):
    report = sample()
    ref = "acoustic_frames"
    report["all"]["arms"][ref]["score"] = 0.99
    lock = study.selection(report)
    assert lock["selected"] == ref
    assert lock["checkpoints"][ref] == {"job": "x", "sha": ref}
    path = tmp_path / "lock.json"
    study.write_once(path, lock)
    study.write_once(path, lock)
    assert json.loads(path.read_bytes()) == lock
    with pytest.raises(ValueError):
        study.write_once(path, lock | {"selected": "v5"})
    del report["all"]["arms"]["v5"]
    with pytest.raises(ValueError):
        study.selection(report)


def test_disallow_held_or_duplicate_checkpoint_selection():
    report = sample()
    with pytest.raises(ValueError):
        study.selection(report | {"phase": "hold"})
    report["studies"]["other"] = report["studies"]["x"]
    with pytest.raises(ValueError):
        study.selection(report)


def test_readout_binds_scores_to_correct_arm_number_of_clips_and_pack_hash(tmp_path):
    path = tmp_path / "arm.npz"
    pred = np.full((7, 3), 0.22)
    tags = {"arm": "test", "lock": "x", "inputs": "y"}
    study.save_scores(path, pred, tags)
    np.testing.assert_array_equal(study.load_scores(path, 7, tags), pred)
    for key in tags:
        with pytest.raises(ValueError):
            study.load_scores(path, 7, tags | {key: "other"})
    with pytest.raises(ValueError):
        study.load_scores(path, 8, tags)
    pred[1, 0] = np.nan
    with pytest.raises(ValueError):
        study.save_scores(tmp_path / "nan.npz", pred, tags)
