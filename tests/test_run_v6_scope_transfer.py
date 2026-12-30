from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pytest

from scripts import run_v6_scope_transfer as job
from scripts import v6_scope_report as audit


def all_margins():
    return {
        f"{p}_{arm}": np.zeros((seeds, n), np.float32)
        for p, n in job.PANELS.items()
        for arm, seeds in job.ARMS.items()
    }


def test_only_registered_live_inputs():
    assert len(job.ASSETS) == 7
    assert set(job.FILES) == {job.HERE.name, "v6_scope_fit.py", *job.CODE, *job.ASSETS}
    assert (
        job.header(
            {k: job.ASSETS.get(k, job.CODE.get(k, "0" * 64)) for k in job.FILES}
        )["model"]["frozen_eval"]
        is True
    )
    for name in (*job.CODE, *job.ASSETS):
        files = {k: job.ASSETS.get(k, job.CODE.get(k, "0" * 64)) for k in job.FILES}
        files[name] = "f" * 64
        with pytest.raises(ValueError):
            job.header(files)


def test_original_panel_types(tmp_path):
    arrays = all_margins()
    file = tmp_path / "all.npz"
    np.savez(file, **arrays)
    result = job.read_margins(file)
    assert result["p48"]["attention"].shape == (3, 960)
    assert all(set(x) == set(job.ARMS) for x in result.values())
    for bad in (
        {"p45_topic": np.zeros((1, 126))},
        {"p45_base": np.zeros((126,), np.float32)},
        {"p48_mean": np.ones((3, 960))},
        {"p44_mean": np.full((3, 1152), np.nan, np.float32)},
    ):
        np.savez(file, **(arrays | bad))
        with pytest.raises(ValueError):
            job.read_margins(file)


def test_training_fields_do_not_travel_to_panels(tmp_path):
    inputs = {
        "ids": np.arange(2),
        "prior": np.arange(2),
        "current": np.arange(2),
        "cue": np.arange(2),
    }
    np.savez(tmp_path / "p45.npz", **inputs, target=np.ones(2))
    with pytest.raises(ValueError):
        job.table(tmp_path, "p45")
    np.savez(tmp_path / "train.npz", **inputs)
    with pytest.raises(ValueError):
        job.table(tmp_path, "train")
    np.savez(tmp_path / "p45.npz", **inputs)
    assert set(job.table(tmp_path, "p45")) == set(inputs)


def test_reject_redirect_and_malformed_job(tmp_path):
    for bad in ("..", "x" * 32, "a" * 31, "A" * 32):
        with pytest.raises(ValueError):
            job.folder(bad)
    p = tmp_path / "a"
    p.write_text("1")
    (tmp_path / "b").symlink_to(p)
    with pytest.raises(ValueError):
        audit.checked(tmp_path / "b")


def test_grade_requires_committed_freeze():
    with (
        TemporaryDirectory() as tmp,
        patch.object(job, "PRED", Path(tmp) / "scope_predictions.json"),
        pytest.raises(ValueError, match="Missing or redirected"),
    ):
        audit.frozen()
