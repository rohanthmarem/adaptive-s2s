from copy import deepcopy

import numpy as np
import pytest
from test_v6_action_seed_gpu import arrange

from scripts import v6_action_repeat_report as report


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("action")
    model, plan, stamp = arrange(root)
    out = root / "completed"
    out.mkdir()
    record = report.worker.experiment(model, plan, stamp, root, out)
    zero = out / "zero.npz"
    grid = dict(np.load(zero))
    grid["logp"] = -np.tile(np.arange(1, 10, dtype=np.float32), (5, 1))
    grid["logp"][4, 1] += 0.00005
    np.savez(zero, **grid)
    record["outputs"] = {p.name: report.ps.digest(p) for p in out.iterdir()}
    return out, record, plan, stamp


def test_reproduces_the_equality_stop_and_preserves_output_bytes(run):
    out, record, _, _ = run
    original = deepcopy(record)
    with pytest.raises(ValueError, match="inconsistent zero"):
        report.decoded.audit(*run)
    result = report.verify(*run, [5, 4])
    assert record == original
    assert result["unequal_to_first"] == 1 and result["comparisons"] == 16
    assert record["outputs"] == {p.name: report.ps.digest(p) for p in out.iterdir()}


@pytest.mark.parametrize(
    "defect",
    [
        "source",
        "reset",
        "fit",
        "validation",
        "files",
        "equality",
        "truncated",
        "drift",
        "other_arm",
    ],
)
def test_reject_unrelated_failures(tmp_path, run, defect):
    from shutil import copytree

    out, r, p, s = deepcopy(run)
    target = tmp_path / "edited"
    copytree(out, target)
    if defect == "source":
        r["outputs"]["exchange.pt"] = "0" * 64
    if defect == "reset":
        r["wiring"]["reset"] = False
    if defect == "fit":
        r["arms"]["action"]["swaps"][0] += 1
    if defect == "validation":
        r["arms"]["action"]["validation"][1] += 1
    if defect == "files":
        del r["outputs"]["vocabulary.npz"]
    if defect in ("truncated", "equality", "drift", "other_arm"):
        path = target / ("untrained.npz" if defect == "other_arm" else "zero.npz")
        pack = dict(np.load(path))
        if defect == "truncated":
            pack["lengths"][1, 0] = 0
        if defect == "equality":
            pack["logp"][:] = pack["logp"][0]
        if defect == "drift":
            pack["logp"][0, 2] += 0.25
        if defect == "other_arm":
            pack["logp"][0, 2] = float("nan")
        np.savez(path, **pack)
        r["outputs"][path.name] = report.ps.digest(path)
    with pytest.raises(ValueError):
        report.verify(target, r, p, s, [5, 4])


def test_registration_does_not_allow_a_fresh_trial():
    with pytest.raises(ValueError):
        report.checked("e" * 32)


def test_different_partitions_do_not_share_markers():
    assert report.PRED != report.data.PRED and report.RESULT != report.data.RESULT
