import numpy as np
import pytest

from scripts import v6_persian_teacher as source
from scripts.v6_cache import save


def values():
    return {"pooled": np.ones((2, 1536), np.float64), "frames": np.array(38)}


def test_receipt_round_trip_preserves_exact_hidden_moments_and_no_second_compute(tmp_path):
    path = tmp_path / "bank.npz"
    marker = {"block": 0}
    sizes = np.array([9, 1], np.int32)
    x, key = source.reference(path, marker, sizes, values)
    y, again = source.reference(path, marker, sizes, lambda: pytest.fail("recomputed"))
    assert key == again == source.digest(path)
    np.testing.assert_array_equal(values()["pooled"], x)
    np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize(
    "problem",
    [
        "fields",
        "rank",
        "dtype",
        "missing",
        "frames",
        "counter",
        "negative",
        "infinite",
        "ticks",
        "empty",
    ],
)
def test_complete_teacher_uses_whole_ticks_and_population_sd(tmp_path, problem):
    path = tmp_path / "bad.npz"
    item = values()
    ticks = np.array([9, 1], np.int32)
    if problem == "fields":
        item["extra"] = np.arange(3)
    if problem == "rank":
        item["pooled"] = item["pooled"].ravel()
    if problem == "dtype":
        item["pooled"] = item["pooled"].astype(np.float16)
    if problem == "missing":
        item["pooled"] = item["pooled"][:1]
    if problem == "frames":
        item["frames"] = np.array(40)
    if problem == "counter":
        item["frames"] = np.array([38])
    if problem == "negative":
        item["pooled"][1, 800] = -0.1
    if problem == "infinite":
        item["pooled"][1, 750] = np.nan
    if problem == "ticks":
        ticks[0] = 0
    if problem == "empty":
        ticks = ticks[:0]
    with pytest.raises(ValueError):
        source.reference(path, {}, ticks, lambda: item)
    assert not path.exists()


@pytest.mark.parametrize(
    "problem", ["partial", "corrupt", "reordered", "schema", "link", "side_link"]
)
def test_stale_or_redirected_targets_never_overwrite_a_prior_observation(tmp_path, problem):
    path = tmp_path / "block.npz"
    item = values()
    if problem == "schema":
        item["frames"] += 1
    save(path, {"fold": 0}, item)
    if problem == "partial":
        path.unlink()
    if problem == "corrupt":
        path.write_bytes(path.read_bytes() + b"x")
    if "link" in problem:
        target = path if problem == "link" else path.with_suffix(".json")
        location = target.rename(tmp_path / "other")
        target.symlink_to(location)
    with pytest.raises(ValueError):
        source.reference(
            path,
            {"fold": int(problem == "reordered")},
            np.array([9, 1], np.int32),
            lambda: pytest.fail("overwrote"),
        )


def test_earlier_frozen_predictions_are_required_before_supervision(monkeypatch, tmp_path):
    monkeypatch.setattr(source.data, "RESULT", tmp_path / "missing.json")
    with pytest.raises((ValueError, FileNotFoundError)):
        source.require_frozen()


def test_inconsistent_six_way_basis_rejected():
    cfg = source.protocol()
    assert list(cfg["arms"]) == [
        "small",
        "delta",
        "mv_wide",
        "raw",
        "gated",
        "wf8",
        "teacher",
        "joint",
    ]
    assert cfg["arms"]["joint"] == [
        "small",
        "wide_delta",
        "early",
        "middle",
        "final",
        "wf4",
        "wf8",
        "wf16",
    ]
    assert cfg["source"]["usable"] == source.data.N
