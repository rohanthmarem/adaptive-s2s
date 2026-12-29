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


class ReferenceAttention:
    def __init__(self):
        self.training = False
        self.alibi_biases = {}
        self.observations = []

    def extract_features(self, x):
        from funasr.models.emotion2vec.base import get_alibi_bias

        bias = get_alibi_bias(self.alibi_biases, len(x), x.size(1), 4, x.dtype, x.device)
        self.observations.append(sum(t.numel() for t in self.alibi_biases.values()))
        return {"x": bias.clone()}


def test_real_alibi_implementation_exact_for_alternating_lengths_and_batches():
    import torch

    original = ReferenceAttention()
    local = ReferenceAttention()
    lean = source.BatchTeacher(local)
    for n, frames in ((8, 22), (1, 161), (3, 60), (1, 192), (8, 12)):
        x = torch.zeros(n, frames)
        expected = original.extract_features(x)["x"]
        found = lean.extract_features(x)["x"]
        assert torch.equal(expected, found)
        assert local.observations[-1] == 4 * n * frames**2
        assert not local.alibi_biases
    assert max(original.observations) == 8 * max(local.observations)


def test_cached_bias_released_even_if_teacher_raises():
    teacher = ReferenceAttention()

    def fail(x):
        teacher.alibi_biases["pending"] = x
        raise LookupError("interrupted")

    teacher.extract_features = fail
    with pytest.raises(LookupError):
        source.BatchTeacher(teacher).extract_features(object())
    assert not teacher.alibi_biases


@pytest.mark.parametrize("value", [None, [], (), {"already_used": object()}])
def test_refuse_unknown_or_in_use_teacher_cache(value):
    teacher = ReferenceAttention()
    teacher.alibi_biases = value
    with pytest.raises(ValueError):
        source.BatchTeacher(teacher)


def test_extraction_requires_frozen_teacher():
    teacher = ReferenceAttention()
    teacher.training = True
    with pytest.raises(ValueError):
        source.BatchTeacher(teacher)


def test_new_observations_match_every_retained_teacher_byte(tmp_path):
    path = tmp_path / "prior.npz"
    meta = {"code": "original", "other": 1}
    arrays = values()
    save(path, meta, arrays)
    stamp = source.digest(path)
    ticks = np.array([9, 1], np.int32)
    source.compare_original(path, meta, ticks, stamp, arrays["pooled"])
    altered = arrays["pooled"].copy()
    altered[0, 0] = np.nextafter(1.0, 2.0)
    with pytest.raises(ValueError):
        source.compare_original(path, meta, ticks, stamp, altered)
    with pytest.raises(ValueError):
        source.compare_original(path, meta, ticks, "wrong", arrays["pooled"])
    with pytest.raises(ValueError):
        source.compare_original(path, meta | {"other": 2}, ticks, stamp, arrays["pooled"])
