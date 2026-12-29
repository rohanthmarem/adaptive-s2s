import numpy as np
import pytest

from scripts import v6_persian_pool as features
from scripts.v6_cache import digest, save


def test_source_partitions_keep_all_old_and_gated_fields():
    plan = features.specification()
    assert plan["encoding"]["models"] == features.transfer.fit.ARMS
    assert plan["encoding"]["baselines"] == features.legacy.model_names()
    assert set(features.GROUPS) == {"old", "raw", "wf"}
    assert features.GROUPS["old"] == features.legacy.views.PLAN["widths"]
    assert features.GROUPS["raw"] == dict.fromkeys(["raw4", "raw8", "raw16"], 2048)
    assert features.GROUPS["wf"] == dict.fromkeys(["wf4", "wf8", "wf12", "wf16"], 2048)
    assert set(features.GROUPS["old"]) >= set(features.transfer.pool.ORIGINAL)


def make(key, n):
    return {k: np.ones((n, v), np.float32) for k, v in features.GROUPS[key].items()}


@pytest.mark.parametrize("key", ["old", "raw", "wf"])
def test_strict_validation_per_tap_and_per_recording(key):
    arrays = make(key, 3)
    features.validate(key, arrays, 3)
    example = next(iter(arrays))
    x = arrays[example]
    for bad in [
        arrays | {"scores": x},
        {},
        arrays | {example: x[:-1]},
        arrays | {example: x.astype("d")},
        arrays | {example: np.full_like(x, np.nan)},
    ]:
        with pytest.raises(ValueError):
            features.validate(key, bad, 3)
    with pytest.raises(ValueError):
        features.validate(key, make(key, 0), 0)
    with pytest.raises(ValueError):
        features.validate("unexpected", arrays, 3)


def test_reuse_existing_verified_blocks_without_evaluating_the_network(tmp_path):
    path = tmp_path / "ordered.npz"
    meta = {"block": 3, "identity": "a"}
    calls = []

    def build():
        calls.append(1)
        return make("wf", 3)

    with pytest.raises(ValueError):
        features.packet(path, "wf", 3, meta)
    result = features.packet(path, "wf", 3, meta, build)
    assert features.packet(path, "wf", 3, meta, build)[1] == digest(path) == result[1]
    assert np.array_equal(result[0]["wf4"], make("wf", 3)["wf4"])
    with pytest.raises(ValueError):
        features.packet(path, "wf", 3, {"block": 4}, build)
    with pytest.raises(ValueError):
        features.packet(path, "wf", 4, meta, build)
    with path.open("ab") as f:
        f.write(b"tamper")
    with pytest.raises(ValueError):
        features.packet(path, "wf", 3, meta, build)
    assert calls == [1]


def test_reject_extra_metadata_even_when_archive_hash_is_current(tmp_path):
    path = tmp_path / "wrong.npz"
    save(path, {}, make("old", 3) | {"label": np.zeros(3)})
    with pytest.raises(ValueError):
        features.packet(path, "old", 3, {})


def test_paths_require_frozen_heads_and_forbid_existing_capture(tmp_path, monkeypatch):
    monkeypatch.setattr(features.data, "SPEECH", tmp_path / "features.json")
    monkeypatch.setattr(features.data, "PRED", tmp_path / "predictions.json")
    monkeypatch.setattr(features.transfer.pool, "FIT", tmp_path / "fit.json")
    with pytest.raises(ValueError):
        features.require(True)
    features.transfer.pool.FIT.write_text("{}")
    monkeypatch.setattr(features, "committed", lambda p: {"models": features.transfer.fit.ARMS})
    features.require(True)
    for path in (features.data.PRED, features.data.SPEECH):
        path.write_text("{}")
        with pytest.raises(ValueError):
            features.require(True)
        features.require(False)
        path.unlink()


def test_paired_source_checks_span_counts_and_the_exact_samples():
    ticks = np.array([1, 2], np.int32)
    waves = [np.ones(int(t) * 1280, np.float32) for t in ticks]
    row = {"sha": "source", "n": 2, "ticks": 3}
    features.require_source(row, waves, ticks, "source")
    for change in [{"sha": "moved"}, {"n": 1}, {"ticks": 4}]:
        with pytest.raises(ValueError):
            features.require_source(row | change, waves, ticks, "source")
    with pytest.raises(ValueError):
        features.require_source(row, waves, ticks[::-1], "source")
    with pytest.raises(ValueError):
        features.require_source(row, waves, ticks.astype(float), "source")
