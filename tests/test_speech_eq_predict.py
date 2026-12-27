import numpy as np
import pytest

from scripts import speech_eq_data as data
from scripts import speech_eq_predict as pred


def inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "ROOT", tmp_path)
    monkeypatch.setattr(data, "FEATURES", tmp_path / "features")
    monkeypatch.setattr(data, "INDEX", tmp_path / "index.json")
    monkeypatch.setattr(data, "KEY", tmp_path / "missing.json")
    data.INDEX.write_text("{}")
    data.FEATURES.mkdir()
    parts = []
    for i, n in enumerate([16, 24, 8]):
        path = data.FEATURES / f"test_{i}.npz"
        np.savez(path, x=np.full((n * 4, 42), i), ticks=np.ones(n, np.int32))
        parts.append(
            {
                "name": path.name,
                "sha": pred.digest(path),
                "clips": n,
                "ticks": n,
                "stats": [[1, 2, 3, 4]] * n,
            }
        )
    return {"recordings": [{} for _ in range(6)], "shards": parts}


def test_resuming_masks_loaded_audio_and_stale_shard_is_rejected(tmp_path, monkeypatch):
    index = inputs(tmp_path, monkeypatch)
    source = {"weights": "frozen"}
    seen = []

    def run(path, part):
        assert set(part) == {"name", "sha", "clips", "ticks"}
        seen.append(path.name)
        return np.full((part["clips"], 3), len(seen), np.float32)

    pred.forecast(index, "joint", source, run, stop=lambda: len(seen) >= 2)
    assert len(seen) == 2
    pred.forecast(index, "joint", source, run)
    assert len(seen) == 3
    assert not data.KEY.exists()
    scores = pred.forecast(index, "joint", source)
    assert scores.shape == (6, 8, 3)
    assert np.array_equal(scores[:, 0, 0], [1, 1, 2, 2, 2, 3])
    with pytest.raises(ValueError):
        pred.forecast(index, "joint", {"weights": "changed"}, run)
    (data.FEATURES / "test_1.npz").write_bytes(b"changed")
    with pytest.raises(ValueError):
        pred.forecast(index, "joint", source, run)


def test_decisions_sealed_without_accessing_answers_or_scenario(tmp_path, monkeypatch):
    index = inputs(tmp_path, monkeypatch)
    source = {"weights": "frozen"}
    monkeypatch.setattr(pred, "bind", lambda wide: (source, {}, None))
    for name in data.PLAN["models"]:
        pred.forecast(
            index, name, source, lambda path, part: np.zeros((part["clips"], 3))
        )
    decisions, receipt = pred.seal(index, False)
    assert set(decisions) == set(data.PLAN["models"]) | {"probes"}
    assert len(receipt["decisions"]["probes"]) == len(data.PLAN["probes"])
    assert not data.KEY.exists()
    with pytest.raises(ValueError):
        pred.seal(index, True)


def test_predictions_must_be_finite_and_complete(tmp_path, monkeypatch):
    index = inputs(tmp_path, monkeypatch)
    with pytest.raises(ValueError):
        pred.forecast(
            index,
            "v5",
            {},
            lambda _, part: np.repeat(np.nan, part["clips"] * 3).reshape(-1, 3),
        )
    with pytest.raises(ValueError):
        pred.forecast(index, "v5", {}, lambda _, part: np.zeros((3, 3)))
