from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.v6_continuous_data import cache_signal, load_signal, sessions


def test_no_duplicates_between_folds():
    rows = [
        {"meeting": "a", "source": "ami_scenario", "split": "train", "team": "x"}
    ] * 2
    with pytest.raises(ValueError, match="Duplicate"):
        sessions("train", rows)


class Fake:
    def encode(self, x):
        return x.reshape(len(x), -1, 4, 42).mean(2), None


def test_encoding_has_no_label_dependency_and_is_bound_to_exact_frames(tmp_path):
    row = {
        "folder": str(tmp_path),
        "meeting": "a",
        "source": "ami_scenario",
        "split": "train",
        "ticks": 40,
    }
    folder = Path(row["folder"]) / "causal"
    folder.mkdir()
    path = folder / "a.npy"
    x = np.arange(40 * 4 * 42, dtype=np.float32).reshape(160, 42)
    np.save(path, x)
    assert cache_signal(row, "small", Fake(), tmp_path)
    assert not cache_signal(row, "small", Fake(), tmp_path)
    hidden = load_signal(row, "small", tmp_path)
    np.testing.assert_array_equal(
        hidden, np.mean(x.reshape(40, 4, -1), axis=1).astype(np.float16)
    )
    assert torch.isfinite(torch.from_numpy(hidden.copy())).all()
    np.save(path, x + 1)
    with pytest.raises(ValueError, match="cache"):
        load_signal(row, "small", tmp_path)
    assert cache_signal(row, "small", Fake(), tmp_path)
    assert np.load(tmp_path / "small/a.npy")[0, 0] == hidden[0, 0] + 1
    assert not list(tmp_path.rglob("*.tmp"))
