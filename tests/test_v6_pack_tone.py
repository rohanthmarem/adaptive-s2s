from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def pack(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_pack_tone

    return v6_pack_tone


def test_held_speakers_and_held_targets_are_inaccessible(pack):
    rows = [{"split": "train", "speaker": "a"}, {"split": "validation", "speaker": "b"},
            {"split": "test", "speaker": "c"}, {"split": "train", "speaker": "d"}]
    assert pack.train_indices(rows).tolist() == [0, 3]
    with pytest.raises(ValueError, match="overlap"):
        pack.train_indices(rows + [{"speaker": "a", "split": "test"}])


def test_mixture_learns_only_from_normalized_training_posteriors(pack):
    features = np.eye(256)[:16]
    labels = np.eye(8)[np.arange(16) % 8]
    weights = np.full(16, 1 / 16)
    table = pack.coefficients(features, labels, weights, labels, features, labels)
    assert table.shape == (256, 8)
    assert table[:16].argmax(dim=1).tolist() == list(range(8)) * 2
    with pytest.raises(ValueError, match="normalized"):
        pack.coefficients(features, labels, weights, labels, features, labels * 0.8)
