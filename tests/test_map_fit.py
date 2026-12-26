import numpy as np
import pytest
import torch

from scripts.v6_map_fit import Ragged, examples, fit, predict


def sample():
    y = np.tile(np.arange(2), 28)
    rows = [
        {
            "id": str(i),
            "target": int(label),
            "text": "okay",
            "role": "f",
            "speaker": str(i // 4),
            "frames": 4000 + i,
        }
        for i, label in enumerate(y)
    ]
    return rows, y


def test_ragged_storage_has_no_padding_leaks():
    turns = Ragged(np.arange(14, dtype=np.float32).reshape(7, 2), np.array([2, 4, 1]))
    x, mask = turns.batch(torch.tensor([2, 0, 0]))
    assert mask.tolist() == [[True, False], [True, True], [True, True]]
    assert x[0].tolist() == [[12.0, 13.0], [0.0, 0.0]]
    torch.testing.assert_close(x[1], x[2])
    with pytest.raises(ValueError):
        Ragged(np.zeros((7, 2)), np.array([2, 4, 0, 1]))


def test_pair_labels_are_also_shuffled_for_negative_control():
    rows, y = sample()
    a, labels, pairs = examples(rows, "target", True, 17)
    assert not np.array_equal(labels, y)
    assert len(pairs) > 0
    assert torch.all(labels[pairs[:, 0]] == 1)
    assert torch.all(labels[pairs[:, 1]] == 0)
    assert np.array_equal(a, np.arange(len(y)))


def test_train_only_calibration_converges_with_deterministic_scores_and_ignores_ineligible():
    rows, y = sample()
    x = np.random.default_rng(43).normal(0, 0.01, (len(y) + 1, 8)).astype("f")
    x[:-1, 0] += y
    x[-1] = 100.0
    rows.append({**rows[-1], "target": None, "id": "unlabeled"})
    turns = Ragged(x, np.ones(len(x), dtype=np.int64))
    options = {
        "batch": 28,
        "pair_weight": 0.35,
        "epochs": 4,
        "weight_decay": 0.04,
        "lr": 0.008,
        "dim": 32,
        "dropout": 0.1,
    }
    first = fit(turns, rows, "target", False, 17, options)
    repeat = fit(turns, rows, "target", False, 17, options)
    np.testing.assert_allclose(first.mean.numpy(), x[:-1].mean(0), atol=2e-6)
    pred = predict(first, turns)
    np.testing.assert_array_equal(pred, predict(repeat, turns))
    assert np.mean((pred[:-1] > 0) == y) > 0.96
