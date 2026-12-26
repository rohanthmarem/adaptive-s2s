import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from e2v_causal import agreed, pool
from e2v_distill import targets
from e2v_features import check_splits
from e2v_study import (
    bootstrap,
    contrast,
    rank_design,
    rank_fit,
    rank_hits,
    speaker_rows,
)


def test_speaker_overlap_stops_fitting():
    row = {"speaker": "actor", "split": "train", "corpus": "ravdess"}
    check_splits([row, row | {"corpus": "cremad", "split": "test"}], "speaker")
    with pytest.raises(ValueError, match="Overlapping"):
        check_splits([row, row | {"split": "validation"}], "speaker")


def test_listener_filter_requires_both_criteria():
    row = {"modal_human_label": "sad", "label": "sad", "human_agree_acted": 0.5}
    assert agreed(row)
    assert not agreed(row | {"human_agree_acted": 0.49})
    assert not agreed(row | {"modal_human_label": "happy"})


def test_training_targets_ignore_held_out_embeddings():
    embeddings = torch.tensor([[0.0, 1.0], [1.0, 2.0], [2.0, 1.0], [8.0, 9.0]])
    train = torch.tensor([0, 1, 2])
    expected = targets(embeddings, train)
    embeddings[3] = torch.nan
    torch.testing.assert_close(targets(embeddings, train), expected)
    assert expected.shape == (3, 2)
    torch.testing.assert_close(expected.norm(dim=1), torch.ones(3))


def test_masked_pooling_ignores_padding():
    h = torch.tensor([[[1.0], [3.0], [999.0]]])
    torch.testing.assert_close(pool(h, torch.tensor([[True, True, False]])), torch.tensor([[2.0]]))


def test_pair_fit_ignores_test_labels_and_reverses_scores_on_swap():
    x = np.array([[2, 0], [0, 3], [1, 0], [0, 1], [2, 0], [0, 2]], dtype=np.float32)[:, :, None]
    y = np.array(["A", "B", "A", "B", "B", "A"])
    split = np.arange(6).reshape(3, 2)
    first, _ = rank_fit(x, y, *split)
    y[4:] = "unclear"
    second, _ = rank_fit(x, y, *split)
    np.testing.assert_array_equal(first, second)
    assert first[0] > 0 and first[0] == -first[1]
    np.testing.assert_array_equal(rank_hits(["A", "B", "A"], np.append(first, 0)), [1, 1, 0.5])


def test_train_only_scaling_and_pca():
    x = np.random.default_rng(7).normal(size=(132, 130)).astype(np.float32)
    ids = np.arange(len(x)).reshape(-1, 2)
    train = np.arange(65)
    a = rank_design(x, ids, train, True)
    x[-2:] *= 1000
    b = rank_design(x, ids, train, True)
    assert a.shape == (66, 2, 128)
    np.testing.assert_allclose(a[train], b[train])


def test_paired_bootstrap_keeps_repeated_speaker_together():
    rows = speaker_rows([{"speaker": name} for name in ("SBC044_s0", "SBC059_s0", "M1")])
    hits = np.array([0, 1, 1])
    report, samples = bootstrap(rows, {"a": hits, "b": hits})
    contrast(report, samples, "a", "b")
    assert report["speakers"] == 2
    assert report["models"]["a"]["ci95"] == [0.5, 1.0]
    assert report["differences"]["a_minus_b"]["ci95"] == [0, 0]
