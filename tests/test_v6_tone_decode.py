from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture
def decoder(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_tone_decode

    return v6_tone_decode


def test_histogram_is_sufficient_for_streaming_scores(decoder):
    rng = torch.Generator().manual_seed(599)
    scores = torch.randn((256, 8), generator=rng)
    ids = torch.randint(0, 256, (5, 9), generator=rng, dtype=torch.uint8)
    counts = torch.tensor([2, 3, 4, 7, 9])
    observed = decoder.histogram(ids, counts, 256, 0) @ scores
    expected = torch.stack([scores[seq[:n].long()].mean(0) for seq, n in zip(ids, counts, strict=True)])
    torch.testing.assert_close(observed, expected)


def test_soft_targets_are_recovered_from_only_ids_and_unseen_ids_stay_neutral(decoder):
    x = np.eye(256)[:8]
    y = np.eye(8) * 0.8 + 0.2 / 8
    table = decoder.fit(x, y, np.ones(8) / 8)
    assert table.shape == (256, 8)
    np.testing.assert_allclose(decoder.softmax(x @ table, axis=1), y, atol=0.002)
    assert not table[8:].any()
    with pytest.raises(ValueError):
        decoder.fit(x, y * 1.1, np.ones(8) / 8)
    with pytest.raises(ValueError):
        decoder.fit(x, y, np.arange(8) / 8)


def test_refuse_validation_targets_in_training(decoder):
    with pytest.raises(ValueError, match="training"):
        decoder.label_targets([{"split": "validation"}])


def test_prefix_readout_is_invariant_to_future_audio(decoder):
    rng = torch.Generator().manual_seed(836)
    head = {"weight": torch.randn((256, 4), generator=rng), "bias": torch.randn(256, generator=rng)}
    h = torch.randn((4, 24, 4), generator=rng)
    x = decoder.code_features(h, torch.tensor([13] * 4), head, 4)
    y = decoder.code_features(h[:, :13], torch.tensor([13] * 4), head, 4)
    np.testing.assert_allclose(x, y)


def test_corpus_balance_preserves_votes_only_where_observed(decoder):
    x = [dict(split="train", corpus="cremad", label_idx=1, soft_target=np.eye(8)[3])]
    x += [dict(split="train", corpus="ravdess", label_idx=7)] * 3
    y, weights = decoder.label_targets(x)
    np.testing.assert_allclose(weights, [0.5, 1/6, 1/6, 1/6])
    np.testing.assert_allclose(y[0], [0, 0.5, 0, 0.5, 0, 0, 0, 0])
    np.testing.assert_allclose(y[1:], np.eye(8)[[7, 7, 7]])
