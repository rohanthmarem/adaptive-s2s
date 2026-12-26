from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_token_affect

    return v6_token_affect


def test_histograms_mask_early_and_incomplete_units(probe):
    from adaptive_s2s.acoustic_tokens import AcousticUnits

    units = AcousticUnits(torch.eye(4), torch.zeros(4), 2)
    hidden = torch.tensor([[[7, 0, 7, 0], [8, 0, 8, 0], [1, 2, 7, 4], [4, 5, 2, 8], [99, 9, 8, 9]]]).float()
    data = probe.reduce(hidden, torch.tensor([4]), units)
    np.testing.assert_allclose(data["both"], [[0, 1, 0.5, 0.5]])
    np.testing.assert_allclose(data["hidden"], [[2.5, 3.5, 4.5, 6]])
    with pytest.raises(ValueError):
        probe.reduce(hidden, torch.tensor([2]), units)


def test_shuffle_preserves_speaker_sentence_and_corpus(probe):
    rows = [{"corpus": corpus, "speaker": person, "text": text}
            for corpus in ("a", "b") for person in ("1", "2") for text in ("hi", "hello") for _ in range(7)]
    order = probe.shuffled(rows)
    np.testing.assert_array_equal(np.sort(order), np.arange(len(rows)))
    assert [rows[i] for i in order] == rows
    np.testing.assert_array_equal(order, probe.shuffled(rows))
    assert not np.array_equal(order, np.arange(len(rows)))


def test_training_features_only_determine_logit_matrix(probe):
    x = np.eye(2)[[0, 1, 0, 1]]
    y = np.array([0, 1, 1, 0])
    train, held = np.array([0, 1]), np.array([2, 3])
    before = probe.fit(x, y, train, held)
    y[held] = [0, 1]
    np.testing.assert_allclose(before, probe.fit(x, y, train, held))
    assert before.argmax(1).tolist() == [0, 1]
    with pytest.raises(ValueError):
        probe.fit(x, y, train, np.array([1, 2]))
