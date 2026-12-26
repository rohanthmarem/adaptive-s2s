from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def transfer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_transfer

    return v6_transfer


def test_prior_replications_are_separate_from_new_utterances(transfer):
    files = [f"Corpus_Globalv1/Audio{j}/Audio{j}_{i}-04-02-01.wav" for j in range(1, 15) for i in range(96)]
    rows = transfer.table(files)
    assert sum(r[-1] for r in rows) == 448
    assert rows[0][1:] == (1, 4, 2, False)
    assert rows[12][1:] == (1, 4, 2, True)
    with pytest.raises(ValueError):
        transfer.table(files + files[1:2])


def test_podcast_dimensions_use_valence_then_arousal_after_inverse_scaling(transfer):
    import torch

    head = dict(weight=torch.eye(11), bias=torch.zeros(11), scale=torch.tensor([0.5, 0.25, 2.0]),
                center=torch.tensor([0.6, 0.7, 0.8]))
    prediction = transfer.transfer_attributes(head, torch.arange(11).float()[None])
    torch.testing.assert_close(prediction, torch.tensor([[20.8, 4.6]]))


def test_interview_correlations_count_sources_equally_and_keep_constant_predictions(transfer):
    x = np.array([1, 2, 3, 3, 1, 2, 3, 4, 5, 6])
    y = np.array([-1, -2, -3, -3, 1, 2, 3, 4, 5, 6])
    groups = np.array([0] * 4 + [1] * 6)
    scores = transfer.measurement(x, {"v5": y, "every": x, "silent": x * 0}, groups, "v5")
    assert scores["models"]["v5"]["source_macro_rho"] == pytest.approx(0.0)
    assert scores["models"]["silent"]["source_macro_rho"] == 0
    assert scores["models"]["every"]["source_macro_rho"] == pytest.approx(1.0)
    assert scores["models"]["every"]["delta_ci95"] == pytest.approx([0.0, 2.0])


def test_probe_does_not_fit_on_held_recording(transfer):
    rng = np.random.default_rng(1729)
    x, y = rng.normal(size=(30, 8)), rng.normal(size=(30, 2))
    groups = np.repeat([0, 1, 2], 10)
    before = transfer.leave_source_out(x, y, groups)[:10]
    y[:10] *= 100
    after = transfer.leave_source_out(x, y, groups)[:10]
    np.testing.assert_allclose(before, after)
