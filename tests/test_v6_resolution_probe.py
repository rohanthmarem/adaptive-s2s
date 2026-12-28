import copy

import numpy as np
import pytest
import torch

from scripts import v6_language_fit as fit
from scripts import v6_resolution_aesdd as speech
from scripts import v6_resolution_bank as bank
from scripts import v6_resolution_probe as probe


def sample():
    return [(i // 10 + 1, i % 10 + 1, i % 5, "") for i in range(60)]


def small_features(tmp_path):
    path = tmp_path / "f.npz"
    lengths = np.random.default_rng(117).integers(4, 7, size=60)
    feats = np.random.default_rng(23).normal(size=(int(lengths.sum()), 12)).astype(np.float16)
    np.savez(path, states=feats, lengths=lengths)
    return path


@pytest.mark.parametrize("mode,n", [("speaker", 6), ("clip", 10)])
def test_fold_complete_out_of_fold_predictions(tmp_path, monkeypatch, mode, n):
    path = small_features(tmp_path)
    monkeypatch.setitem(fit.RECIPE, "epochs", 2)
    scores = probe.predict(path, sample(), mode, 9927)
    splits = list(speech.folds([x[0] for x in sample()], 9927, mode))
    assert len(scores["fit"]) == n
    probe.validate(scores, splits, 60)
    assert scores["probs"].shape == (60, 5)
    repeated = probe.predict(path, sample(), mode, 9927)
    for k in repeated:
        np.testing.assert_array_equal(scores[k], repeated[k])
    corrupt = copy.deepcopy(scores)
    corrupt["probs"][0, 2] = np.nan
    with pytest.raises(ValueError):
        probe.validate(corrupt, splits, 60)
    corrupt = copy.deepcopy(scores)
    corrupt["held"][:2] = corrupt["held"][1::-1]
    with pytest.raises(ValueError):
        probe.validate(corrupt, splits, 60)
    corrupt = copy.deepcopy(scores)
    corrupt["fit"][0, 0] = 0
    with pytest.raises(ValueError):
        probe.validate(corrupt, splits, 60)


def test_duplicates_are_audited_after_assignment():
    rows = sample()
    keys = list(range(len(rows)))
    keys[0] = keys[3]
    assert probe.exposure(rows, keys, "speaker", 332) == 0
    assert probe.exposure(rows, keys, "clip", 332) in (0, 1, 2)
    keys[41] = keys[0]
    assert probe.exposure(rows, keys, "speaker", 332) == 3


def test_local_model_establishes_rate_and_parity():
    from adaptive_s2s.resolution import DetailBranch, DetailConfig, FrameResolution
    from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect

    net = FrameResolution(
        StreamingAffect(EncoderConfig(features=6, width=24, layers=3, heads=3)),
        DetailBranch(
            DetailConfig(
                base_width=24, features=6, taps=(1, 2, 3), width=24, heads=3, layers=2, hidden=24
            )
        ),
    ).eval()
    frames = np.random.default_rng(1209).normal(size=(60, 6)).astype(np.float16)
    lengths = np.array([4, 24, 32])
    for name in ("ordered", "reversed", "shuffled", "mean"):
        with torch.inference_mode():
            result, audit = bank.causal(net, frames, lengths, name)
        assert result["lengths"].tolist() == [1, 6, 8]
        assert result["states"].shape == (15, 24)
        assert audit["ticks"] == 15 and audit["clips"] == 3
        assert audit["max_abs"] < 3e-5


def test_registered_readout():
    assert probe.recipe()["readout"] == fit.RECIPE
    assert set(bank.arms()) == {
        "ordered",
        "shuffled",
        "mean",
        "reversed",
        "guided_medium232",
        "wide",
        "continued",
        "emotion2vec_base",
        "causal42",
    }
    assert len(bank.arms()) == 9
