from pathlib import Path

import numpy as np
import pytest
import torch

from scripts import v6_listener_predict as predict


@pytest.fixture(autouse=True)
def script_path(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


class AcousticModel(torch.nn.Module):
    def forward(self, frames, valid):
        value = frames[:, ::4, :8]
        vector = (value * valid[:, :, None]).sum(1) / valid.sum(1, keepdim=True)
        return vector, vector * 3, vector * 5


def sample():
    ticks = np.array([5, 1, 5, 3, 2, 2, 11], dtype=np.int32)
    rng = np.random.default_rng(14)
    frames = rng.normal(size=(4 * sum(ticks), 42)).astype(np.float32)
    cal = {"listener_weight": 0.25, "temperature": 1.5, "bias": list(range(8))}
    return {"ticks": ticks, "frames": frames}, cal


def test_predictions_use_masked_frames_in_source_order_and_shared_calibration():
    raw, cal = sample()
    model = AcousticModel().eval()
    answer = predict.forecast(model, cal, raw, batch_size=3)
    segments = np.split(raw["frames"], np.cumsum(raw["ticks"] * 4)[:-1])
    expected = np.stack([s[::4, :8].mean(0) for s in segments])
    np.testing.assert_allclose(answer["actor"], expected, atol=1e-6)
    np.testing.assert_allclose(answer["listener"], expected + np.arange(8), atol=1e-6)
    with pytest.raises(ValueError):
        predict.forecast(model.train(), cal, raw)


def test_forecast_rejects_short_traces_invalid_logits_and_labels():
    raw, cal = sample()
    model = AcousticModel().eval()
    with pytest.raises(ValueError):
        predict.forecast(model, cal, raw | {"frames": raw["frames"][:-1]})
    with pytest.raises(ValueError):
        predict.forecast(model, cal, raw | {"answers": np.zeros(7)})
    with pytest.raises(ValueError):
        predict.forecast(model, cal | {"bias": [np.nan] * 8}, raw)
    with pytest.raises(ValueError):
        predict.validate({"actor": np.zeros((7, 8)), "listener": np.zeros((7, 7))}, 7)


def test_names_have_one_reference_and_twelve_distinct_seeded_models():
    names = predict.names()
    assert len(names) == len(set(names)) == 13
    assert names[0] == "listener_fixed"
    assert set(names[1:]) == {
        f"{regime}.{arm}.{seed}"
        for regime in ("english", "mixed")
        for arm in ("matched", "grown")
        for seed in (32677, 51701, 92531)
    }
