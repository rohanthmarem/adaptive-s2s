from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture
def linear(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_linear

    return v6_linear


def test_frozen_encoding_skips_excluded_speakers_and_uses_valid_prefix(linear, tmp_path):
    from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect

    net = StreamingAffect(EncoderConfig(width=32, layers=2)).eval()
    model = tmp_path / "student.pt"
    torch.save({"config": asdict(net.cfg), "weights": net.state_dict(), "pretraining": {"unique_hours": 1}}, model)
    frames = np.random.default_rng(19).standard_normal((5, 40, 42)).astype(np.float16)
    rows = [{"n_ticks": n} for n in [4, 7, 10, 10, 8]]
    frames[2] = np.nan
    frames[0, 16:] = 350.0
    ids = np.array([0, 3, 4])
    actual = linear.means(model, rows, frames, ids)
    for j, i in enumerate(ids):
        h = net.encode(torch.from_numpy(frames[i:i + 1, :rows[i]["n_ticks"] * 4]).float())[0]
        np.testing.assert_allclose(actual[j], h.detach().mean(1)[0], rtol=1e-4, atol=1e-6)
    with pytest.raises(ValueError):
        linear.means(model, rows, frames, np.arange(5))
    rows[0]["n_ticks"] = 11
    with pytest.raises(ValueError, match="tick"):
        linear.means(model, rows, frames, ids)
    rows[0]["n_ticks"] = 4
    torch.save({"config": asdict(net.cfg), "weights": net.state_dict(), "model": "ft"}, model)
    with pytest.raises(ValueError):
        linear.means(model, rows, frames, ids)
