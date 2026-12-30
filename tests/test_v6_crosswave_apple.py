import pytest
import torch

from scripts import v6_crosswave_apple as apple


class Identity:
    def features(self, pcm, past=None):
        return pcm.view(1, -1, 320)[:, :, :1].expand(-1, -1, 512), pcm[:, -80:]


def test_stem_audit_rejects_even_one_extra_invalid_coordinate():
    x = torch.zeros((1, 48, 512))
    exact = apple.distance(x, x)
    assert exact == 0.0
    for value in [float("nan"), float("inf"), 0.00021]:
        other = x.clone()
        other[0, 43, 3] = value
        with pytest.raises(ValueError):
            apple.distance(x, other)
    with pytest.raises(ValueError):
        apple.distance(x, x.half())
    with pytest.raises(ValueError):
        apple.distance(x, x.expand(2, -1, -1))


def test_chunked_path_replays_closed_prefix_and_resets_each_recording():
    wave = torch.arange(65 * 1280, dtype=torch.float32).reshape(1, -1) / 100000
    direct, _ = Identity().features(wave)
    report = apple.compare(Identity(), wave, direct)
    assert report["max_abs"] == 0 and report["frames"] == 260
    assert report["prefix"] == 128
    assert report["exact"] and len(report["half"]) == 64


def test_changed_manifest_never_certified(monkeypatch):
    monkeypatch.setattr(apple, "pin", lambda path: "0" * 64)
    with pytest.raises(ValueError):
        apple.design()


def test_single_step_drift_rejected():
    class Drifts(Identity):
        def __init__(self):
            self.n = 0

        def features(self, pcm, past=None):
            self.n += 1
            result, state = super().features(pcm, past)
            return result + 1e-5 * self.n, state

    x = torch.zeros((1, 1280 * 2), dtype=torch.float32)
    y = torch.zeros((1, 8, 512))
    with pytest.raises(ValueError):
        apple.compare(Drifts(), x, y)
