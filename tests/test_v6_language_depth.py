from dataclasses import dataclass

import numpy as np
import pytest

from scripts import v6_language_depth as study


def test_ticks_have_one_order_and_ignore_only_incomplete_suffix():
    pcm = [np.arange(k, dtype=np.float32) for k in (3000, 1280, 4477)]
    x, n = study.whole(pcm)
    assert n.tolist() == [2, 1, 3]
    for frame, original, length in zip(x, pcm, n, strict=True):
        np.testing.assert_array_equal(frame, original[: length * 1280])


@pytest.mark.parametrize(
    "value",
    [
        np.zeros(1279, np.float32),
        np.empty((1280, 1), np.float32),
        np.zeros(1280, np.float64),
        np.full(1280, np.nan, np.float32),
    ],
)
def test_audio_fails_closed(value):
    with pytest.raises(ValueError):
        study.whole([value])


@dataclass(frozen=True)
class Shape:
    taps: tuple = (8, 16, 20, 24)


class Toy:
    shape = Shape()

    def __call__(self, x, n):
        assert len(n) == len(x)
        return tuple(x.repeat(1, 1, 2) * k for k in self.shape.taps)


def test_early_magnitudes_unit_upper_layers_and_padding():
    model = Toy()
    ticks = np.array([2, 1, 3])
    frames = np.repeat(np.array([3, 4, 5], np.float16), ticks * 4)[:, None].repeat(
        512, axis=1
    )
    taps = study.deep_outputs(model, frames, ticks)
    for k in (4, 8, 12, 16):
        np.testing.assert_array_equal(taps[f"wf{k}"][:, 0], np.array([3, 4, 5]) * k)
        assert not np.any(taps[f"wf{k}"][:, 1024:])
    for k in (20, 24):
        np.testing.assert_allclose(taps[f"pair{k}"][:, 0], 1 / 32)
    assert model.shape == Shape()


def test_tap_restoration_on_failure():
    class Failed(Toy):
        def __call__(self, x, n):
            assert self.shape.taps == (4, 8, 12, 16, 20, 24)
            raise ArithmeticError

    model = Failed()
    with pytest.raises(ArithmeticError):
        study.deep_outputs(model, np.ones((4, 512), np.float16), np.array([1]))
    assert model.shape == Shape()


def test_only_identical_replay_allowed(tmp_path):
    path = tmp_path / "toy.npz"
    meta = {"phase": "test"}
    data = {"small": np.ones((4, 640), np.float32)}
    study.block(path, meta, lambda: data, False)
    study.block(path, meta, None, False)
    study.block(path, meta, lambda: data, True)
    with pytest.raises(ValueError):
        study.block(path, meta, lambda: {"small": data["small"] + 1}, True)
    with pytest.raises(ValueError):
        study.block(path, {"phase": "altered"}, lambda: data, False)
    path.write_bytes(path.read_bytes()[:-5])
    with pytest.raises(ValueError):
        study.block(path, meta, lambda: data, False)


def test_no_write_from_replay(tmp_path):
    path = tmp_path / "missing.npz"
    with pytest.raises(ValueError):
        study.block(path, {}, lambda: {"v": np.ones((1, 2), np.float32)}, True)
    assert not path.exists()
