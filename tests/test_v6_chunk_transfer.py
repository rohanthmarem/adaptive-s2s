import numpy as np
import pytest
import torch

from scripts import v6_chunk_transfer as study


class Cumulative(torch.nn.Module):
    def __init__(self, corrupt=False):
        super().__init__()
        self.corrupt = corrupt

    def forward(self, x, lengths=None):
        layer = x[..., :1].expand(-1, -1, 768).cumsum(1)
        return layer - 1, layer + 1, layer

    def step(self, x, state=None):
        stores = self(x)
        if state is not None:
            stores = tuple(t + state for t in stores)
        if self.corrupt:
            stores = (stores[0] + 1, *stores[1:])
        return stores, stores[-1][:, -1:]


def pieces():
    return [np.full((4 * n, 512), k, "f2") for k, n in [(1, 3), (2, 1), (3, 2)]]


def test_preserve_order_padding_boundary_and_precision():
    values, error = study.encode(Cumulative().eval(), pieces())
    assert error == 0 and values.dtype == np.float16 and values.shape == (6, 768)
    assert np.array_equal(values[:, 0], [2.5, 6.5, 10.5, 5, 7.5, 19.5])
    assert np.equal(values[:, 0, None], values).all()


def test_edge_replay_checks_all_taps():
    with pytest.raises(ValueError, match="stream"):
        study.encode(Cumulative(True).eval(), pieces())


def test_a_single_tick_has_one_valid_replay():
    x, err = study.encode(Cumulative().eval(), [pieces()[1]])
    assert x.shape == (1, 768) and float(x[0, 0]) == 5 and err == 0


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((3, 512), "f2"),
        np.zeros((4, 511), "f2"),
        np.zeros((4, 512), "f4"),
        np.full((4, 512), np.nan, "f2"),
    ],
)
def test_encoder_never_accepts_partial_or_invalid_frames(bad):
    with pytest.raises(ValueError):
        study.encode(Cumulative().eval(), [bad])


def test_refuses_training():
    with pytest.raises(ValueError):
        study.encode(Cumulative(), pieces())


def test_tick_grid_retains_only_complete_intervals():
    waves = [np.arange(2694, dtype="f4"), np.arange(1280, dtype="f4")]
    x, ticks = study.complete(waves)
    assert list(ticks) == [2, 1] and [len(row) for row in x] == [2560, 1280]
    assert np.array_equal(x[0], waves[0][:2560])
    with pytest.raises(ValueError):
        study.complete([waves[0][:1279]])
    waves[0][-1] = np.nan
    with pytest.raises(ValueError):
        study.complete(waves)


def test_ticks_anchor_and_pooled_moments_agree():
    rng = np.random.default_rng(394)
    n = np.array([3, 2])
    x = rng.normal(size=(5, 320)).astype("f2")
    y = rng.normal(size=(5, 768)).astype("f2")
    actual = study.concatenate(study.bank.moments(x, n), study.bank.moments(y, n))
    expected = study.bank.moments(np.column_stack((x, y)), n)
    assert np.array_equal(expected, actual)
    with pytest.raises(ValueError):
        study.concatenate(actual, actual)
    with pytest.raises(ValueError):
        study.concatenate(study.bank.moments(x, n)[:1], study.bank.moments(y, n))


def test_exact_block_receipt_detects_bad_shapes_or_wrong_boundaries():
    n = np.array([1, 2], dtype="i8")
    base = {"states": np.zeros((3, 768), "f2"), "lengths": n, "parity": np.array(0.0)}
    assert study.audit(base, n) == 0
    for patch in [
        {"states": base["states"].astype("f4")},
        {"lengths": n[::-1]},
        {"parity": np.array(-0.001)},
        {"parity": np.array(0.00041)},
        {"parity": np.array(np.nan)},
        {"extra": n},
        {"states": base["states"][:-1]},
        {"lengths": n.astype("f8")},
    ]:
        with pytest.raises(ValueError):
            study.audit(base | patch, n)


def test_reordered_speech_invalidates_block():
    waves = [np.arange(1280, dtype="f4"), np.ones(1280, dtype="f4")]
    assert study.wave_id(waves) != study.wave_id(waves[::-1])
    assert study.wave_id(waves) == study.wave_id([w.copy() for w in waves])
    waves[1][0] = 0
    assert study.wave_id(waves) != study.wave_id([waves[0], np.ones(1280, dtype="f4")])
