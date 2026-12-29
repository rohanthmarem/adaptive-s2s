from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from adaptive_s2s.listener_reference import pool
from adaptive_s2s.transfer_speech import acoustic_moments, pooled_taps, validate_bank


class Tap(nn.Module):
    def __init__(self):
        super().__init__()
        self.shape = SimpleNamespace(stem=2, width=3, taps=(4, 16, 24))
        self.causal = True
        self.calls = []

    def forward(self, values, lengths):
        self.calls.append(lengths.tolist())
        x = torch.cat([values, values.sum(-1, keepdim=True)], dim=-1)
        return tuple(x * value for value in self.shape.taps)


@pytest.fixture
def frames():
    return [np.array([[i, t] for t in range(4 * i)], np.float16) for i in [1, 3, 2]]


def test_unpad_ignore_outliers_before_moments():
    x = torch.tensor([[[3.0, 4.0], [5.0, 12.0]], [[6.0, 8.0], [999.0, 1000.0]]])
    n = np.array([2, 1])
    expected = np.array([[4, 8, 1, 4], [6, 8, 0, 0]], np.float32)
    np.testing.assert_array_equal(pooled_taps(x, n), expected)
    normalized = np.array([[0.6, 0.8], [5 / 13, 12 / 13], [0.6, 0.8]], np.float32)
    np.testing.assert_allclose(pooled_taps(x, n, True), pool(normalized, n), atol=1e-7)


def test_batch_order_and_layer_direction(frames):
    net = Tap().eval()
    out = acoustic_moments(net, frames, [[2, 0], [1]], ("four", "last", "deep"), ("deep",))
    assert net.calls == [[8, 4], [12]]
    for i, f in enumerate(frames):
        v = np.c_[f.astype(float), f.astype(float).sum(-1)]
        n = np.array([len(v)])
        expected = pool(v, n)[0]
        np.testing.assert_array_equal(out["four"][i], 4 * expected)
        np.testing.assert_array_equal(out["last"][i], 16 * expected)
        np.testing.assert_allclose(
            out["deep"][i], pool(v / np.linalg.norm(v, axis=-1, keepdims=True), n)[0], atol=3e-7
        )
    by_row = acoustic_moments(net, frames, [[0], [1], [2]], ("four", "last", "deep"), ("deep",))
    for k in out:
        np.testing.assert_array_equal(out[k], by_row[k])


@pytest.mark.parametrize(
    "groups",
    [
        [],
        [[1, 2]],
        [[2, -1, 0]],
        [[0, 1, 3]],
        [[0, 1, 1]],
        [[0], [1, 2, 0]],
        [[0, 1, 2], []],
        [[True, 2, 0]],
        [[0.0, 1.0, 2.0]],
    ],
)
def test_invalid_schedule_before_forward(frames, groups):
    model = Tap().eval()
    with pytest.raises(ValueError):
        acoustic_moments(model, frames, groups, ("a", "b", "c"))
    assert not model.calls


@pytest.mark.parametrize(
    "names,depth",
    [
        (("a", "a", "c"), ()),
        (("a", "c"), ()),
        (("a", "b", "c"), ("d",)),
        (("a", "b", "c"), ("a", "a")),
    ],
)
def test_require_one_tag_per_tap(frames, names, depth):
    with pytest.raises(ValueError):
        acoustic_moments(Tap().eval(), frames, [[0, 1, 2]], names, depth)


@pytest.mark.parametrize(
    "fault",
    [
        "train",
        "bidirectional",
        "parameter",
        "nan",
        "precision",
        "partial",
        "width",
        "no_rows",
        "empty",
    ],
)
def test_inference_only(frames, fault):
    net = Tap().eval()
    if fault == "train":
        net.train()
    elif fault == "bidirectional":
        net.causal = False
    elif fault == "parameter":
        net.b = nn.Parameter(torch.zeros(()))
    elif fault == "nan":
        frames[1][0, 1] = np.nan
    elif fault == "precision":
        frames[1] = frames[1].astype("float32")
    elif fault == "partial":
        frames[1] = frames[1][1:]
    elif fault == "width":
        frames[1] = frames[1][:, 0:1]
    elif fault == "no_rows":
        frames = []
    elif fault == "empty":
        frames[2] = frames[2][:0]
    with pytest.raises(ValueError):
        acoustic_moments(net, frames, [[0, 1, 2]], ("a", "b", "c"))


@pytest.mark.parametrize("bad", [[1, 0], [3, 1], [1], [1, 1], [2, 2.0], [-1, 2]])
def test_bad_lengths(bad):
    with pytest.raises(ValueError):
        pooled_taps(torch.ones((2, 2, 2)), np.asarray(bad))


@pytest.mark.parametrize("bad", ["missing", "more", "dtype", "nan", "empty", "columns"])
def test_exact_feature_set(bad):
    arr = np.zeros((3, 4), np.float32)
    record = {"a": arr}
    validate_bank(record, {"a": 4}, 3)
    if bad == "missing":
        record = {}
    if bad == "more":
        record["b"] = arr
    if bad == "dtype":
        record["a"] = arr.astype(float)
    if bad == "nan":
        record["a"][0, 0] = np.nan
    if bad == "empty":
        record["a"] = arr[:0]
    if bad == "columns":
        record["a"] = arr[:, :3]
    with pytest.raises(ValueError):
        validate_bank(record, {"a": 4}, 3)
