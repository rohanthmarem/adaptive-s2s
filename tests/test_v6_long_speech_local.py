import numpy as np
import pytest
import torch

from scripts import v6_long_speech_local as capture


class Memory:
    def __init__(self):
        self.states = []
        self.blocks = []

    def step(self, x, state=None):
        self.states.append(state is None)
        self.blocks.append(len(x))
        b, h, d = x.shape
        assert h == 4 and d == 512 and x.dtype == torch.float32
        if state is None:
            state = x.new_zeros((b, 1, 1))
        values = x[:, :, :1] + state
        return tuple((values + k).expand(b, h, 768) for k in range(3)), state + 1


def samples(ns):
    return [np.full((4 * n, 512), i + 1, np.float16) for i, n in enumerate(ns)]


@pytest.mark.parametrize(
    "ns", [[1], [3, 2, 1], [4, 1, 3, 2], [1, 2, 3, 4, 5, 7], [513], [30, 34, 33, 32]]
)
def test_all_ticks_and_no_tail_or_padding_in_pool(ns):
    model = Memory()
    out = capture.contextual(model, samples(ns))
    assert len(model.states) == max(ns)
    assert sum(model.states) == 1
    for i, name in enumerate(("early", "middle", "final")):
        got = out[name]
        assert got.shape == (len(ns), 1536)
        for j, n in enumerate(ns):
            assert np.allclose(got[j, :768], i + j + 1 + (n - 1) / 2)
            assert np.allclose(got[j, 768:], np.std(np.arange(n)), atol=1e-5)


def test_no_contamination_between_groups_or_unrelated_turns():
    model = Memory()
    x = samples([4, 6, 7])
    y = capture.contextual(model, x)
    x[0] *= -3
    z = capture.contextual(model, x)
    assert model.states.count(True) == 2
    for name in y:
        assert np.array_equal(y[name][1:], z[name][1:])
        assert not np.array_equal(y[name][0], z[name][0])


@pytest.mark.parametrize(
    "bad", ["empty", "long", "missing", "channel", "three", "dtype", "nan", "inf", "group"]
)
def test_stem_validation(bad):
    x = samples([1])
    if bad == "missing":
        x = []
    elif bad == "empty":
        x = [np.empty((0, 512), np.float16)]
    elif bad == "long":
        x = samples([1126])
    elif bad == "channel":
        x = [x[0][:, :511]]
    elif bad == "three":
        x = [x[0][:3]]
    elif bad == "dtype":
        x = [x[0].astype(np.float32)]
    elif bad == "group":
        x = samples([1] * 11)
    else:
        x[0][0, 1] = float(bad)
    with pytest.raises(ValueError):
        capture.contextual(Memory(), x)


@pytest.mark.parametrize("bad", ["missing", "dtype", "nan", "width", "batch", "ticks"])
def test_bad_tap_at_final_frame_is_not_ignored(bad):
    class Invalid(Memory):
        def step(self, x, state=None):
            taps, cursor = super().step(x, state)
            if state is None:
                return taps, cursor
            a = taps[2].clone()
            if bad == "missing":
                return taps[:-1], cursor
            if bad == "dtype":
                a = a.half()
            if bad == "nan":
                a[0, 3, 0] = float("nan")
            if bad == "width":
                a = a[:, :, :767]
            if bad == "batch":
                a = a[:1]
            if bad == "ticks":
                a = a[:, :2]
            return (*taps[:2], a), cursor

    with pytest.raises(ValueError):
        capture.contextual(Invalid(), samples([2, 2]))


def fixture():
    return {k: np.zeros((2, v), np.float32) for k, v in capture.WIDTHS.items()}


@pytest.mark.parametrize(
    "bad", ["count", "keys", "missing", "dtype", "nan", "length", "width", "empty", "more"]
)
def test_local_view_layout(bad):
    data = fixture()
    capture.validate(data, 2)
    assert set(data) == {"small", "wide_delta", "early", "middle", "final"}
    if bad == "keys":
        data["label"] = np.zeros(2)
    if bad == "missing":
        del data["middle"]
    if bad == "dtype":
        data["final"] = data["final"].astype(np.float64)
    if bad == "nan":
        data["early"][0, 0] = float("nan")
    if bad == "length":
        data["wide_delta"] = data["wide_delta"][:1]
    if bad == "width":
        data["small"] = data["small"][:, :-1]
    with pytest.raises(ValueError):
        capture.validate(data, {"count": 1, "empty": 0, "more": 281}.get(bad, 2))


@pytest.mark.parametrize(
    "bad", ["hash", "name", "order", "input", "data", "metadata", "link", "side_link"]
)
def test_block_fails_closed_on_stale_content(tmp_path, bad):
    path = tmp_path / "base.npz"
    marker = {"order": [3, 4], "input": "d2", "name": "base"}
    assert capture.block(path, marker, 2, True) is None
    capture.data.save(path, marker, fixture())
    valid = capture.block(path, marker, 2, True)
    assert set(valid) == set(fixture())
    side = path.with_suffix(".json")
    if bad == "hash":
        path.write_bytes(path.read_bytes() + b"!")
    if bad == "name":
        marker["name"] = "other"
    if bad == "order":
        marker["order"].reverse()
    if bad == "input":
        marker["input"] = "different"
    if bad == "data":
        path.unlink()
    if bad == "metadata":
        side.unlink()
    if bad in ("link", "side_link"):
        target = path if bad == "link" else side
        copy = target.with_suffix(".copy")
        target.rename(copy)
        target.symlink_to(copy)
    with pytest.raises(ValueError):
        capture.block(path, marker, 2, True)
