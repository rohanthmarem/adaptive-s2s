from types import SimpleNamespace

import numpy as np
import pytest

from scripts import v6_synthetic_voice_pool as pool


def values(name, indices):
    return {
        k: np.repeat(np.asarray(indices, dtype=np.float32)[:, None], d, axis=1)
        for k, d in pool.encoder.GROUPS[name].items()
    }


def sample(name="wf", rows=((1, 0, 4), (3, 2))):
    return [(np.array(ids, np.int32), values(name, ids)) for ids in rows]


@pytest.mark.parametrize("group", ["wf", "raw", "old"])
def test_materialization_follows_recording_order_not_shard_order(group):
    expected = values(group, range(5))
    actual = pool.ordered(sample(group), group, 5)
    assert actual.keys() == expected.keys()
    for key, x in expected.items():
        np.testing.assert_array_equal(actual[key], x)


@pytest.mark.parametrize(
    "case",
    [
        "gap",
        "repeat",
        "duplicate",
        "wrong",
        "negative",
        "dtype",
        "twod",
        "shape",
        "count",
        "nan",
        "extra",
        "missing",
        "view",
        "size",
    ],
)
def test_every_recording_and_every_view_required(case):
    blocks = sample()
    ids, xs = blocks[0]
    k = next(iter(xs))
    if case == "gap":
        blocks.pop()
    if case == "repeat":
        ids[-1] = 3
    if case == "duplicate":
        ids[-1] = 1
    if case == "wrong":
        ids[-1] = 5
    if case == "negative":
        ids[-1] = -1
    if case == "dtype":
        blocks[0] = (ids.astype(np.float32), xs)
    if case == "twod":
        blocks[0] = (ids[:, None], xs)
    if case == "shape":
        xs[k] = xs[k][:, 1:]
    if case == "count":
        xs[k] = xs[k][:-1]
    if case == "nan":
        xs[k][1, -1] = np.inf
    if case == "extra":
        xs["new"] = xs[k].copy()
    if case == "missing":
        xs.pop(k)
    if case == "view":
        xs[k] = xs[k].astype(np.float64)
    n = 0 if case == "size" else 5
    with pytest.raises(ValueError):
        pool.ordered(blocks, "wf", n)


def test_inputs_are_independent_of_targets_and_physical_indices():
    a = pool.ordered(sample(), "wf", 5)
    b = pool.ordered(sample(rows=((4, 2), (3, 1, 0))), "wf", 5)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])


def test_encoders_get_only_raw_audio_and_ticks(monkeypatch):
    waves = [np.zeros(1280, np.float32), np.zeros(2560, np.float32)]
    ticks = np.array([1, 2], np.int32)
    encoder = SimpleNamespace(stem=object(), network=object())
    sentinel = object()

    def features(w, t, model, device, batch):
        assert w is waves and t is ticks and model is encoder.stem and device == "cpu"
        assert batch == pool.encoder.pool.LIMITS["batch"]
        return sentinel

    def encode(model, x, n, name):
        assert model is encoder.network and x is sentinel and n is ticks and name == "wf"
        return values(name, [0, 1])

    monkeypatch.setattr(pool.encoder.pool.audio, "convolve", features)
    monkeypatch.setattr(pool.encoder, "encode_turns", encode)
    out = pool.extract(waves, ticks, "wf", (encoder.stem, encoder.network))
    assert set(out) == {"wf4", "wf8", "wf12", "wf16"}


def test_controls_use_original_front_end(monkeypatch):
    model = object()

    def original(w, t, net):
        assert net is model
        return values("old", [0, 1])

    monkeypatch.setattr(pool.encoder.legacy, "front_end", original)
    waves = [np.zeros(1280, np.float32)] * 2
    out = pool.extract(waves, np.ones(2, np.int32), "old", model)
    assert "wide_delta" in out and "middle" in out and "final" in out


@pytest.mark.parametrize("bad", ["stage", "group", "sealed", "fit", "absent"])
def test_one_way_seals_before_any_acoustic_read(monkeypatch, tmp_path, bad):
    monkeypatch.setattr(pool.data, "receipt", lambda s: tmp_path / s)
    for name in ("inputs_development", "inputs_test", "fit"):
        (tmp_path / name).touch()
    part = "development"
    group = "wf"
    if bad == "stage":
        part = "val"
    if bad == "group":
        group = "wf24"
    if bad == "sealed":
        (tmp_path / "features_development").touch()
    if bad == "fit":
        part = "test"
        (tmp_path / "fit").unlink()
    if bad == "absent":
        (tmp_path / "inputs_development").unlink()
    with pytest.raises(ValueError):
        pool.require(part, group, True)
