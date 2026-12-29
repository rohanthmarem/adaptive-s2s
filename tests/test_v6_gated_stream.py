from types import SimpleNamespace

import numpy as np
import pytest

from scripts import v6_gated_stream as replay


def test_check_against_the_same_registered_turns_only():
    meta = replay.protocol()
    assert meta["arms"] == ["gated", "project"]
    assert meta["properties"]["earlier_layers"] == [4, 8, 16]
    assert meta["verification"]["limits"] == replay.previous.CFG["verification"]["limits"]
    assert meta["verification"]["corpora"] == ["cremad", "ravdess", "italian"]
    assert meta["verification"]["turns_per_actor"] == 10
    assert meta["properties"]["history"] == replay.previous.CFG["properties"]["history"]


@pytest.mark.parametrize(
    "bad", ["wrong_arm", "reversed_views", "tampered_metadata", "missing_power"]
)
def test_reject_unsealed_selection_before_loading_weights(monkeypatch, bad):
    arm = "gated"
    meta = {"projection": {}, "revision": 5}
    row = {"selected": 0, "cases": [[], []]}
    frozen = {"models": {arm: row}, "metadata": meta}
    monkeypatch.setattr(replay, "committed", lambda path: frozen)
    monkeypatch.setattr(replay.fit, "signature", lambda: {"revision": 5})
    monkeypatch.setattr(replay.fit, "readers", lambda *_: pytest.fail("heads accessed"))
    if bad == "wrong_arm":
        arm = "late"
    if bad == "reversed_views":
        monkeypatch.setitem(replay.fit.ARMS, arm, list(reversed(replay.fit.ARMS[arm])))
    if bad == "tampered_metadata":
        meta["revision"] = -1
    if bad == "missing_power":
        row["selected"] = 2
    with pytest.raises(ValueError):
        replay.reader(arm)


def test_source_coordinates_use_actual_wavlm_layers_once_per_turn(monkeypatch):
    order = np.array([4, 0, 2])
    arr = {
        k: np.arange(5, dtype=np.float32)[:, None] + i * 10
        for i, k in enumerate(replay.fit.ARMS["gated"])
    }
    arr["wf12"] = np.full((5, 1), 11.0, np.float32)
    monkeypatch.setattr(replay.pool, "combine", lambda d: (arr, {"rows": 5}))
    monkeypatch.setattr(
        replay, "committed", lambda p: {"arrays": {"gated": {"cremad": {"sha": "abc"}}}}
    )
    monkeypatch.setattr(replay, "digest", lambda path: "abc")
    monkeypatch.setattr(replay.sv, "project", lambda axis, x, power: x + axis)
    monkeypatch.setattr(replay.previous, "baseline", lambda x, heads: x.sum(1))
    readout = SimpleNamespace(
        names=("small", "wide_delta", "early", "middle", "final"),
        bases=dict.fromkeys(("small", "wide_delta", "early", "middle", "final"), 0.0),
        power=0,
        heads=[],
    )
    x, y = replay.reference_batch("gated", readout, "cremad", order, {"rows": 5})
    assert x.shape == (3, 5)
    np.testing.assert_array_equal(x[:, 4], [44, 40, 42])
    np.testing.assert_array_equal(y, [120, 100, 110])
    with pytest.raises(ValueError):
        replay.reference_batch("gated", readout, "cremad", order, {"rows": 6})


@pytest.mark.parametrize("key", ["reader", "arm", "geometry"])
def test_build_requires_a_verified_bridge_before_loading_audio(key, monkeypatch):
    names = ("small", "wide_delta", "early", "middle", "final")
    reader = SimpleNamespace(names=names, layers=(4, 8, 16))
    arm = "gated"
    if key == "reader":
        reader.names = ("small", "small", "early", "middle", "final")
    if key == "arm":
        arm = "hybrid"
    if key == "geometry":
        reader.layers = (4, 8, 12)
    monkeypatch.setattr(replay.pool, "model_for", lambda *_: pytest.fail("model loaded"))
    with pytest.raises(ValueError):
        replay.build(arm, reader)


def test_different_corpus_or_turn_counts_cannot_be_reported_as_same_measurement():
    expected = {"cremad": [2, 3], "italian": [7], "ravdess": [4]}

    def row(value):
        return {"corpora": {k: {"ticks": v} for k, v in value.items()}}

    replay.check_lengths(row(expected), row(expected))
    for old in (expected | {"cremad": [3, 2]}, expected | {"italian": []}, {"cremad": [2, 3]}):
        with pytest.raises(ValueError):
            replay.check_lengths(row(expected), row(old))
