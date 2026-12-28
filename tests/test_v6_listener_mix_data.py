import hashlib
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import v6_listener_mix_data as data
from scripts import v6_listener_mix_schedule as mix


def bank(items):
    return np.concatenate([np.full((4, 42), i, dtype=np.int8) for i in items])


def original():
    return {
        "frames": bank(range(6)),
        "ticks": np.ones(6, dtype=np.int64),
        "train": np.array([True] * 3 + [False] * 3),
        "classes": np.array([6, 7, 8, 6, 7, 8]),
        "votes": np.eye(8)[np.arange(6)],
        "y": np.arange(6),
    }


def corpus(name, values, grid):
    rows = len(values)
    return data.External(
        name,
        bank(values),
        np.ones(rows, dtype=np.int64),
        np.arange(rows) % 7,
        np.eye(7)[np.arange(rows) % 7],
        tuple((name, k) for k in grid),
    )


def pair():
    return (
        corpus("subesco", [0, 6, 7, 8, 9, 10, 11], [1, 1, 2, 2, 3, 3, 3]),
        corpus("mcae", [3, 12, 13, 14, 15, 16, 17], [1, 1, 1, 1, 2, 2, 2]),
    )


def assemble(external=None, prior=None, minimum=2):
    return data.assemble(
        original() if prior is None else prior, pair() if external is None else external, minimum
    )


def test_skip_duplicates_from_known_development_and_train_then_drop_singletons():
    combined = assemble()
    subset = combined.fields
    assert combined.source.tolist() == [6, 7, 8, 0, 0, 0] + [9] * 5 + [10] * 6
    assert subset["frames"][::4, 0].tolist() == list(range(6)) + list(range(7, 12)) + list(
        range(12, 18)
    )
    assert list(combined.groups[:6]) == [None] * 6
    assert subset["classes"].tolist() == [6, 7, 8, 6, 7, 8] + [7] * 11
    assert subset["y"].tolist() == list(range(6)) + [2, 3, 4, 5, 7] + [1, 2, 3, 4, 5, 7]
    assert (subset["votes"].argmax(1) == subset["y"]).all()
    assert (subset["votes"][6:, 6] == 0).all()
    assert combined.removed == {
        "subesco": {"duplicates": 1, "undersized": 1},
        "mcae": {"duplicates": 1, "undersized": 0},
    }
    for k, arr in original().items():
        np.testing.assert_array_equal(subset[k][: len(arr)], arr)


def test_remove_both_members_even_across_sources_and_hear_entire_sequence():
    a, b = pair()
    a.frames[-4:] = b.frames[-4:]
    combined = assemble((a, b))
    assert not np.any(combined.fields["frames"] == 17)
    assert combined.removed["subesco"]["duplicates"] == combined.removed["mcae"]["duplicates"] == 2
    frames = bank([1, 2, 1, 3, 1, 2])
    fingerprints = data.fingerprints(frames, np.array([2, 2, 2]))
    assert fingerprints[0] == fingerprints[2] != fingerprints[1]
    assert fingerprints[0] == hashlib.sha256(frames[:8].tobytes()).hexdigest()
    with pytest.raises(ValueError):
        data.fingerprints(frames[:-1], np.array([2, 2, 2]))


def test_freeze_has_only_approved_fields_and_numerical_arrays():
    combined = assemble()
    payload, receipt = data.pack(combined, data.CONFIG)
    seeds = data.CONFIG["base"]["seeds"]
    assert set(payload) == set(original()) | {"source", "rotation"}
    assert payload["rotation"].shape == (len(seeds), 17)
    assert all(x.dtype.kind in "biuf" for x in payload.values())
    assert receipt["rows"] == {"0": 3, "6": 1, "7": 1, "8": 1, "9": 5, "10": 6}
    for seed, idx in zip(seeds, payload["rotation"], strict=True):
        np.testing.assert_array_equal(idx, mix.rotation(combined.groups, data.CONFIG, seed))
        assert receipt["donors"][str(seed)] == mix.pin(idx)
    prior = receipt["array_sha256"]
    combined.fields["votes"][-1] = np.eye(8)[2]
    assert data.pack(combined, data.CONFIG)[1]["array_sha256"] != prior


@pytest.mark.parametrize(
    "kind",
    [
        "rows",
        "ticks",
        "labels",
        "negative",
        "denominator",
        "finite",
        "shape",
        "group",
        "width",
        "codes",
        "minimum",
        "cross_domain",
        "nonintegral",
    ],
)
def test_reject_bad_examples(kind):
    a, b = pair()
    prior = original()
    if kind == "rows":
        a = replace(a, votes=a.votes[:-1])
    if kind == "ticks":
        a.ticks[-1] = 0
    if kind == "labels":
        b.intended[-1] = 7
    if kind == "negative":
        a.votes[1, :2] = [2, -1]
    if kind == "denominator":
        a.votes[1, :2] = [0.75, 0.25]
    if kind == "finite":
        a.votes[2, 4] = np.nan
    if kind == "shape":
        a = replace(a, frames=a.frames[:, :39])
    if kind == "group":
        a = replace(a, keys=a.keys[:-1])
    if kind == "width":
        a = replace(a, frames=a.frames.astype(np.int16))
    if kind == "codes":
        prior["classes"][2] = 9
    if kind == "cross_domain":
        b = replace(b, keys=a.keys)
    if kind == "nonintegral":
        b = replace(b, intended=b.intended.astype(float))
    with pytest.raises(ValueError):
        assemble((a, b), prior, 10 if kind == "minimum" else 1)


def test_external_pcm_scale_and_whole_time_ticks():
    keys = [SimpleNamespace(actor="one", sentence=1, emotion=i, repetition=1) for i in range(3)]
    x = np.broadcast_to(
        np.array([0.4, 0.6, -0.6, -1.6, 140, -180] * 7, dtype="f4"), (24, 42)
    ).copy()
    raw = [{"frames": x[:4], "ticks": np.array([1])}, {"frames": x[4:], "ticks": np.array([2, 3])}]
    bundle = data.external("subesco", keys, np.eye(7)[:3], iter(raw), 1)
    assert bundle.ticks.tolist() == [1, 2, 3]
    assert bundle.keys == (("subesco", "one", 1, 1),) * 3
    assert bundle.frames.dtype == np.int8
    np.testing.assert_array_equal(bundle.frames[1, :6], [0, 1, -1, -2, 127, -127])
    x[0, 0] = np.inf
    with pytest.raises(ValueError):
        data.external("subesco", keys, np.eye(7)[:3], iter(raw), 1)


def test_admissible_weights_are_joint_paired_controls():
    a, b = pair()
    a.votes[:] = np.roll(a.votes, shift=1, axis=1)
    a.votes[-1, :2] = 0.5
    example = assemble((a, b))
    new = example.fields["votes"][10]
    assert new.tolist() == [0.5, 0.5, 0, 0, 0, 0, 0, 0]
    assert example.fields["y"][10] == 7
