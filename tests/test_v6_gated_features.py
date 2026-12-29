import numpy as np
import pytest

from scripts import v6_gated_features as data


def rows():
    return [
        {"id": str(i), "corpus": "cremad", "speaker": str(i), "fold": f, "n_ticks": i + 1}
        for i, f in enumerate([0, -1, 4, 2, 1, 3])
    ]


def test_excludes_everything_outside_training_and_replays_order():
    source = rows()
    assert data.indices(source, "training") == [0, 3, 4, 5]
    assert data.indices(source, "development") == [0, 2, 3, 4, 5]
    with pytest.raises(ValueError):
        data.indices(source, "held")
    source[1]["speaker"] = "0"
    with pytest.raises(ValueError):
        data.indices(source, "training")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("id", "0"),
        ("corpus", "other"),
        ("speaker", ""),
        ("fold", 5),
        ("fold", False),
        ("n_ticks", 0),
        ("n_ticks", 65),
    ],
)
def test_rejects_bad_split_before_access(key, value):
    source = rows()
    source[-1][key] = value
    with pytest.raises(ValueError):
        data.indices(source, "training")


def test_packs_are_complete_and_aligned():
    counts = np.array([1, 3, 2, 2], dtype=np.int64)
    assert data.spans(counts, 5) == [(0, 2), (2, 4)]
    assert data.spans(counts, 8) == [(0, 4)]
    assert data.spans(counts, 4) == [(0, 2), (2, 4)]
    with pytest.raises(ValueError):
        data.spans(counts, 2)


def test_manifest_rejects_leaks_partial_counts_and_unexpected_precision(tmp_path):
    path = tmp_path / "frames.npz"
    frames = np.zeros((12, 512), dtype=np.float16)
    ticks = np.array([1, 2], dtype=np.int64)
    np.savez(path, frames=frames, lengths=ticks * 4)
    assert data.validate(path, ticks) == data.digest(path)
    for corrupt in (
        {"frames": frames, "lengths": ticks * 4, "labels": ticks},
        {"frames": frames.astype(np.float32), "lengths": ticks * 4},
        {"frames": frames, "lengths": ticks[::-1] * 4},
        {"frames": frames[:-1], "lengths": ticks * 4},
        {"frames": frames + np.float16(np.nan), "lengths": ticks * 4},
        {"frames": frames, "lengths": ticks.astype(np.float32) * 4},
    ):
        np.savez(path, **corrupt)
        with pytest.raises(ValueError):
            data.validate(path, ticks)


def test_inputs_bound_to_original_geometry():
    cfg = data.guard()
    assert cfg["data"]["n"] == 5778
    assert cfg["data"]["frames"] == 779792


def test_replay_locked_parts_prohibits_overwrite(tmp_path):
    called = []

    def builder():
        called.append(1)
        return np.ones((8, 512), dtype=np.float16)

    path = tmp_path / "frames.npz"
    ticks = np.array([1, 1], dtype=np.int64)
    meta = {"proof": "x"}
    with pytest.raises(ValueError):
        data.part(path, meta, ticks, None)
    original = data.part(path, meta, ticks, builder)
    assert data.part(path, meta, ticks, builder) == original
    assert data.part(path, meta, ticks, None) == original
    assert called == [1]
    with pytest.raises(ValueError):
        data.part(path, {"proof": "y"}, ticks, builder)
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError):
        data.part(path, meta, ticks, builder)
    assert called == [1]
