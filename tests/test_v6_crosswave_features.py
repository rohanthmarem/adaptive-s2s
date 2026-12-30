import numpy as np
import pytest

from scripts import v6_crosswave_features as data


def test_inventory_preserves_actor_partitions_and_excludes_validation():
    rows = [
        {"corpus": "cremad", "speaker": "a", "fold": 4, "n_ticks": 2, "id": 1},
        {"corpus": "ravdess", "speaker": "b", "fold": 3, "n_ticks": 1, "id": 2},
        {"corpus": "cremad", "speaker": "c", "fold": 0, "n_ticks": 3, "id": 3},
        {"corpus": "cremad", "speaker": "d", "fold": -1, "n_ticks": 4, "id": 4},
    ]
    assert data.training(rows) == [1, 2]
    for change in (
        {"id": 3},
        {"speaker": "c"},
        {"id": 7, "n_ticks": 0},
        {"id": 7, "fold": False},
        {"id": 7, "corpus": "other"},
    ):
        with pytest.raises(ValueError):
            data.training(rows + [dict(rows[0], id=7) | change])


def test_frame_order_is_sealed_and_bounded():
    assert list(data.groups([63, 1, 32, 33], 64)) == [(0, 2), (2, 3), (3, 4)]
    assert list(data.groups([64] * 63 + [63, 1, 2])) == [(0, 65), (65, 66)]
    for invalid in ([], [0], [1.2], [65], [True]):
        with pytest.raises(ValueError):
            list(data.groups(invalid))


def test_opaque_archive(tmp_path):
    path = tmp_path / "features_000.npz"
    frames = np.ones((12, 512), np.float16)
    good = {"frames": frames, "lengths": np.array([4, 8], np.int64)}
    for change in (
        {"speaker": np.ones(2)},
        {"lengths": np.array([8, 4])},
        {"lengths": np.array([4, 8], "i")},
        {"frames": frames.T},
        {"frames": frames.astype("f")},
        {"frames": frames[:-1]},
        {"frames": frames * np.nan},
    ):
        np.savez(path, **(good | change))
        with pytest.raises(ValueError):
            data.validate(path, [1, 2])
    np.savez(path, **good)
    assert data.validate(path, [1, 2]) == data.digest(path)


def test_naming_excludes_sidecars_and_prior_slices():
    for name in (
        "features_0.npz",
        "features_048.npz",
        "../features_000.npz",
        "features_047.json",
        "features_047.npz/",
        "features_047.npz\n",
    ):
        with pytest.raises(ValueError):
            data.packet(name)
    assert (
        data.packet("features_047.npz") == data.ROOT / "features" / "features_047.npz"
    )


def test_invalidated_cache_never_silently_rebuilds(tmp_path):
    meta = {"source": "ab"}
    path = tmp_path / "sample.npz"
    frames = np.ones((4, 512), np.float16)
    h = data.part(path, meta, [1], lambda: frames)
    assert data.part(path, meta, [1], None) == h
    with pytest.raises(ValueError):
        data.part(path, {}, [1], lambda: frames)
    with pytest.raises(ValueError):
        data.part(path, meta, [1], lambda: -frames, True)
    assert data.digest(path) == h
    path.write_bytes(b"broken")
    with pytest.raises(ValueError):
        data.part(path, meta, [1], lambda: frames)


def test_stem_bounds_simultaneous_audio_and_restores_order():
    calls = []

    class Echo:
        def features(self, pcm, state=None):
            calls.append((*pcm.shape, state is not None))
            return pcm[:, ::320, None].expand(-1, -1, 512), pcm[:, -1:]

    ticks = np.array([45, 1, 8, 12, 13, 4, 42, 6])
    waves = [np.full(n * 1280, i, dtype=np.float32) for i, n in enumerate(ticks)]
    result = data.convolve(waves, ticks, Echo())
    assert calls and all(size == 1 and n <= 16 * 1280 for size, n, _ in calls)
    assert sum(not prior for _, _, prior in calls) == len(waves)
    assert sum(prior for _, _, prior in calls) == 4
    assert result.dtype == np.float16
    assert result.shape == (4 * sum(ticks), 512)
    assert np.array_equal(result[:, 0], np.repeat(np.arange(8), ticks * 4))

    with pytest.raises(ValueError):
        data.convolve(waves, ticks + 1, Echo())
    broken = [*waves]
    broken[0] = broken[0].copy()
    broken[0][0] = np.inf
    with pytest.raises(ValueError):
        data.convolve(broken, ticks, Echo())
