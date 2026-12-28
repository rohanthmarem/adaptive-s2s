import numpy as np
import pytest
import torch

from scripts import v6_listener_frames as frames


def example(width=12, rows=26):
    rng = np.random.default_rng(821)
    counts = rng.integers(1, 12, rows)
    values = rng.normal(size=(counts.sum(), width)).astype(np.float16)
    return counts, values


def test_four_ticks_do_not_cross_the_utterance_boundary():
    counts = np.array([1, 2, 3, 4, 5, 10])
    ids = frames.sample_ids(counts)
    np.testing.assert_array_equal(
        ids, [[0] * 4, [1, 1, 1, 2], [3, 3, 4, 5], [6, 7, 8, 9], [10, 11, 12, 14], [15, 18, 21, 24]]
    )


def test_projection_is_independent_of_validation_and_replay_uses_original_basis():
    n, x = example()
    train = np.arange(len(n)) % 3 != 1
    basis = frames.fit_basis(x, n, train, 6)
    other = x.copy()
    other[~np.repeat(train, n)] = np.float16(99)
    for a, b in zip(basis, frames.fit_basis(other, n, train, 6), strict=True):
        np.testing.assert_array_equal(a, b)
    actual = frames.project(x, basis, block=13)
    np.testing.assert_allclose(actual, frames.project(x, basis, block=len(x)), rtol=1e-6, atol=1e-6)
    assert actual.shape == (len(x), 6) and actual.dtype == np.float32
    assert not np.array_equal(actual, frames.project(other, basis))


def test_packed_collection_restores_variable_length_order_before_half():
    n, x = example(640)
    features = np.zeros((len(x) * 4, 42), np.float32)
    features[::4, 0] = x[:, 0]
    features[::4, 1] = np.arange(len(x))

    class Net:
        def encode(self, batch):
            return torch.from_numpy(x).float()[batch[:, ::4, 1].long()], None

    expected = frames.src.features.pool(x, n)
    got = frames.collect_pair(Net(), features, n, expected)
    np.testing.assert_array_equal(got, x)
    expected[1, -1] += 0.01
    with pytest.raises(ValueError, match="pooled"):
        frames.collect_pair(Net(), features, n, expected)


def test_stem_must_match_native_moments_before_grouping_frames():
    n, x = example(512)
    raw = np.repeat(x, 4, axis=0)
    raw[::4] *= -1

    def encoder(batch, lengths):
        last = torch.cat([batch, batch[:, :, :256]], dim=-1)
        return batch, batch, last

    target = torch.from_numpy(np.column_stack((raw, raw[:, :256]))).float().numpy()
    expected = frames.src.features.pool(target, n * 4)
    got = frames.collect_wave(encoder, raw, n, expected)
    np.testing.assert_array_equal(got, target.reshape(-1, 4, 768).mean(1).astype(np.float16))
    expected[0, 0] += 0.01
    with pytest.raises(ValueError, match="pooled"):
        frames.collect_wave(encoder, raw, n, expected)


@pytest.mark.parametrize("issue", ["empty", "negative", "zero", "oversize", "float"])
def test_bad_lengths_fail_before_sampling(issue):
    with pytest.raises(ValueError):
        frames.sample_ids(
            np.array(
                {"empty": [], "negative": [-1], "zero": [0], "oversize": [513], "float": [2.0]}[
                    issue
                ]
            )
        )


def test_order_and_full_coverage_of_projected_views():
    _, x = example(192)
    x = x.astype("float32")
    a = frames.select(x, "wide")
    np.testing.assert_array_equal(x, a)
    np.testing.assert_array_equal(frames.select(x, "small"), np.tile(x[:, :64], (1, 3)))
    np.testing.assert_array_equal(frames.select(x, "no_wave")[:, 128:], x[:, :64])
    np.testing.assert_array_equal(frames.select(x, "no_wide")[:, 64:128], x[:, :64])
    with pytest.raises(ValueError):
        frames.select(x, "unknown")
    with pytest.raises(ValueError):
        frames.select(x[:, :64], "wide")


def test_invalid_features_do_not_enter_half_cache():
    for item in [float("inf"), float("nan"), 1e10]:
        with pytest.raises(ValueError):
            frames.half(np.full((7, 32), item, np.float32))
    with pytest.raises(ValueError):
        frames.half(np.empty((0, 320), np.float32))


def test_no_access_to_target_before_all_fits(monkeypatch, tmp_path):
    monkeypatch.setattr(frames, "FIT", tmp_path / "missing.json")
    for split in ("cremad", "italian", "ravdess"):
        with pytest.raises(ValueError, match="fit"):
            frames.require(split, False)
    with pytest.raises(ValueError):
        frames.require("pilot", True)
    monkeypatch.setattr(frames, "INPUTS", tmp_path / "sealed.json")
    frames.INPUTS.write_text("{}")
    with pytest.raises(ValueError, match="sealed"):
        frames.require(frames.DEV, True)
