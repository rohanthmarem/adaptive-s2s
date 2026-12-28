import numpy as np
import pytest
import torch

from scripts import v6_reference_vectors as vectors


def test_feature_replay_restores_unsorted_turns_without_padding():
    ticks = np.array([4, 1, 2, 6, 1])
    frames = np.zeros((ticks.sum() * 4, 42), np.float32)
    frames[:, 0] = np.repeat([1, 2, 3, 4, 5], ticks * 4)
    frames[:, 1] = np.arange(0, len(frames)) % 8

    def encode(x):
        return x[:, ::4, :2]

    results = vectors.reduce_bank(frames, ticks, encode, batch_size=3)
    np.testing.assert_allclose(results[:, 0], [1, 2, 3, 4, 5])
    np.testing.assert_allclose(results[:, 2], 0)
    np.testing.assert_allclose(results[0], [1, 2, 0, 2])
    for value in (0, 1):
        truth = vectors.reduce_bank(frames, ticks, encode if value else None, 1)
        if value:
            np.testing.assert_array_equal(results, truth)
        else:
            assert truth.shape == (5, 84)
            np.testing.assert_allclose(truth[:, 0], [1, 2, 3, 4, 5])


def test_wrong_grid_or_nonfinite_hidden_state_is_rejected():
    n = np.array([3])
    x = np.ones((12, 42), np.float32)
    for encoder in (lambda raw: raw, lambda raw: raw[:, ::4] * torch.nan):
        with pytest.raises(ValueError):
            vectors.reduce_bank(x, n, encoder)
    for bad in (np.array([0]), np.array([3.0]), np.array([2, 2])):
        with pytest.raises(ValueError):
            vectors.reduce_bank(x, bad, None)


def test_different_splits_and_training_speakers_never_mix():
    train = np.array([1, 1, 0, 0], bool)
    corpora = np.array([6, 6, 6, 7])
    actors = np.array([0, 1, 0, 2])
    with pytest.raises(ValueError):
        vectors.validate_speakers(actors, train, corpora)
    vectors.validate_speakers(np.array([0, 1, 2, 0]), train, corpora)


def test_integer_feature_scale_on_development_only():
    raw = np.array([[-127, 0, 127]], np.int8)
    np.testing.assert_allclose(
        vectors.dequantize(raw), raw.astype(np.float32) / vectors.growth.SCHEMA["scale"]
    )
    with pytest.raises(ValueError):
        vectors.dequantize(raw.astype(np.float32))
