import numpy as np
import pytest

from scripts import v6_language_features as feats


def test_wave_reader_refuses_short_or_nonfinite_segments():
    for x in (np.zeros(112), np.full(2400, np.nan), np.zeros((2500, 2))):
        with pytest.raises(ValueError):
            feats.normalize(x, 16000)
    x = feats.normalize(np.full(44100, 0.1, np.float32), 44100)
    assert x.shape == (16000,) and x.dtype == np.float32


def test_compact_features_drop_incomplete_ticks_and_keep_order():
    x = np.arange(8 * 7 * 2).reshape(8, 7, 2)
    lengths = list(range(4, 8)) * 2
    ids = [2, 4, 6, 0, 3, 5, 7, 1]
    packed = feats.Bank(lengths, 2)
    packed.add(ids, x[ids])
    data = packed.finish()
    assert data["lengths"].tolist() == lengths
    assert np.array_equal(
        data["states"], np.concatenate([x[i, :n] for i, n in enumerate(lengths)])
    )
    assert data["states"].dtype == np.float16


def test_feature_bank_catches_missing_duplicate_invalid_and_short_outputs():
    b = feats.Bank([3, 2], 2)
    for ids, batch in (
        ([0], np.ones((1, 2, 2))),
        ([0], np.full((1, 3, 2), np.nan)),
        ([0], np.zeros((1, 3, 4))),
        ([1, 1], np.ones((2, 2, 2))),
    ):
        with pytest.raises(ValueError):
            b.add(ids, batch)
    b.add([0], np.ones((1, 3, 2)))
    with pytest.raises(ValueError):
        b.add([0], np.ones((1, 3, 2)))
    with pytest.raises(ValueError):
        b.finish()


def test_audio_only_control_measures_duration_and_rms():
    rows = feats.energy([np.full(48000, 0.1, np.float32), np.zeros(16000, np.float32)])
    assert np.allclose(rows["states"][0], [1.0, -2 / 3], atol=1e-3)
    assert np.isfinite(rows["states"]).all()
    assert rows["lengths"].tolist() == [1, 1]
