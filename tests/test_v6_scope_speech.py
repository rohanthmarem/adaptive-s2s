import numpy as np
import pytest
import torch

from adaptive_s2s.prominence import measure_words
from scripts import v6_scope_speech as speech


def sample():
    generator = np.random.default_rng(76441)
    m = [12, 20]
    frames = generator.standard_normal((32, 42)).astype("f4")
    spans = [[(0, 2), (4, 10)], [(0, 1), (1, 8), (11, 16), (17, 20)]]
    return frames, np.array(m), spans


def test_words_clock_features_and_causal_means_cross_no_file_boundaries():
    frames, counts, times = sample()
    block = speech.base(frames, counts, times)
    assert set(block) == {"clock", "signal", "counts", "valid", "frames", "lengths", "times"}
    np.testing.assert_array_equal(block["counts"], [2, 4])
    np.testing.assert_array_equal(block["valid"], [1, 1])
    np.testing.assert_array_equal(block["frames"], frames)
    np.testing.assert_array_equal(block["lengths"], counts)
    clock, signal = measure_words(np.array(times[0]) * 0.02, frames[:12])
    np.testing.assert_allclose(block["clock"][:2, 0], np.log(clock[:, 0]), rtol=1.0e-6)
    np.testing.assert_allclose(block["clock"][:2, 1], np.log1p(clock[:, 1]), rtol=1.0e-6)
    np.testing.assert_allclose(block["clock"][:2, 2:], clock[:, 2:])
    np.testing.assert_allclose(block["signal"][:2], signal)
    tokens = np.arange(8 * 3, dtype=np.float32).reshape(8, 3)
    pooled = speech.pool(block, tokens)
    assert pooled.shape == (6, 2, 3)
    np.testing.assert_array_equal(pooled[0], tokens[[0, 2]])
    np.testing.assert_array_equal(pooled[2], tokens[[3, 5]])
    np.testing.assert_array_equal(pooled[1, 1], np.zeros(3))
    np.testing.assert_array_equal(pooled[-1, 1], np.zeros(3))


def test_no_zero_padding_replaces_direct_word_evidence_silently():
    frames, counts, times = sample()
    times[0][-1] = (12, 17)
    block = speech.base(frames, counts, times)
    np.testing.assert_array_equal(block["valid"], [0, 1])
    missing = speech.base(frames, counts, [None, times[1]], words=[5, 4])
    assert missing["counts"].tolist() == [5, 4]
    assert missing["valid"].tolist() == [0, 1]
    assert not missing["signal"][:5].any() and not missing["clock"][:5].any()
    tokens = np.arange(8 * 3, dtype=np.float32).reshape(8, 3)
    assert not speech.pool(missing, tokens)[:5].any()


def test_frozen_orthogonal_control_and_join_stay_in_the_correct_ticks():
    rng = np.random.default_rng(709)
    wide = rng.standard_normal((5, 2, 768), dtype="f4")
    small = rng.standard_normal((5, 2, 320), dtype="f4")
    a = speech.join(small, wide)
    assert a.shape == (5, 2, 640)
    np.testing.assert_array_equal(a[:, :, :320], small)
    np.testing.assert_allclose(
        a[:, :, 320:], wide @ speech.bank.basis(768, 320), atol=1.0e-6, rtol=1.0e-6
    )
    with pytest.raises(ValueError):
        speech.join(small[:2], wide)
    with pytest.raises(ValueError):
        speech.join(small, wide[:, :, :639])


def test_voice_channels_are_aligned_with_their_own_times():
    frames, counts, times = sample()
    block = speech.base(frames, counts, times)
    taps = np.arange(6 * 2 * 320, dtype="f4").reshape(6, 2, 320)
    clock = speech.design(block, "clock", None)
    assert clock.shape == (6, 4)
    joined = speech.design(block, "guided_medium232", taps)
    assert joined.shape == (6, 854)
    np.testing.assert_array_equal(joined[:, :214], speech.design(block, "signal", None))
    np.testing.assert_array_equal(joined[:, 214:], taps.reshape(6, -1))
    for arm, features in (("random", taps), ("clock", taps), ("wide", taps), ("continued", None)):
        with pytest.raises(ValueError):
            speech.design(block, arm, features)


def test_actor_source_and_stress_are_isolated_from_evaluation_prompts():
    rows = [
        {"id": "ex01_x_00001", "split": "probe", "style": "emphasis", "text": "did *you* say so"},
        {"id": "ex03_x_00004", "split": "probe", "style": "emphasis", "text": "*did* you say so"},
        {"id": "ex02_x_00002", "split": "benchmark", "style": "default", "text": "two words"},
    ]
    clips, actors, y = speech.source(rows)
    assert actors.tolist() == [1, 3]
    assert y.tolist() == [0, 1, 0, 0, 1, 0, 0, 0]
    assert [r["id"] for r in clips] == [rows[i]["id"] for i in (0, 1)]
    rows[-1]["text"] = "Did you say so?"
    with pytest.raises(ValueError):
        speech.source(rows)


def test_shape_or_axis_tampering_blocks_replay():
    frames, counts, times = sample()
    for a, b, c in (
        (frames[:-1], counts, times),
        (frames, counts, times[:1]),
        (frames, np.array([13, 19]), times),
    ):
        with pytest.raises(ValueError):
            speech.base(a, b, c)
    block = speech.base(frames, counts, times)
    with pytest.raises(ValueError):
        speech.pool(block, np.zeros((7, 5)))
    with pytest.raises(ValueError):
        speech.pool(block, np.full((8, 17), np.nan))
    assert torch.tensor(block["valid"]).all()
