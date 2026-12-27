import numpy as np
import pytest

from scripts import ears_voice_features as f


def test_pooled_voice_sets_no_padded_values_or_unrelated_context():
    x = np.array([[2.0, 1.0], [3.0, 2.0], [0.0, 1.0], [1.0, 2.0], [-40.0, 5.0]])
    real = f.pooled(x, [2, 2, 1])
    assert real.shape == (3, 4)
    np.testing.assert_allclose(real[0], [2.5, 1.5, 0.5, 0.5])
    np.testing.assert_allclose(real[-1], [-40, 5, 0, 0])
    with pytest.raises(ValueError):
        f.pooled(x, [2, 2])
    with pytest.raises(ValueError):
        f.pooled(x, [2, 0, 3])


def signal():
    frames = np.zeros((200, 42))
    frames[:, 32] = np.cos(2 * np.pi * np.arange(len(frames)) / 10)
    frames[:, 33] = np.linspace(-0.5, 0.5, len(frames))
    frames[:, 36] = 1
    return frames


def test_rate_uses_internal_voiced_peaks_and_ignores_pauses_at_edges():
    frames = signal()
    a = f.measure(frames)
    assert abs(a.rate - 5.0) < 0.35
    assert 6 < a.span < 9
    silence = np.full((30, 42), -2.0)
    assert f.measure(silence).span == 0
    frames = np.concatenate([silence, frames, silence])
    b = f.measure(frames)
    assert not b.gap
    assert abs(a.rate - b.rate) < 0.5


def test_energy_arm_cannot_use_pitch_or_voicing():
    frames = signal()
    changed = frames.copy()
    changed[:, 33:] = -1
    for x in [frames, changed]:
        assert f.measure(x, energy=True).span == 0
    assert f.measure(frames, energy=True) == f.measure(changed, energy=True)


def test_long_internal_pause_and_two_frame_confirmation():
    frames = signal()
    frames[55:88] = -2
    assert f.measure(frames).gap > 0.60
    assert f.confirmed(np.array([0.2, 0.98, 0.5, 0.02])) == 0.5
    assert f.confirmed(np.array([0.99])) == 0.0
