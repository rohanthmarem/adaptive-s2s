import numpy as np
import pytest

from scripts import ears_crema_recheck as recheck


def speech(seed):
    rng = np.random.default_rng(seed)
    return np.convolve(rng.normal(0, 0.1, 26320), [0.25, 0.5, 0.25]).astype(np.float32)


def test_silence_does_not_hide_a_copy():
    x = speech(4)
    y = np.pad(x * 0.3, (14472, 32000))
    score = recheck.refine(y, x)
    assert score["correlation"] > 0.999 and score["query_power"] > 0.999
    assert score["ref_power"] > 0.999 and recheck.confirmed(score)


def test_mixed_recording_and_independent_signals_do_not_confirm():
    x, y = speech(86), speech(10)
    assert not recheck.confirmed(recheck.refine(x, y))
    assert not recheck.confirmed(recheck.refine(np.r_[x, y], x))
    assert not recheck.confirmed(recheck.refine(x, np.r_[x, y]))
    assert not recheck.confirmed(recheck.refine(np.zeros_like(x), np.zeros_like(x)))
    with pytest.raises(ValueError):
        recheck.refine(x, np.full_like(y, np.inf))


def test_fractional_delay_matches_and_wrong_reference_does_not():
    delay = 0.375
    rng = np.random.default_rng(5)
    a = speech(412)
    b = np.fft.irfft(
        np.fft.rfft(a) * np.exp(-2j * np.pi * delay * np.fft.rfftfreq(len(a)))
    )
    b += rng.normal(0, 0.001, len(a))
    result = recheck.refine(b, a)
    assert recheck.confirmed(result)
    assert result["correlation"] > 0.999
    assert abs(result["lag"] + delay) < 0.05
