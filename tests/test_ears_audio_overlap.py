import numpy as np
import pytest

from scripts import ears_audio_overlap as audio


def signal(k, n=32000):
    rng = np.random.default_rng(k)
    amp = np.repeat(rng.lognormal(0, 0.85, n // 160 + 1), 160)[:n]
    return (amp * rng.normal(size=n)).astype(np.float32)


def test_gain_absolute_offset_and_lag_are_nuisances():
    x = signal(54)
    y = -0.28 * x[153:] + 0.032
    result = audio.agreement(y, x)
    assert result["lag"] == 153
    assert result["covered"] >= 0.98
    assert result["correlation"] == pytest.approx(1.0, abs=1e-5)
    assert audio.reused(result)
    assert audio.reused(audio.agreement(np.pad(y[84:], (84, 76)), x))


def test_no_match_for_silence_small_or_opposite_temporal_order():
    x = signal(951)
    for y in [x[::-1], np.zeros_like(x), x[:600], signal(361)]:
        assert not audio.reused(audio.agreement(y, x))
    with pytest.raises(ValueError):
        audio.agreement(np.full_like(x, np.nan), x)


def test_realignment_by_noninteger_envelope_step():
    refs = [signal(i) for i in range(22)]
    targets = [np.pad(refs[i][523:-204] * 0.53, (56, 462)) for i in [0, 8, 15, 21]]
    assert audio.retrieve(targets, refs, block=8)[:, 0].tolist() == [0, 8, 15, 21]


def test_no_clipping_short_pieces_into_valid_query():
    refs = [signal(601), signal(81)]
    assert (audio.retrieve([signal(16, 850), signal(4, 6500)], refs) == -1).all()
