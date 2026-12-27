import io
import wave
import zipfile

import numpy as np
import pytest

from scripts import v6_italian_data as data


def sample(length=1500, rate=16000, channels=1):
    raw = io.BytesIO()
    with wave.open(raw, "wb") as f:
        f.setparams((channels, 2, rate, length, "NONE", ""))
        f.writeframes((np.arange(length * channels) % 18000).astype("<i2").tobytes())
    return raw.getvalue()


def test_wave_pad_reaches_last_real_sample_once():
    values, n = data.decode(sample())
    assert n == 1500 and values.shape == (2560,)
    assert values[1499] == 1499 / 32768 and not values[1500:].any()
    x, n = data.decode(sample(1280))
    assert len(x) == n == 1280


@pytest.mark.parametrize("args", [(500, 48000), (80, 16000, 2), (0, 16000)])
def test_invalid_wave(args):
    with pytest.raises(ValueError):
        data.decode(sample(*args))


def test_audio_universe_does_not_need_an_annotation_or_a_filename_order():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("emozionalmente/audio/023.wav", sample(512))
        z.writestr("emozionalmente/audio/001.wav", sample())
        z.writestr("__MACOSX/emozionalmente/audio/._001.wav", b"")
    with zipfile.ZipFile(buf) as z:
        names = data.order(z, 2)
        assert names == ["001.wav", "023.wav"]
        with pytest.raises(ValueError):
            data.order(z, 3)
    with zipfile.ZipFile(buf, "a") as z:
        z.writestr("emozionalmente/audio/../004.wav", sample())
    with zipfile.ZipFile(buf) as z, pytest.raises(ValueError):
        data.order(z, 3)


def test_extract_preserves_order_and_does_not_use_padded_energy(monkeypatch):
    cases = [sample(1280), sample(1650)]

    def get(wave):
        return np.full((len(wave) // 320, 42), wave.sum(), np.float32), None, None

    result = data.frames(cases, get)
    assert result["frames"].shape == (12, 42)
    assert result["ticks"].tolist() == [1, 2]
    w, n = data.decode(cases[-1])
    assert result["energy"].shape == (2, 2)
    assert result["energy"][1].tolist() == pytest.approx(
        [n / 16000, np.sqrt(np.mean(w[:n] ** 2))]
    )
    assert result["frames"][4, 3] == pytest.approx(w.sum())


def test_shard_key_catches_permutation_and_boundary():
    left = ["1.wav", "2.wav"]
    right = ["2.wav", "1.wav"]
    assert data.key(left) != data.key(right)
    assert data.key(["1", "23"]) != data.key(["12", "3"])
