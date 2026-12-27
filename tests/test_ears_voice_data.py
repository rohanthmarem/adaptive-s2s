import io

import numpy as np
import pytest
import soundfile as sf

from scripts import ears_voice_data as data


def sample(speaker, style, name="a"):
    return {
        "id": name + "-" + speaker + "-" + style,
        "speaker_id": speaker,
        "style": style,
        "text": name,
    }


def test_matched_readings_exclude_different_words_and_multiple_takes():
    a = [sample("one", name) for name in data.STYLES]
    b = [sample("two", name, "b") for name in data.STYLES]
    a[3]["text"] = "<laugh> A!"
    selected = data.matched(a + b[:-1])
    assert len(selected) == 7 and {x["id"] for x in selected} == {x["id"] for x in a}
    assert data.matched(a + [a[0]]) == []
    c = [sample("two", name) for name in data.STYLES]
    with pytest.raises(ValueError):
        data.matched(a + c)


def test_loudest_doesnt_decide_the_boundary():
    rng = np.random.default_rng(12)
    audio = rng.normal(0, 0.04, 7 * 16000).astype(np.float32)
    audio[3 * 16000 : 3 * 16000 + 7200] = 0
    audio[:4800] = 0
    audio[-4800:] = 0
    audio[16000:22000] *= 8
    a, b = data.split(audio)
    assert 3 * 16000 <= len(a) <= 3 * 16000 + 7200
    np.testing.assert_array_equal(np.concatenate([a, b]), audio)
    with pytest.raises(ValueError):
        data.split(audio[:2400])


def test_read_input_and_handling_mono():
    waveform = np.linspace(-0.5, 0.5, 8000, dtype=np.float32)
    buffer = io.BytesIO()
    sf.write(buffer, waveform, 8000, format="WAV")
    decoded = data.read(buffer.getvalue())
    assert decoded.dtype == np.float32 and len(decoded) == 16000
    buffer = io.BytesIO()
    sf.write(buffer, waveform[:10], 16000, format="WAV")
    with pytest.raises(ValueError):
        data.read(buffer.getvalue())


def test_mask_and_lengths_checked(tmp_path):
    frames = [np.full((8, 42), 0.6, dtype=np.float16)]
    bad = np.zeros((7, 42), dtype=np.float16)
    data.pack(tmp_path, "good", frames, [{"name": "a"}], {"inputs": "fixture"})
    records, bank, lens = data.unpack(tmp_path, "good", {"inputs": "fixture"})
    assert records == [{"name": "a"}]
    assert lens.tolist() == [8]
    np.testing.assert_array_equal(bank, frames[0])
    with pytest.raises(ValueError):
        data.pack(tmp_path, "bad", [bad], [{}], {})
    with pytest.raises(ValueError):
        data.unpack(tmp_path, "good", {"inputs": "mismatch"})
