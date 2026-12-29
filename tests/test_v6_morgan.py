import hashlib
import io
import wave
import zipfile

import numpy as np
import pytest

from scripts import v6_morgan as data


def test_development_provenance_and_ontology():
    plan = data.protocol()
    assert list(plan["labels"].values()) == [0, 3, 5, 6]
    assert len(plan["clip"]["seeds"]) == 8
    assert plan["source"]["expected"]["clips"] == 1800
    assert data.MANIFEST.name == "morgan_inputs.json"
    assert len(data.provenance()) >= 6


def test_history_has_equal_length_and_no_future_or_crossovers():
    speakers = np.tile(np.arange(6), 300)
    part = data.timeline(speakers)
    assert np.array_equal(part["actors"], speakers)
    assert part["self"].shape == part["foreign"].shape == (8, 1800, 8)
    assert not np.array_equal(part["self"][1], part["self"][0])
    for key in ("self", "foreign", "rounds"):
        assert np.array_equal(part[key], data.timeline(speakers)[key])
    assert np.array_equal(part["self"] < 0, part["foreign"] < 0)
    for draw, order in enumerate(part["rounds"]):
        assert all(sorted(order[speakers == s]) == list(range(300)) for s in range(6))
        for name in ("self", "foreign"):
            past = part[name][draw]
            rows, cols = np.where(past >= 0)
            prior = past[rows, cols]
            assert np.array_equal(order[prior], np.maximum(0, order[rows] - 8) + cols)
            assert np.array_equal((past >= 0).sum(1), np.minimum(order, 8))
            destination = speakers[prior]
            if name == "self":
                assert np.array_equal(destination, speakers[rows])
            else:
                offset = np.unique((speakers[rows] - destination) % 6)
                assert len(offset) == 1 and offset[0] != 0


@pytest.mark.parametrize(
    "bad",
    [
        np.arange(6),
        np.repeat(np.arange(5), 360),
        np.repeat(np.arange(6), 300).astype("f"),
        np.zeros(1800, int),
        np.tile(np.arange(6), (1, 300)),
        np.arange(1800) % 7,
        np.asarray([1, 2] + [0] * 1798),
    ],
)
def test_wrong_speaker_panel_is_rejected(bad):
    with pytest.raises(ValueError):
        data.timeline(bad)


def test_morgan_mono_resampling_preserves_level_and_complete_intervals():
    for rate in (16000, 22050, 24414, 44100, 48000):
        n = round(rate * 0.551)
        signal = np.full(n, 5000, dtype="<i2")
        raw = wav_bytes(signal, rate)
        actual = data.audio(raw)
        assert actual.shape == (6 * 1280,) and actual.dtype == np.float32
        np.testing.assert_allclose(actual[750:-750], 5000 / 32768, atol=0.0003)
        assert data.key(raw) == hashlib.sha256(signal.tobytes()).hexdigest()


def wav_bytes(signal, rate):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        w.writeframes(signal.tobytes())
    return buf.getvalue()


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"RIFF",
        wav_bytes(np.full(1279, 1, "<i2"), 16000),
        wav_bytes(np.full(16000, 2, "<i2"), 16000)[:-6],
        wav_bytes(np.zeros(24000, "<i2"), 24000),
    ],
)
def test_malformed_empty_or_partial_audio_rejected(raw):
    with pytest.raises(ValueError):
        data.audio(raw)


def test_name_decoding_from_the_published_archive():
    assert data.identify("AF1M01_SCR.wav") == data.Take(0, 0, 0, 1)
    assert data.identify("SM3V30_SCR.wav") == data.Take(5, 2, 2, 30)
    assert data.identify("CF2T03_SCR.wav") == data.Take(1, 1, 3, 3)
    assert data.identify("HM1V25_SCR.wav") == data.Take(3, 2, 1, 25)
    for k in (
        "AF3M00_SCR.wav",
        "CF5T04_SCR.wav",
        "HM2X15_SCR.wav",
        "NM2V08_SCR.wav",
        "AM3M31_SCR.wav",
        "../SM1T22_SCR.wav",
        "AF1M11.wav",
    ):
        with pytest.raises(ValueError):
            data.identify(k)


def test_inventory_demands_exactly_one_item_per_speaker_cue_style_and_file():
    entries = [
        data.Take(s, c, e, j)
        for s in range(6)
        for c in range(3)
        for e in range(4)
        for j in range(1, 26)
    ]
    data.balanced(entries)
    for panel in (
        entries[:-1],
        entries + [entries[0]],
        entries[:-1] + [entries[0]],
        entries[:-1] + [data.Take(1, 1, 1, 30)],
    ):
        with pytest.raises(ValueError):
            data.balanced(panel)


def test_no_mutable_duplicate_or_missing_material_allowed(tmp_path):
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as z:
        for path in ["__MACOSX/._AM3M01_SCR.wav", ".DS_Store", "AM3M01_SCR.wav", "AM3M02_SCR.wav"]:
            z.writestr(path, wav_bytes(np.full(8000, 700, "<i2"), 24414))
    with zipfile.ZipFile(tmp_path / "a.zip") as z:
        assert set(data.names(z)) == {"AM3M01_SCR.wav", "AM3M02_SCR.wav"}
        with pytest.raises(ValueError, match="Duplicate"):
            data.index(z)
