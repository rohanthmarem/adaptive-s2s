import io
import tarfile
from itertools import product

import numpy as np
import pytest
import soundfile as sf

from scripts import v6_subesco as bn
from scripts.v6_cache import digest


def names():
    return [
        f"{sex}_{i:02d}_PERSON{chr(65 + i)}_S_{s}_{e.upper()}_{r}.wav"
        for sex, i, s, e, r in product(
            "FM", range(1, 11), range(1, 11), bn.SPEC["emotions"], range(1, 6)
        )
    ]


def test_paper_and_hub_names_match_despite_alternate_number_and_take_marker():
    first = bn.parse("F_02_TITHI_S_10_SURPRISE_5.wav")
    other = bn.parse("F_12_TITHI_S_10_SURPRISE_TAKE_5.WAV")
    assert first.key == other.key == ("F_TITHI", 10, 6, 5)
    assert first.number != other.number
    assert bn.parse("F_02_MONIKA_S_1_NEUTRAL_5.wav").emotion == 4


@pytest.mark.parametrize(
    "name",
    [
        "M_01_A_S_0_FEAR_1.wav",
        "M_02_A_S_11_FEAR_1.wav",
        "M_01_A_S_1_FEAR_6.wav",
        "M_01_A_S_1_FEAR_0.wav",
        "M_01_A_S_1_CALM_2.wav",
        "F_0_A_S_1_NEUTRAL_2.wav",
        "../F_12_TITHI_S_10_SURPRISE_TAKE_5.wav",
        "F_02_MONIKA_S_1_NEUTRAL_5.wav.old",
    ],
)
def test_malformed_keys_rejected(name):
    with pytest.raises(ValueError):
        bn.parse(name)


def test_every_gender_actor_sentence_emotion_take_required():
    rows = names()
    info = bn.verify_grid(rows)
    assert info["actors"] == 20 and info["size"] == 7000
    for new in [rows[:-1], rows[:-1] + [rows[0]], [rows[0].replace("_01_", "_11_"), *rows[1:]]]:
        with pytest.raises(ValueError):
            bn.verify_grid(new)


def waveform(n=3900):
    audio = io.BytesIO()
    sf.write(audio, np.sin(np.arange(n) * 0.1) * 0.08, 16000, format="WAV")
    return audio.getvalue()


def test_feature_bits_depend_on_pcm_only():
    raw = waveform()
    item = bn.features(raw)
    assert item.shape == (12, 42) and item.dtype == np.float32
    assert np.array_equal(item, bn.features(waveform(3840)))
    with pytest.raises(ValueError):
        bn.features(waveform(1000))


def archive(path, members):
    with tarfile.open(path, mode="w:gz") as out:
        for name, payload in members:
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            out.addfile(info, io.BytesIO(payload))


def test_read_regular_members_only(tmp_path):
    name = "F_12_TITHI_S_10_SURPRISE_TAKE_5.wav"
    p = tmp_path / "tiny.tar.gz"
    archive(p, [("./subesco/" + name, b"data"), ("subesco/.DS_Store", b"")])
    assert list(bn.members(p)) == [(name, b"data")]
    archive(p, [("../" + name, b"data")])
    with pytest.raises(ValueError):
        list(bn.members(p))


def test_blocks_exclude_names_and_are_bound_to_order_and_waveform(tmp_path):
    samples = [("M_01_A_S_2_ANGER_1.wav", waveform()), ("M_01_A_S_2_ANGER_2.wav", waveform(5400))]
    dest = tmp_path / "one.npz"
    receipt = bn.store_batch(dest, samples, "test")
    with np.load(dest) as z:
        assert set(z) == {"ticks", "frames"}
        np.testing.assert_array_equal(z["ticks"], [3, 4])
        assert z["frames"].shape == (28, 42)
    assert receipt["sha"] == digest(dest) and receipt["ticks"] == 7
    assert receipt == bn.store_batch(dest, samples, "test")
    rev = bn.store_batch(tmp_path / "rev.npz", list(reversed(samples)), "test")
    assert receipt["source"] != rev["source"]
    assert receipt["sha"] != rev["sha"]


def test_checksum_checked_before_publication(tmp_path):
    p = tmp_path / "partial"
    p.write_bytes(b"tiny")
    bn.verify_archive(p, 4, digest(p))
    for size, sha in [(3, digest(p)), (4, "0" * 64)]:
        with pytest.raises(ValueError):
            bn.verify_archive(p, size, sha)


def test_original_archive_spellings_and_isolated_typo():
    for written, expected in [("ANGRY", "ANGER"), ("HAPPY", "HAPPINESS"), ("SAD", "SADNESS")]:
        assert bn.parse(f"M_01_A_S_1_{written}_2.wav") == bn.parse(f"M_01_A_S_1_{expected}_2.wav")
    assert bn.parse("F_02_MONIKA_S_2_SURPRISE_3].wav") == bn.parse("F_02_MONIKA_S_2_SURPRISE_3.wav")
    with pytest.raises(ValueError):
        bn.parse("F_02_MONIKA_S_2_SURPRISE_4].wav")


def test_stereo_downmix_is_an_arithmetic_mean_before_resampling():
    def wave(x):
        f = io.BytesIO()
        sf.write(f, x, 44100, format="WAV", subtype="FLOAT")
        return f.getvalue()

    channels = np.random.default_rng(321).normal(scale=0.01, size=(10980, 2)).astype(np.float32)
    expected = bn.features(wave(channels.mean(axis=1)))
    assert np.array_equal(bn.features(wave(channels)), expected)
    assert np.array_equal(bn.features(wave(channels[:, ::-1])), expected)
    with pytest.raises(ValueError):
        bn.features(wave(np.ones((10980, 3), dtype=np.float32)))
