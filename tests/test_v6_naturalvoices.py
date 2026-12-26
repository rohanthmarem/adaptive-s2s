import io
import tarfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


@pytest.fixture
def nv(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_naturalvoices

    return v6_naturalvoices


def make_tar(path, samples, rate=16000):
    with tarfile.open(path, "w:gz") as archive:
        for name, signal in samples:
            out = io.BytesIO()
            if name.endswith(".flac"):
                sf.write(out, signal, rate, format="FLAC")
            else:
                out.write(b'{"emotion":"angry"}')
            member = tarfile.TarInfo(name)
            member.size = out.seek(0, 2)
            out.seek(0)
            archive.addfile(member, out)


def test_windows_stay_within_one_utterance_and_ignore_annotation_files(nv, tmp_path):
    signal = np.arange(2 * nv.WIDTH + 1200, dtype=np.float32) / (3 * nv.WIDTH)
    prefix = "./Scaling_10/MSP-PODCAST_0841/MSP-PODCAST_0841_"
    make_tar(tmp_path / "audio.tgz", [(prefix + "1.flac", signal), (prefix + "2.flac", signal[:2000]),
                                      (prefix + "1.json", None), (prefix + "3.flac", signal),
                                      ("./Test/210/MSP-PODCAST_0841/MSP-PODCAST_0841_4.flac", -signal)])
    counts = {}
    data = list(nv.windows(tmp_path / "audio.tgz", {"MSP-PODCAST_0841": "cc-by"}, counts))
    assert counts["excluded_test"] == 1
    assert len(data) == 2
    assert [row[0]["start"] for row in data] == [600, 600 + nv.WIDTH]
    assert data[0][0]["clip"] == "MSP-PODCAST_0841_1"
    np.testing.assert_allclose(data[0][1], signal[600:600 + nv.WIDTH], atol=4e-5)
    assert not list(nv.windows(tmp_path / "audio.tgz", {}, {}))


def test_reject_unexpected_audio_paths(nv, tmp_path):
    make_tar(tmp_path / "audio.tgz", [("../elsewhere.flac", np.ones(nv.WIDTH))])
    with pytest.raises(ValueError):
        list(nv.windows(tmp_path / "audio.tgz", {}, {}))
    assert not (tmp_path.parent / "elsewhere.flac").exists()


def test_native_rate_podcast_is_resampled_before_windowing(nv, tmp_path):
    name = "Scaling_10/MSP-PODCAST_5751/MSP-PODCAST_5751_0.flac"
    rate = 44100
    signal = np.sin(2 * np.pi * 440 * np.arange(rate * 6) / rate) * 0.25
    make_tar(tmp_path / "native.tgz", [(name, signal)], rate=rate)
    counts = {}
    data = list(nv.windows(tmp_path / "native.tgz", {"MSP-PODCAST_5751": "cc-by-sa"}, counts))
    assert len(data) == 1 and counts["samples"] == 96000
    meta, wave = data[0]
    assert len(wave) == nv.WIDTH and meta["start"] == (96000 - nv.WIDTH) // 2
    assert counts["rate_44100"] == 1 and counts["windows_cc-by-sa"] == 1
    assert np.argmax(np.abs(np.fft.rfft(wave))) == round(440 * nv.WIDTH / 16000)


def test_feature_extraction_resets_between_independent_clips(nv, tmp_path):
    from adaptive_s2s.causal_prosody import extract_causal_frames

    a, b = np.random.default_rng(3).normal(0, 0.08, (2, nv.WIDTH)).astype("float32")
    batch = [({"clip": "a"}, a), ({"clip": "b"}, b)]
    record = nv.write_block(tmp_path, 1, batch)
    wave, rate = sf.read(tmp_path / record["audio"], dtype="float32")
    assert rate == 16000 and len(wave) == nv.WIDTH * 2
    features = np.load(tmp_path / record["features"])
    reference = extract_causal_frames(wave[nv.WIDTH:])[0].astype(np.float16)
    np.testing.assert_array_equal(features[len(reference):], reference)
    assert record["windows"] == [batch[0][0], batch[1][0]]
