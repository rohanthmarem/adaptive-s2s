import io
import wave

import numpy as np
import pytest

from scripts.v6_coraa import catalog, pcm, pool


def manifest():
    return [
        {"file": "bpubdl04_segment9_non-neutral-male.wav", "label": "non-neutral-male", "wav_file": "c.wav"},
        {"file": "bfamcv01_segment12_neutral.wav", "label": "neutral", "wav_file": "b.wav"},
    ]


def test_source_identity_is_independent_of_label_and_obfuscated_test_filename():
    rows = catalog(["train/bfamcv01_segment2_non-neutral-female.wav"], ["test_ser/b.wav", "test_ser/c.wav"], manifest())
    assert [r.source for r in rows] == ["bfamcv01", "bfamcv01", "bpubdl04"]
    assert [r.active for r in rows] == [1, 0, 1]
    assert [r.member for r in rows] == ["train/bfamcv01_segment2_non-neutral-female.wav", "test_ser/b.wav", "test_ser/c.wav"]
    assert [r.test for r in rows] == [False, True, True]


def test_conflicting_labels_missing_waveforms_and_reused_segments_are_rejected():
    good = manifest()
    files = ["test_ser/b.wav", "test_ser/c.wav"]
    train = ["train/bfamcv01_segment2_non-neutral-female.wav"]
    with pytest.raises(ValueError):
        catalog(train, files, [good[0], {**good[1], "label": "non-neutral-male"}])
    with pytest.raises(ValueError):
        catalog(train, files[:-1], good)
    with pytest.raises(ValueError):
        catalog(train, files, good + good)
    with pytest.raises(ValueError):
        catalog(["train/bfamcv01_segment12_non-neutral-male.wav"], files, good)


def test_audio_clock_requires_real_mono_ticks():
    def clip(n, hz):
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setparams((1, 2, hz, n, "NONE", "not compressed"))
            w.writeframes(np.arange(n, dtype="<i2").tobytes())
        return buf.getvalue()

    samples = pcm(clip(2700, 16000))
    assert samples.shape == (2700,)
    assert samples[32] == 32 / 32768
    with pytest.raises(ValueError):
        pcm(clip(1279, 16000))
    with pytest.raises(ValueError):
        pcm(clip(4000, 8000))


def test_representation_ignores_padding():
    data = np.array([[[3, 1], [5, 5], [81, 91]], [[0, -2], [-1, 7], [2, 8]]], dtype=float)
    np.testing.assert_allclose(pool(data, [2, 1]), [[4, 3, 1, 2], [0, -2, 0, 0]])
    with pytest.raises(ValueError):
        pool(data, [0, 3])


def test_continuations_are_bound_to_the_paired_protocol_and_receipt(tmp_path):
    import json

    from scripts.v6_cache import continuation, digest

    d = tmp_path / "student"
    d.mkdir()
    protocol = tmp_path / "protocol.json"
    protocol.write_text(json.dumps({"continuation": {"runs": ["control", "student"]}}))
    (d / "continuation.json").write_text(json.dumps({"design": digest(protocol), "run": "student"}))
    for name in ("units.pt", "pretrained.pt", "pretraining.json"):
        (d / name).write_bytes(name.encode())
    receipt = {p.name: digest(p) for p in d.iterdir()}
    (d / "complete.json").write_text(json.dumps({"job": "done", "outputs": receipt}))
    assert continuation(d, protocol) == receipt["pretrained.pt"]
    (d / "pretrained.pt").write_bytes(b"other")
    with pytest.raises(ValueError, match="pretrained.pt"):
        continuation(d, protocol)
    (d / "continuation.json").write_text("{}")
    with pytest.raises(ValueError, match="Unverified"):
        continuation(d, protocol)
