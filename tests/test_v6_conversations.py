from pathlib import Path

import numpy as np


def test_pretraining_blocks_speakers_even_across_meetings(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v6_conversations import partition

    rows = [
        {"meeting": "a", "source": "ami", "split": "train", "speakers": {"A": "p"}},
        {"meeting": "b", "source": "ami_scenario", "split": "train", "speakers": {"B": "p"}},
        {"meeting": "c", "source": "ami", "split": "train", "speakers": {"A": "q"}},
        {"meeting": "d", "source": "sbc", "split": "validation", "speakers": ["0001"]},
        {"meeting": "e", "source": "sbc", "split": "train", "speakers": ["0001", "0002"]},
        {"meeting": "f", "source": "sbc", "split": "train", "speakers": ["0003"]},
    ]
    pairs = [{"meeting": "a", "corpus": "ami", "speaker": "p", "split": "test"}]
    allowed, excluded = partition(rows, pairs)
    assert [r["meeting"] for r in allowed] == ["c", "f"]
    assert excluded == {"a": "meeting", "b": "speaker", "d": "meeting", "e": "speaker"}


def test_pretraining_quantization_is_symmetric(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v6_ssl_cache import quantize

    x = np.linspace(-4, 4, 1000)
    out = quantize(x)
    assert out.dtype == np.int8
    np.testing.assert_allclose(out / 31.75, x, atol=0.016)
    np.testing.assert_array_equal(quantize(np.array([-9, 9])), [-127, 127])


def test_pack_rejects_missing_and_partial_recordings_before_training(monkeypatch, tmp_path):
    import json

    import pytest
    import soundfile as sf

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_ssl_cache as cache

    audio = tmp_path / "speech.wav"
    sf.write(audio, np.zeros(cache.WIDTH), 16000)
    monkeypatch.setattr(cache, "sources", lambda expanded=False: [
        (audio, "ami", None, None), (tmp_path / "missing.wav", "sbc", None, None)])
    dest = tmp_path / "ami"
    with pytest.raises(ValueError, match="Incomplete"):
        cache.pack(tmp_path, complete=True)
    with pytest.raises(ValueError, match="requested"):
        cache.pack(tmp_path, include=["other"])
    (tmp_path / "records").mkdir()
    np.savez(tmp_path / "records/speech.npz", x=np.zeros((1, 64, 4, 42), np.int8), mid=np.zeros((1, 64, 96), np.int8),
             speech=np.zeros((1, 64, 96), np.int8), final=np.zeros((1, 768), np.float16), seconds=5.12,
             version=cache.record_version("ami"), source="ami", audio_sha=cache.digest(audio), e2v_sha=cache.WEIGHTS,
             wavlm_revision=cache.REVISION)
    cache.pack(tmp_path, include=["ami"], destination=dest, complete=True)
    assert json.loads((dest / "ssl.json").read_text())["seconds"] == {"ami": 5.12}
    sf.write(audio, np.zeros(cache.WIDTH * 2), 16000)
    with pytest.raises(ValueError, match="partial"):
        cache.pack(tmp_path, include=["ami"], destination=dest, complete=True)


def test_separate_extended_interviews_do_not_change_original_mix(monkeypatch, tmp_path):
    import hashlib
    import json

    import pytest

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_interviews as interviews
    import v6_ssl_cache as cache

    monkeypatch.setattr(cache, "inventory", lambda: ([], {}))
    monkeypatch.setattr(cache, "BASE", tmp_path)
    root = tmp_path / "coraal"
    root.mkdir()
    index = root / "manifest.json"
    index.write_text('{"archives":[]}')
    (root / "ATL.flac").write_bytes(b"abc")
    row = {"path": "ATL.flac", "samples": 16000, "sha256": hashlib.sha256(b"abc").hexdigest()}
    (root / "ATL_audio_part01_2020.05.json").write_text(json.dumps({"items": [row]}))
    interviews.prepare(root, 0.0002, expanded=True)
    assert index.read_text() == '{"archives":[]}'
    assert not list(cache.sources())
    assert [row[0].name for row in cache.sources(expanded=True)] == ["ATL.flac"]
    (root / "ATL.flac").write_bytes(b"other")
    with pytest.raises(ValueError):
        interviews.prepare(root, 0.0002, expanded=True)
    assert len(list(interviews.parts(False))) == 30
    assert len(list(interviews.parts(True))) == 54
    assert list(interviews.parts(True))[:30] == list(interviews.parts(False))
