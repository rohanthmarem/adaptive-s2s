import io
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from adaptive_s2s.affect_runtime import AffectRuntime
from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
from scripts import v6_map_audio as audio


def record(samples=18000):
    signal = np.random.default_rng(6).normal(0.0, 0.03, samples)
    stream = io.BytesIO()
    sf.write(stream, signal, 20000, format="WAV")
    return stream.getvalue()


def test_frame_and_tick_extraction_matches_independent_endpoint_stream():
    torch.set_num_threads(1)
    waves = [audio.decode(record(k)) for k in (2500, 22001, 5107)]
    batch = audio.acoustics(waves)
    runtime = AffectRuntime(
        StreamingAffect(EncoderConfig(width=32, layers=2, dropout=0)).eval()
    )
    actual = audio.encode(runtime.model, batch, 32)
    assert batch["length"].tolist() == [1, 13, 3]
    start = 0
    summaries = audio.pool(actual, batch["length"])
    for i, wave in enumerate(waves):
        expected = runtime.stream().complete(wave).bridge_ticks()
        end = start + len(expected.hidden)
        np.testing.assert_allclose(actual[start:end], expected.hidden, atol=3e-6)
        np.testing.assert_allclose(
            batch["quality"][start:end], expected.quality, atol=1e-6
        )
        np.testing.assert_allclose(
            batch["energy"][start:end], expected.energy, atol=1e-6
        )
        h = expected.hidden.numpy()
        expected_vec = np.concatenate(
            [h.mean(0), h.std(0), h[:4].mean(0), h[-4:].mean(0)]
        )
        np.testing.assert_allclose(summaries[i], expected_vec, atol=3e-6)
        start = end


def test_invalid_audio_never_turns_into_a_padding_example():
    with pytest.raises(ValueError):
        audio.decode(record(800))
    with pytest.raises(ValueError):
        audio.pool(np.zeros((5, 10)), np.array([0, 5]))
    with pytest.raises(ValueError):
        audio.pool(np.zeros((5, 10)), np.array([3, 3]))


def test_unsigned_or_leaky_input_is_rejected(tmp_path):
    data = {"id": "x", "path": str(tmp_path / "a.wav"), "sha256": "bad"}
    (tmp_path / "a.wav").write_bytes(record())
    with pytest.raises(ValueError, match="Fingerprint"):
        audio.wave(data)
    data["sha256"] = audio.checksum(Path(data["path"]))
    with pytest.raises(ValueError, match="opaque"):
        audio.wave({**data, "target": 1})


def test_frozen_cache_requires_matching_audio_model_and_id_order(tmp_path):
    ids = ["one", "two"]
    rows = audio.acoustics([audio.decode(record(k)) for k in (3800, 9000)])
    stamp = {"manifest": "source", "encoder": "head"}
    path = tmp_path / "frames.npz"
    audio.save_block(path, rows, ids, stamp)
    assert audio.load_block(path, ids, stamp)["length"].tolist() == [2, 5]
    for damaged in ({"encoder": "wrong"}, {"manifest": "other"}):
        with pytest.raises(ValueError):
            audio.load_block(path, ids, stamp | damaged)
    with pytest.raises(ValueError):
        audio.load_block(path, ids[::-1], stamp)
