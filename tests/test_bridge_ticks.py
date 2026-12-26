import numpy as np
import pytest
import torch

from adaptive_s2s.affect_runtime import AffectRuntime
from adaptive_s2s.audio_hnet import UniformTickChunker
from adaptive_s2s.causal_prosody import extract_causal_frames
from adaptive_s2s.delivery_model import SAMPLES
from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect


def stream():
    cfg = EncoderConfig(width=32, layers=2, dropout=0)
    with torch.random.fork_rng():
        torch.manual_seed(9)
        return AffectRuntime(StreamingAffect(cfg).eval()).stream()


def test_current_stream_exports_exact_v6_ticks_without_an_extra_encoder_pass(monkeypatch):
    saved = stream()
    wave = np.random.default_rng(123).normal(0, .1, 11 * SAMPLES + 440).astype("f")
    saved.push(wave[: 3 * SAMPLES])
    prefix = saved.bridge_ticks()
    saved.complete(wave)
    frames, aux, _ = extract_causal_frames(wave[: 11 * SAMPLES])
    with torch.inference_mode():
        expected = saved.runtime.model.encode(torch.from_numpy(frames)[None])[0][0]
    monkeypatch.setattr(saved.runtime.model, "encode", None)
    after = saved.bridge_ticks()
    assert saved.samples == SAMPLES * 11
    torch.testing.assert_close(after.hidden, expected, atol=2e-6, rtol=1e-5)
    for a, b in zip(prefix, after, strict=True):
        torch.testing.assert_close(a, b[:3])
    energy = np.sqrt((wave[: 11 * SAMPLES].reshape(11, -1) ** 2).mean(1) + 1e-8)
    np.testing.assert_allclose(after.energy, energy, atol=1e-7)
    np.testing.assert_allclose(after.quality, frames[:, -1].reshape(11, 4).mean(1), atol=1e-7)
    voiced, confidence = saved.voice_frames()
    np.testing.assert_array_equal(voiced, aux["f0"] > 0)
    np.testing.assert_allclose(confidence, aux["evidence"], atol=1e-6)
    chunks = UniformTickChunker(32)(after.hidden[None], energy=after.energy[None], snr=after.quality[None])
    assert chunks.chunk_spans[0] == [(0, 4), (4, 8), (8, 11)]
    np.testing.assert_allclose(chunks.embeddings[0, :, -4:-2], [[.32, .32], [.64, .32], [.88, .24]], atol=1e-6)


def test_empty_turn_and_audio_revision_never_retain_old_voice_or_quality():
    saved = stream()
    with pytest.raises(ValueError, match="complete"):
        saved.bridge_ticks()
    saved.push(np.full(SAMPLES, .6, dtype=np.float32))
    new = saved.complete(np.zeros(SAMPLES * 2, dtype=np.float32))
    assert new is not saved
    ticks = new.bridge_ticks()
    assert len(ticks.hidden) == 2
    assert np.allclose(ticks.energy, 1e-4)
    assert not new.voice_frames()[0].any()
    assert len(saved.bridge_ticks().energy) == 1
