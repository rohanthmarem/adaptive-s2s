import numpy as np
import pytest
import torch

from adaptive_s2s.acoustic_tokens import AcousticUnits
from adaptive_s2s.affect_runtime import AffectRuntime
from adaptive_s2s.causal_prosody import extract_causal_frames
from adaptive_s2s.delivery_model import SAMPLES
from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
from inkling_duplex.engine import Settings


def runtime():
    with torch.random.fork_rng():
        torch.manual_seed(71)
        encoder = StreamingAffect(EncoderConfig(width=32, layers=2, pool_width=24))
        units = AcousticUnits(torch.eye(32), torch.zeros(32), lag=2)
        return AffectRuntime(
            encoder, {"temperature": 1.5, "listener_weight": 0.3}, units=units
        )


def make_audio():
    t = np.arange(119 * SAMPLES) / 16000
    base = np.where(t < 4.3, 122.0, 225.0)
    sound = 0.15 * np.sin(
        2 * np.pi * np.cumsum(base * (1 + 0.02 * np.sin(t * 11))) / 16000
    )
    return (sound + np.random.default_rng(130).normal(0, 0.01, len(t))).astype(
        np.float32
    )


@pytest.mark.parametrize("chunk", [1, 31, 48, 65, 119])
@torch.inference_mode()
def test_live_carries_acoustics_only_resets_tone_and_keeps_planning(chunk):
    model = runtime()
    audio = make_audio()
    settings = Settings(affect_encoder="test", segmented_affect=True)
    segmented = settings.affect_stream(model)
    regular = model.stream()
    for i in range(0, len(audio), chunk * SAMPLES):
        block = audio[i : i + chunk * SAMPLES]
        segmented.push(block)
        regular.push(block)
    for current, reference in zip(
        segmented.bridge_ticks(), regular.bridge_ticks(), strict=True
    ):
        torch.testing.assert_close(current, reference, atol=2e-5, rtol=1e-5)
    for x, y in zip(segmented.voice_frames(), regular.voice_frames(), strict=True):
        np.testing.assert_allclose(x, y, atol=1e-5)
    assert segmented.samples == regular.samples
    frames = extract_causal_frames(audio)[0]
    windowed = torch.cat(
        [
            model.model.encode(batch)[0]
            for batch in torch.from_numpy(frames)[None].split(48 * 4, 1)
        ],
        dim=1,
    )
    for cut in (1, 47, 48, 49, 96, 119):
        expected = model.predict(windowed[:, :cut])["probs"]
        assert segmented.predict(cut)["probs"] == pytest.approx(expected, abs=2e-5)
    assert segmented.predict(119)["probs"] != pytest.approx(
        regular.predict(119)["probs"], abs=1e-6
    )
    assert segmented.predict(300) == segmented.predict(119)
    before = segmented.align([("word", 3.82, 4.00), ("word", 7.33, 7.8)])
    after = regular.align([("word", 3.82, 4.00), ("word", 7.33, 7.8)])
    assert len(before["tokens"]) == len(after["tokens"])
    assert [a["word_index"] for a in before["tokens"]] == [
        a["word_index"] for a in after["tokens"]
    ]


def test_complete_rebuilds_clipped_audio_and_rejects_partial_input_atomically():
    model = runtime()
    settings = Settings(affect_encoder="test", segmented_affect=True)
    s = settings.affect_stream(model)
    assert s.predict(3) is None
    pcm = make_audio()
    with pytest.raises(ValueError):
        s.push(pcm[:-1])
    assert s.samples == 0
    s.push(pcm[: 50 * SAMPLES])
    s.complete(pcm)
    reset = s.complete(pcm[SAMPLES:])
    fresh = settings.affect_stream(model).complete(pcm[SAMPLES:])
    assert isinstance(reset, type(s)) and reset is not s
    assert reset.predict(111)["probs"] == pytest.approx(
        fresh.predict(111)["probs"], abs=1e-5
    )


def test_modes_require_an_encoder_and_are_mutually_exclusive():
    with pytest.raises(ValueError):
        Settings(segmented_affect=True)
    with pytest.raises(ValueError):
        Settings(affect_encoder="test", local_affect=True, segmented_affect=True)
    with pytest.raises(TypeError):
        Settings(affect_encoder="test", segmented_affect="false")


def test_each_frame_and_waveform_stem_run_once_and_the_encoder_branches_only_after_48(
    monkeypatch,
):
    from adaptive_s2s import affect_runtime, segmented_tone

    original = affect_runtime.extract_causal_frames
    counts = {"frames": 0, "encoder": 0, "stem": 0}
    model = runtime()
    old_encode = model.model.encode

    def extract(audio, state):
        counts["frames"] += len(audio) // SAMPLES
        return original(audio, state)

    def stem(audio, tail):
        counts["stem"] += audio.size(1) // SAMPLES
        return audio.new_empty((1, audio.size(1) // SAMPLES * 4, 0)), tail

    def encode(x, state=None):
        counts["encoder"] += x.size(1) // 4
        return old_encode(x, state)

    monkeypatch.setattr(model.model, "encode", encode)
    monkeypatch.setattr(model, "stem", stem)
    monkeypatch.setattr(affect_runtime, "extract_causal_frames", extract)
    monkeypatch.setattr(segmented_tone, "extract_causal_frames", extract)
    s = Settings(affect_encoder="test", segmented_affect=True).affect_stream(model)
    pcm = make_audio()
    s.push(pcm[: 50 * SAMPLES])
    s.push(pcm[50 * SAMPLES :])
    assert counts == {"frames": 119, "encoder": 119 + 119 - 48, "stem": 119}


@pytest.mark.parametrize("chunk", [1, 37, 119])
@torch.inference_mode()
def test_recent_readout_never_looks_ahead_or_changes_the_continuous_encoder(chunk):
    model = runtime()
    settings = Settings(affect_encoder="test", recent_affect=True)
    assert settings.needs_affect_stream
    pcm = make_audio()
    s = settings.affect_stream(model)
    assert s.predict(12) is None
    for i in range(0, len(pcm), chunk * SAMPLES):
        s.push(pcm[i : i + chunk * SAMPLES])
    ref = model.stream().complete(pcm)
    h = ref.bridge_ticks()[0]
    for a, b in zip(s.bridge_ticks(), ref.bridge_ticks(), strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=2e-5)
    assert s.predict(0) is None
    for tick in [1, 15, 16, 17, 36, 37, 38, 48, 118, 119, 150]:
        end = min(tick, len(h))
        expected = model.predict(h[None, max(0, end - 16) : end])
        assert s.predict(tick)["probs"] == pytest.approx(expected["probs"], abs=2e-5)
    with pytest.raises(ValueError):
        settings.affect_stream(model).push(pcm[1:])
    rebuilt = s.complete(pcm[SAMPLES:])
    assert type(rebuilt) is type(s)
    assert rebuilt.samples == len(pcm) - SAMPLES


def test_readout_modes_are_exclusive_and_explicit():
    assert not Settings(affect_encoder="foo").needs_affect_stream
    for extra in ({"local_affect": True}, {"segmented_affect": True}):
        with pytest.raises(ValueError):
            Settings(affect_encoder="foo", recent_affect=True, **extra)
    with pytest.raises(ValueError):
        Settings(recent_affect=True)
    with pytest.raises(TypeError):
        Settings(affect_encoder="foo", recent_affect="yes")
