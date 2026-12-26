import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
import soxr

from adaptive_s2s.causal_prosody import StyleDirective
from adaptive_s2s.tts import KokoroTTS
from inkling_duplex import synthesis_contour as contour
from inkling_duplex.speech import KokoroOnnxVoice, OUTPUT_RATE

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def intersample_peak():
    n = np.arange(2400)
    return (1.16 * np.hanning(len(n)) * np.sin(0.5 * np.pi * n + 0.25 * np.pi)).astype(np.float32)


def test_final_level_control_only_reduces_excess_peaks_with_one_scalar():
    loud = intersample_peak()
    assert np.abs(loud).max() < 0.9
    for samples in (loud, np.array([1.2, -1.5, 0.01, 0, -0.75], dtype=np.float32)):
        original = samples.copy()
        limited = contour.protect_output(samples)
        assert limited.dtype == samples.dtype
        np.testing.assert_array_equal(samples, original)
        oversampled = soxr.resample(limited, OUTPUT_RATE, OUTPUT_RATE * 16, quality="VHQ")
        assert max(np.abs(limited).max(), np.abs(oversampled).max()) < 1
        idx = np.argmax(np.abs(samples))
        gain = limited[idx] / samples[idx]
        assert 0 < gain < 1
        np.testing.assert_allclose(limited, original * gain, atol=1e-7)
    for samples in (loud * 0.5, np.zeros(0, np.float32), np.zeros(800, np.float32)):
        assert contour.protect_output(samples) is samples
    for invalid in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="finite"):
            contour.protect_output(np.array([0.0, invalid, -0.1], dtype=np.float32))


def test_audit_detects_lost_samples_clipping_and_different_gains():
    from check_synthesis_levels import audit

    signal = intersample_peak()
    adjusted = signal * np.float32(0.8)
    result = audit(signal, adjusted)
    assert result["sample_before"] < 1 < result["peak16_before"]
    assert result["peak16_after"] < 1 and result["changed"]
    for faulty in (
        signal[1:], np.clip(signal, -0.7, 0.7), signal * 1.1,
        np.concatenate((adjusted[:1200], signal[1200:])),
    ):
        with pytest.raises(ValueError):
            audit(signal, faulty)


def test_full_sentence_gain_survives_an_intersample_peak_across_processing_windows():
    loud = intersample_peak()
    samples = np.zeros(OUTPUT_RATE * 3 + 1, dtype=np.float32)
    samples[OUTPUT_RATE - 1200:OUTPUT_RATE + 1200] = loud
    samples[-1001:] = loud[:1001] * 0.7
    full = soxr.resample(samples, OUTPUT_RATE, OUTPUT_RATE * contour.OUTPUT_OVERSAMPLE)
    gain = contour.PEAK_LIMIT / np.abs(full).max()
    np.testing.assert_array_equal(contour.protect_output(samples), samples * gain)


def test_final_gain_keeps_the_margin_on_already_protected_audio():
    pulse = intersample_peak()
    full = soxr.resample(pulse, OUTPUT_RATE, OUTPUT_RATE * contour.OUTPUT_OVERSAMPLE)
    peak = np.abs(full).max()
    safe = pulse * (0.985 / peak)
    assert contour.protect_output(safe) is safe
    at_risk = pulse * (0.995 / peak)
    protected = contour.protect_output(at_risk)
    assert np.abs(protected).max() < np.abs(at_risk).max()
    assert contour.protect_output(protected) is protected


def test_fresh_level_check_reserves_new_words_and_eight_additional_voices():
    from benchmark_synthesis_contour import SPEAKERS, TEXTS
    from check_synthesis_levels import fresh_plan
    from synthesis_study import RETURNING, SENTENCES, UNSEEN

    seen = set(UNSEEN + RETURNING).union(*SPEAKERS.values())
    previous = set(SENTENCES).union(*TEXTS.values())
    records = list(fresh_plan())
    assert len({(r["key"], r["arm"]) for r in records}) == len(records) == 150
    assert not {r["text"] for r in records} & previous
    assert len({r["voice"] for r in records} - seen) == 8
    for key in {r["key"] for r in records}:
        assert {r["arm"] for r in records if r["key"] == key} == {
            "fixed", "speed_h", "speed_u", "both_h", "both_u",
        }


@pytest.fixture
def backend(monkeypatch, tmp_path):
    calls = []
    loud = intersample_peak()
    quiet = 0.2 * loud

    class Session:
        def get_inputs(self):
            return [SimpleNamespace(name=contour.PITCH_INPUT, type="tensor(float)", shape=[1])]

        def run(self, outputs, feed, run_options):
            calls.append((feed[contour.PITCH_INPUT].item(), feed["speed"]))
            return [quiet.copy()]

    def fake_model(tts):
        model = SimpleNamespace(sess=Session())

        def create(text, voice, speed, lang):
            n = 5 if text == "OK." else 48
            feed = {"tokens": np.zeros((1, n + 2)), "speed": speed}
            pcm, = model.sess.run(None, feed)
            if text == "OK.":
                pcm = loud.copy()
            return pcm, OUTPUT_RATE

        model.create = create
        return model

    monkeypatch.setattr(KokoroTTS, "_create_model", fake_model)
    monkeypatch.delenv("INKLING_KOKORO_PITCH", raising=False)
    monkeypatch.delenv("INKLING_KOKORO_SAFE_LEVEL", raising=False)
    (tmp_path / "contour.json").write_text(json.dumps({"input": contour.PITCH_INPUT}))

    def create():
        return KokoroOnnxVoice(cpu_bundle=tmp_path, cpu_threads=1)

    return create, calls


def test_level_gate_follows_trim_and_join_and_can_run_without_pitch(backend, monkeypatch):
    create, calls = backend
    text = "OK. I can check the details."
    style = StyleDirective(speed=1.06, instruct="steady, concise, direct", clarify_hint=False, evidence="good")
    plain = create()
    requested = plain.tts.engine_speed(1.06)
    original = plain.synthesize(text, style)
    assert calls == [(0, requested), (1, requested)]
    np.testing.assert_array_equal(original[:2400], intersample_peak())
    monkeypatch.setenv("INKLING_KOKORO_SAFE_LEVEL", "1")
    changed = create().synthesize(text, style)
    assert calls[-2:] == [(0, requested), (1, requested)]
    assert np.abs(changed).max() < np.abs(original).max()
    np.testing.assert_array_equal(changed, contour.protect_output(original))
    monkeypatch.setenv("INKLING_KOKORO_PITCH", "0")
    np.testing.assert_array_equal(create().synthesize(text, style), changed)
    assert calls[-2:] == [(0, requested), (0, requested)]
    monkeypatch.setenv("INKLING_KOKORO_SAFE_LEVEL", "0")
    np.testing.assert_array_equal(create().synthesize(text, style), original)
    assert calls[-2:] == [(0, requested), (0, requested)]
    np.testing.assert_array_equal(plain.synthesize(text, style), original)
    assert calls[-2:] == [(0, requested), (1, requested)]


@pytest.mark.parametrize("flag", ["INKLING_KOKORO_SAFE_LEVEL", "INKLING_KOKORO_PITCH"])
def test_unknown_switch_values_are_rejected(flag, backend, monkeypatch):
    create, _ = backend
    monkeypatch.setenv(flag, "maybe")
    with pytest.raises(ValueError, match=flag):
        create()


def test_cancellation_during_final_gain_cannot_publish_stale_audio(backend, monkeypatch):
    create, _ = backend
    monkeypatch.setenv("INKLING_KOKORO_SAFE_LEVEL", "1")
    voice = create()
    entered, resume = Event(), Event()
    protect = contour.protect_output

    def paused(samples):
        entered.set()
        assert resume.wait(timeout=3)
        return protect(samples)

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=1) as pool:
        patch.setattr(contour, "protect_output", paused)
        result = pool.submit(voice.synthesize, "OK.")
        assert entered.wait(timeout=3)
        voice.cancel()
        resume.set()
        assert result.result(timeout=3).size == 0
    np.testing.assert_array_equal(voice.synthesize("OK."), protect(intersample_peak()))


@pytest.mark.slow
def test_native_level_only_protects_real_speed_variants_without_pitch(monkeypatch):
    bundle = os.environ.get("SYNTHESIS_CONTOUR_TEST_BUNDLE")
    if not bundle:
        pytest.skip("Select a local contour bundle for waveform checks")
    monkeypatch.setenv("INKLING_KOKORO_PITCH", "0")
    monkeypatch.setenv("INKLING_KOKORO_SAFE_LEVEL", "1")
    voice = KokoroOnnxVoice(voice="bf_isabella", cpu_bundle=bundle, cpu_threads=1)
    text = "You can leave it open."
    lengths = []
    for speed, instruction, clarify in (
        (0.94, "gentle, unhurried, reassuring", True), (1.06, "steady, concise, direct", False),
    ):
        style = StyleDirective(speed=speed, instruct=instruction, clarify_hint=clarify, evidence="good")
        audio = voice.synthesize(text, style)
        np.testing.assert_array_equal(audio, voice.synthesize(text, StyleDirective(speed=speed)))
        peak = np.abs(soxr.resample(audio, OUTPUT_RATE, OUTPUT_RATE * 32, quality="VHQ")).max()
        assert 0.95 < peak < 1
        lengths.append(audio.size)
    assert lengths[0] > lengths[1]
