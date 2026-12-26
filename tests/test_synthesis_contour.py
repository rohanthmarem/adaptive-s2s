import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Barrier, Event
from types import SimpleNamespace

import numpy as np
import pytest
import soxr

from adaptive_s2s.causal_prosody import SpanCue, StyleDirective, style_directive_from_cues
from adaptive_s2s.tts import KokoroTTS
from inkling_duplex.engine import synthesize_with_style
from inkling_duplex.speech import KokoroOnnxVoice, OUTPUT_RATE
from inkling_duplex.synthesis_contour import PITCH_INPUT, opening_semitones

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_synthesis_contour import add_contour, build
from test_synthesis_cpu import empty_model


def directive(hesitant=False, urgent=False, evidence="good"):
    cue = SpanCue(
        1, 4, "flat", "usual", "stable", evidence, ranking_active=True,
        hesitation_likely=hesitant, urgency_likely=urgent,
    )
    return style_directive_from_cues([cue])


def test_only_known_delivery_requests_with_good_evidence_change_pitch():
    gentle = directive(hesitant=True)
    direct = directive(urgent=True)
    assert gentle.speed < 1 < direct.speed
    for speed in (0.85, 1.0, 1.15):
        assert opening_semitones(replace(gentle, speed=speed)) == -1
        assert opening_semitones(replace(direct, speed=speed)) == 1
    for style in (
        None, directive(), directive(True, True), StyleDirective(speed=1.06, tone="happy"),
        StyleDirective(speed=0.94, clarify_hint=True), SimpleNamespace(speed=1.0),
        replace(gentle, clarify_hint=False), replace(direct, clarify_hint=True),
        replace(direct, instruct=direct.instruct + " loudly"),
        *(replace(gentle, evidence=k) for k in ("overlap", "missing", "noisy", "")),
    ):
        assert opening_semitones(style) == 0


def toy_graph(tmp_path):
    model = empty_model(tmp_path)
    graph = model.graph
    features = graph.input.add(name="predicted_pitch").type.tensor_type
    features.elem_type = 1
    features.shape.dim.add(dim_value=1)
    features.shape.dim.add(dim_param="frames")
    graph.initializer.add(name="one", dims=[1], data_type=7, int64_data=[1])
    graph.node.add(
        name="/decoder/decoder/Unsqueeze", op_type="Unsqueeze", input=["predicted_pitch", "one"], output=["curve"],
    )
    for name in ("F0_conv/Conv", "generator/f0_upsamp/Resize"):
        out = name.split("/")[0]
        graph.node.add(name="/decoder/decoder/" + name, op_type="Identity", input=["curve"], output=[out])
        result = graph.output.add(name=out).type.tensor_type
        result.elem_type = 1
        result.shape.dim.add(dim_value=1)
        result.shape.dim.add(dim_value=1)
        result.shape.dim.add(dim_param="frames")
    return model


def test_contour_reaches_both_branches_and_preserves_unvoiced_frames_and_endings(tmp_path):
    import onnxruntime as ort

    model = toy_graph(tmp_path)
    add_contour(model.graph)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    for frames in (1, 2, 7, 53, 198, 255, 401, 830):
        original = np.linspace(151, 233, frames, dtype=np.float32).reshape(1, -1)
        original[:, 1::5] = 8
        original[:, 3::7] = -1
        for steps in (0, -1, 1):
            inputs = {"predicted_pitch": original, PITCH_INPUT: np.array([steps], dtype=np.float32)}
            decoder, source = session.run(None, inputs)
            np.testing.assert_array_equal(source, decoder)
            changed = source[:, 0, :]
            if not steps:
                assert original.tobytes() == changed.tobytes()
                continue
            np.testing.assert_array_equal(changed[original <= 55], original[original <= 55])
            mask = original[0] > 55
            offsets = 12 * np.log2(changed[0, mask] / original[0, mask])
            assert np.abs(offsets).max() <= 1.00001
            assert np.all(np.diff(steps * offsets) <= 0.00001)
            if frames >= 7:
                assert offsets[0] == pytest.approx(steps, abs=0.00001)
                np.testing.assert_array_equal(changed[:, -frames // 4:], original[:, -frames // 4:])


def test_changed_or_double_instrumented_graph_is_rejected(tmp_path):
    graph = toy_graph(tmp_path).graph
    graph.node[-1].input[0] = "other_curve"
    with pytest.raises(ValueError):
        add_contour(graph)
    graph.node[-1].input[0] = "curve"
    add_contour(graph)
    with pytest.raises(ValueError):
        add_contour(graph)


def test_build_preserves_existing_bundles_and_rejects_unknown_sources(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    with pytest.raises(ValueError, match="new output directory"):
        build(tmp_path, tmp_path, None)
    with pytest.raises(ValueError, match="verified bundle"):
        build(tmp_path, tmp_path / "other", None)
    assert manifest.read_text() == "{}" and not (tmp_path / "other").exists()


def test_misconfigured_contour_bundle_cannot_silently_select_speed_only(tmp_path, monkeypatch):
    monkeypatch.setenv("INKLING_KOKORO_CPU", str(tmp_path))
    assert type(KokoroOnnxVoice().tts) is KokoroTTS
    (tmp_path / "contour.json").write_text(json.dumps({"input": PITCH_INPUT}))
    assert type(KokoroOnnxVoice(model_path="other.onnx").tts) is KokoroTTS
    monkeypatch.setattr(KokoroTTS, "_create_model", lambda tts: SimpleNamespace(sess=SimpleNamespace(get_inputs=list)))
    with pytest.raises(RuntimeError, match="build_synthesis_contour"):
        KokoroOnnxVoice(cpu_threads=1).warm()


def test_opt_in_uses_real_style_contract_and_is_scoped_per_render(tmp_path, monkeypatch):
    calls = []
    barrier = Barrier(2)

    class Session:
        def get_inputs(self):
            return [SimpleNamespace(name=PITCH_INPUT, type="tensor(float)", shape=[1])]

        def run(self, outputs, feed, run_options=None):
            assert run_options == "original"
            calls.append((feed["name"], feed[PITCH_INPUT].item(), feed["speed"]))
            if feed["name"].startswith("Simultaneous"):
                barrier.wait(timeout=3)
            if feed["name"] == "Failed.":
                raise ValueError("failed utterance")
            return np.ones(64, np.float32), OUTPUT_RATE

    def create_model(tts):
        result = SimpleNamespace(sess=Session())

        def create(text, voice, speed, lang):
            assert voice == "af_heart" and lang == "en-us"
            feed = {"name": text, "speed": speed, "tokens": np.zeros((1, 22), np.int64)}
            return result.sess.run(None, feed, "original")

        result.create = create
        return result

    monkeypatch.setattr(KokoroTTS, "_create_model", create_model)
    monkeypatch.setenv("INKLING_KOKORO_CPU", str(tmp_path))
    (tmp_path / "contour.json").write_text(json.dumps({"input": PITCH_INPUT}))
    voice = KokoroOnnxVoice(cpu_threads=1)
    gentle = replace(directive(True), speed=1.0)
    direct = replace(directive(urgent=True), speed=1.0)
    with ThreadPoolExecutor(max_workers=2) as pool:
        one = pool.submit(synthesize_with_style, voice, "Simultaneous one.", gentle)
        two = pool.submit(synthesize_with_style, voice, "Simultaneous two.", direct)
        assert one.result().size == two.result().size == 64
    assert sorted(calls) == [("Simultaneous one.", -1, 1.0), ("Simultaneous two.", 1, 1.0)]
    with pytest.raises(ValueError, match="failed utterance"):
        voice.synthesize("Failed.", direct)
    voice.synthesize("Next.")
    assert calls[-1] == ("Next.", 0, 1.0)
    voice.synthesize("One sentence. Then another.", directive(True))
    assert calls[-2:] == [
        ("One sentence.", -1, voice.tts.engine_speed(0.94)),
        ("Then another.", -1, voice.tts.engine_speed(0.94)),
    ]


def test_short_windows_fade_in_and_overrange_active_audio_is_scaled_without_clipping(tmp_path, monkeypatch):
    controls = []
    original = np.array([0.42, -0.37, 0.01, -1.12, 1.06], dtype=np.float32)
    requested = original

    class Session:
        def get_inputs(self):
            return [SimpleNamespace(name=PITCH_INPUT, type="tensor(float)", shape=[1])]

        def run(self, outputs, feed, options):
            controls.append(feed[PITCH_INPUT].item())
            return [requested.copy()]

    def create_model(tts):
        model = SimpleNamespace(sess=Session())

        def create(text, **kwargs):
            feed = {"tokens": np.zeros((1, int(text) + 2), np.int64)}
            pcm, = model.sess.run(None, feed)
            assert PITCH_INPUT not in feed
            return pcm, OUTPUT_RATE

        model.create = create
        return model

    monkeypatch.setattr(KokoroTTS, "_create_model", create_model)
    (tmp_path / "contour.json").write_text(json.dumps({"input": PITCH_INPUT}))
    voice = KokoroOnnxVoice(cpu_bundle=tmp_path, cpu_threads=1)
    gentle = directive(True)
    direct = directive(urgent=True)
    for n, style in ((7, direct), (10, gentle), (24, None)):
        np.testing.assert_array_equal(voice.synthesize(str(n), style), original)
    for n, style in ((15, gentle), (20, direct), (44, gentle)):
        actual = voice.synthesize(str(n), style)
        np.testing.assert_allclose(actual, original * (actual[0] / original[0]), rtol=2e-7)
        assert np.abs(actual).max() < 1
    requested = original * np.float32(0.5)
    np.testing.assert_array_equal(voice.synthesize("42", direct), requested)
    assert controls == [0, 0, 0, -0.5, 1, -1, 1]
    n = np.arange(2400)
    requested = (1.12 * np.hanning(len(n)) * np.sin(0.5 * np.pi * n + 0.25 * np.pi)).astype(np.float32)
    assert np.abs(requested).max() < 0.8
    np.testing.assert_array_equal(voice.synthesize("32"), requested)
    corrected = voice.synthesize("32", gentle)
    peak = np.abs(soxr.resample(corrected, OUTPUT_RATE, 16 * OUTPUT_RATE, quality="VHQ")).max()
    assert 0.975 <= peak < 1
    gain = corrected[np.argmax(requested)] / np.max(requested)
    np.testing.assert_allclose(corrected, gain * requested, atol=1e-7)


@pytest.mark.slow
def test_local_contour_synthesis_preserves_neutral_and_changes_both_renderings(monkeypatch):
    bundle = os.environ.get("SYNTHESIS_CONTOUR_TEST_BUNDLE")
    if not bundle:
        pytest.skip("Select a built contour bundle for local waveform checks")
    voice = KokoroOnnxVoice(cpu_bundle=bundle, cpu_threads=1)
    text = "I can check that for you."
    neutral = voice.synthesize(text)
    gentle = voice.synthesize(text, replace(directive(True), speed=1.0))
    direct = voice.synthesize(text, replace(directive(urgent=True), speed=1.0))
    assert len({a.tobytes() for a in (neutral, gentle, direct)}) == 3
    for style in (None, directive(True, True), directive(True, evidence="overlap")):
        assert voice.synthesize(text, style).tobytes() == neutral.tobytes()
    entered, resume = Event(), Event()
    session = voice.tts._load().sess.session
    run = session.run

    def held_run(*args, **kwargs):
        entered.set()
        assert resume.wait(timeout=5)
        return run(*args, **kwargs)

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=1) as pool:
        patch.setattr(session, "run", held_run)
        pending = pool.submit(voice.synthesize, text, directive(True))
        assert entered.wait(timeout=5)
        voice.cancel()
        resume.set()
        assert pending.result(timeout=5).size == 0
    np.testing.assert_array_equal(voice.synthesize(text), neutral)
