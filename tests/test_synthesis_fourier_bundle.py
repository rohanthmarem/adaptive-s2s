from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from adaptive_s2s.tts import _active_run
from adaptive_s2s.types import VoiceControls
from inkling_duplex import synthesis_fourier as runtime
from scripts.synthesis_fourier_bundle import __main__ as builder


def write(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(contents)
    return hashlib.sha256(contents).hexdigest()


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    source = tmp_path / "input"
    kwargs = dict(stages=source, candidate=source, accelerate=source / "control", voices=source / runtime.VOICES)
    for directory, files in ((source, runtime.SPLIT), (kwargs["accelerate"], runtime.ACCELERATE)):
        for name in files:
            digest = write(directory / name, f"{directory.name}/{name}".encode())
            monkeypatch.setitem(files, name, digest)
    monkeypatch.setattr(runtime, "VOICE_HASH", write(kwargs["voices"], b"approved voice"))
    return kwargs


@pytest.fixture
def manifest(tmp_path, inputs):
    return builder.build(tmp_path / "bundle", **inputs)


def alter(path, data=b"corrupt"):
    path.chmod(0o600)
    path.write_bytes(data)


def test_pins_match_executed_candidate_and_standalone_control():
    from scripts.synthesis_fast.bundle import CONTROL, ROOT, VOICE_HASH
    from scripts.synthesis_margin.plan import STAGE_HASHES

    report = json.loads((ROOT / "experiments/synthesis/fourier/held.json").read_text())
    variant = report["variant"]
    assert report["held_gates_passed"] and builder.THRESHOLDS == variant["thresholds"]
    assert runtime.SPLIT == {
        "utterance.onnx": STAGE_HASHES["utterance.onnx"], "vocoder.onnx": variant["graph"],
        "synthesis.dylib": variant["library"],
    }
    assert builder.SOURCE_VOCODER == STAGE_HASHES["vocoder.onnx"]
    assert builder.NORMALIZED_VOCODER == report["original"]["artifacts"]["margin/vocoder.onnx"]
    assert runtime.ACCELERATE == CONTROL and runtime.VOICE_HASH == VOICE_HASH
    assert all(report["versions"][name] == expected for name, expected in runtime.VERSIONS.items())


def test_builder_moves_without_absolute_paths_or_inputs(manifest, tmp_path, inputs):
    destination = tmp_path / "relocated bundle"
    manifest.parent.rename(destination)
    inputs["candidate"].rename(tmp_path / "retired")
    moved = destination / runtime.MANIFEST
    assert str(tmp_path) not in moved.read_text()
    runtime.verify_primary(moved, destination / runtime.VOICES)
    runtime.verify_accelerate(destination / "accelerate")
    with pytest.raises(FileExistsError):
        builder.build(destination, **inputs)


def test_builder_rejects_unpinned_bytes_without_publishing(tmp_path, inputs):
    destination = tmp_path / "installed"
    (inputs["candidate"] / "vocoder.onnx").write_bytes(b"different graph")
    with pytest.raises(runtime.BundleError, match="vocoder"):
        builder.build(destination, **inputs)
    assert not destination.exists()


@pytest.mark.parametrize("name", [runtime.MANIFEST, runtime.VOICES, *runtime.SPLIT])
def test_corrupt_active_assets_never_reach_any_native_loader(manifest, monkeypatch, name):
    alter(manifest.parent / name)
    monkeypatch.setattr(runtime, "_check_runtime", lambda: None)
    monkeypatch.setattr(runtime, "_session", lambda *a: pytest.fail("Unverified execution"))
    with pytest.raises(runtime.BundleError):
        runtime.FourierKokoroTTS(cpu_bundle=manifest).prepare()


def test_rewriting_manifest_cannot_authorize_new_hashes_or_paths(manifest, tmp_path):
    extra = write(tmp_path / "replacement", b"outside")
    data = json.loads(manifest.read_text())
    data["files"]["../replacement"] = extra
    data["version"] = 2
    alter(manifest, (json.dumps(data, indent=2, sort_keys=True) + "\n").encode())
    with pytest.raises(runtime.BundleError, match="fourier.json"):
        runtime.verify_primary(manifest, manifest.parent / runtime.VOICES)


def test_symlink_and_wrong_voice_are_rejected_even_when_the_manifest_is_valid(manifest, tmp_path):
    voices = manifest.parent / runtime.VOICES
    with pytest.raises(runtime.BundleError):
        runtime.verify_primary(manifest, manifest.parent / "vocoder.onnx")
    alternate = tmp_path / "other"
    voices.rename(alternate)
    voices.symlink_to(alternate)
    with pytest.raises(runtime.BundleError, match="regular"):
        runtime.verify_primary(manifest, voices)


def test_host_and_runtime_versions_are_required(monkeypatch):
    monkeypatch.setattr(runtime.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(runtime.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(runtime.platform, "mac_ver", lambda: ("15.0", (), "arm64"))
    monkeypatch.setattr(runtime, "version", runtime.VERSIONS.__getitem__)
    monkeypatch.delenv("S2S_FOURIER_PROFILE", raising=False)
    runtime._check_runtime()
    for name, answer in (("system", "Linux"), ("machine", "x86_64"), ("mac_ver", ("14.6", (), "arm64"))):
        with monkeypatch.context() as m:
            m.setattr(runtime.platform, name, lambda: answer)
            with pytest.raises(runtime.BundleError):
                runtime._check_runtime()
    monkeypatch.setattr(runtime, "version", lambda name: "unsupported")
    with pytest.raises(runtime.BundleError, match="requires"):
        runtime._check_runtime()


def test_explicit_manifest_no_global_thread_defaults(manifest):
    with pytest.raises(runtime.BundleError):
        runtime.FourierKokoroTTS(cpu_bundle=manifest.parent)
    with pytest.raises(ValueError):
        runtime.FourierKokoroTTS(model_path="another.onnx", cpu_bundle=manifest)
    with pytest.raises(ValueError):
        runtime.FourierKokoroTTS(cpu_bundle=manifest, cpu_threads=-1)
    assert runtime.FourierKokoroTTS(cpu_bundle=manifest, cpu_threads=128).cpu_threads == 4
    assert runtime.FourierKokoroTTS(cpu_bundle=manifest, cpu_threads=1).cpu_threads == 1
    assert 1 <= runtime.FourierKokoroTTS(cpu_bundle=manifest, cpu_threads=0).cpu_threads <= 4


def test_voice_requires_an_explicit_manifest_and_keeps_existing_precedence(manifest, tmp_path, monkeypatch):
    from adaptive_s2s.tts import KokoroTTS
    from inkling_duplex.speech import KokoroOnnxVoice
    from inkling_duplex.synthesis_contour import ContourKokoroTTS

    monkeypatch.delenv("INKLING_KOKORO_CPU", raising=False)
    default = KokoroOnnxVoice().tts
    assert type(default) is KokoroTTS and default.cpu_bundle is None
    explicit = KokoroOnnxVoice(cpu_bundle=manifest, cpu_threads=2).tts
    assert isinstance(explicit, runtime.FourierKokoroTTS)
    assert explicit.cpu_threads == 2 and explicit.backend is None
    assert type(KokoroOnnxVoice(cpu_bundle=manifest.parent).tts) is KokoroTTS
    monkeypatch.setenv("INKLING_KOKORO_CPU", str(manifest))
    assert isinstance(KokoroOnnxVoice().tts, runtime.FourierKokoroTTS)
    other = tmp_path / "model.onnx"
    chosen = KokoroOnnxVoice(model_path=other).tts
    assert type(chosen) is KokoroTTS and chosen.model_path == other
    assert type(KokoroOnnxVoice(cpu_bundle=manifest.parent / "accelerate").tts) is KokoroTTS
    directory = tmp_path / runtime.MANIFEST
    directory.mkdir()
    assert type(KokoroOnnxVoice(cpu_bundle=directory).tts) is KokoroTTS
    (directory / "contour.json").write_text("{}")
    assert isinstance(KokoroOnnxVoice(cpu_bundle=directory).tts, ContourKokoroTTS)
    with pytest.raises(ValueError, match="either"):
        KokoroOnnxVoice(model_path=other, cpu_bundle=manifest)


def test_missing_manifest_does_not_select_a_directory_backend(tmp_path, monkeypatch):
    from inkling_duplex.speech import KokoroOnnxVoice

    monkeypatch.setattr(runtime, "_check_runtime", lambda: None)
    voice = KokoroOnnxVoice(cpu_bundle=tmp_path / runtime.MANIFEST)
    with pytest.raises(runtime.BundleError, match="fourier.json"):
        voice.tts.prepare()


def test_no_runtime_provider_retry_and_no_spin(monkeypatch, tmp_path):
    import onnxruntime as ort

    config = {}
    options = SimpleNamespace(add_session_config_entry=config.__setitem__, get_session_config_entry=config.__getitem__,
                              register_custom_ops_library=lambda path: None)
    monkeypatch.setattr(ort, "SessionOptions", lambda: options)
    providers = ["CPUExecutionProvider"]

    def session(path, settings, **kwargs):
        assert settings is options and settings.intra_op_num_threads == 2 and settings.inter_op_num_threads == 1
        assert config["session.intra_op.allow_spinning"] == "0"
        assert kwargs == dict(providers=["CPUExecutionProvider"], enable_fallback=False, read_config_from_model=False)
        return SimpleNamespace(get_providers=lambda: providers, get_session_options=lambda: options)

    monkeypatch.setattr(ort, "InferenceSession", session)
    runtime._session(tmp_path, "utterance.onnx", 2)
    providers.append("other")
    with pytest.raises(runtime.BundleError):
        runtime._session(tmp_path, "utterance.onnx", 2)


class Graph:
    def __init__(self, path, events):
        self._model_path = str(path)
        self.name = path.name
        self.events = events

    def get_inputs(self):
        names = [runtime.FEATURES, runtime.SOURCE_WAVE, "context_omission", "style"] if self.name == "vocoder.onnx" else [
            "tokens", "style", "speed",
        ]
        return [SimpleNamespace(name=x) for x in names]

    def get_outputs(self):
        names = [runtime.FEATURES, runtime.SOURCE_WAVE, runtime.DURATIONS] if self.name == "utterance.onnx" else ["audio"]
        return [SimpleNamespace(name=x) for x in names]

    def run(self, outputs, feed, options):
        self.events.append((self.name, options, feed))
        if self.name == "utterance.onnx":
            n = feed["tokens"].size
            return np.ones((1, 512, n * 2), "f"), np.ones((1, n * 600 + 20), "f"), np.ones(n, np.int64)
        if self.name == "vocoder.onnx":
            n = feed[runtime.FEATURES].shape[-1] // 2
            assert feed["context_omission"].tolist() == [0, 0]
        else:
            n = feed["tokens"].size
        return [np.ones(n * 600, "f")]


class Model:
    @classmethod
    def from_session(cls, session, voices):
        model = cls()
        model.sess = session
        return model

    def create(self, text, voice, speed, lang):
        feed = {"tokens": np.zeros((1, len(text) + 2), np.int64), "style": np.ones((1, 256), "f"),
                "speed": np.array([speed], dtype="f")}
        return self.sess.run(None, feed)[0], 24000


@pytest.fixture
def mock_voice(manifest, monkeypatch):
    opened, events = [], []

    def initialize(directory, graph, threads):
        opened.append(graph)
        return Graph(directory / graph, events)

    monkeypatch.setitem(sys.modules, "kokoro_onnx", SimpleNamespace(Kokoro=Model))
    monkeypatch.setattr(runtime, "_check_runtime", lambda: None)
    monkeypatch.setattr(runtime, "_session", initialize)
    return runtime.FourierKokoroTTS(cpu_bundle=manifest, calibrate=False), opened, events


def test_prepare_is_once_per_voice_and_never_caches_pcm(mock_voice):
    tts, opened, events = mock_voice
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda _: tts.prepare(), range(4)))
    assert opened == ["utterance.onnx", "vocoder.onnx"] and not events and tts.backend == "fourier"
    voice = VoiceControls(voice="af_heart", speed=0.94)
    for text in ("Go.", "Longer than before.", "Go."):
        pcm, rate = tts.synthesize(text, voice)
        assert len(pcm) == (len(text) + 2) * 600 and rate == 24000
    assert len(events) == 6 and _active_run.get() is None
    for before, after in zip(events[::2], events[1::2], strict=True):
        assert before[1] is after[1] and before[1] is not None
        assert before[2]["style"] is after[2]["style"] and before[2]["speed"][0] == pytest.approx(0.94)


def test_termination_stops_between_graphs_and_a_new_request_recovers(mock_voice, monkeypatch):
    tts, _, events = mock_voice
    session = tts._load().sess
    original = session.utterance.run

    def interrupt(*args):
        value = original(*args)
        tts.cancel()
        return value

    voice = VoiceControls(voice="af_heart", speed=1)
    with monkeypatch.context() as m:
        m.setattr(session.utterance, "run", interrupt)
        assert not tts.synthesize("Go.", voice)[0].size
    assert [record[0] for record in events] == ["utterance.onnx"]
    assert tts.synthesize("Go.", voice)[0].size
    assert events[0][1] is not events[1][1] and events[1][1] is events[2][1]


def test_stale_return_or_runtime_error_never_retries_on_another_model(mock_voice, monkeypatch):
    tts, opened, events = mock_voice
    voice = VoiceControls(voice="af_heart", speed=1)
    assert not tts.synthesize("Go.", voice, is_current=lambda: not events)[0].size
    session = tts._load().sess
    monkeypatch.setattr(session.vocoder, "run", lambda *a: [np.ones(10, dtype="f")])
    with pytest.raises(RuntimeError, match="clock"):
        tts.synthesize("Go.", voice)
    assert opened == ["utterance.onnx", "vocoder.onnx"]


def reject_split(monkeypatch):
    original = runtime._session

    def unavailable(directory, graph, threads):
        if graph == "vocoder.onnx":
            raise runtime._Unavailable("unsupported native session")
        return original(directory, graph, threads)

    monkeypatch.setattr(runtime, "_session", unavailable)


def test_startup_fallback_is_sticky_and_shares_cancellation(mock_voice, monkeypatch):
    tts, opened, events = mock_voice
    reject_split(monkeypatch)
    tts.prepare()
    assert tts.backend == "accelerate" and tts.fallback_reason
    voice = VoiceControls(voice="af_heart", speed=1)
    assert tts.synthesize("Go.", voice)[0].size
    tts.cancel()
    assert tts.synthesize("Go.", voice)[0].size
    assert opened == ["utterance.onnx", "kokoro.onnx"]
    assert events[0][1].terminate and not events[1][1].terminate


@pytest.mark.parametrize("asset", list(runtime.ACCELERATE))
def test_untrusted_standby_never_runs_on_fallback(manifest, mock_voice, monkeypatch, asset):
    tts, opened, _ = mock_voice
    reject_split(monkeypatch)
    alter(manifest.parent / "accelerate" / asset)
    with pytest.raises(runtime.BundleError):
        tts.prepare()
    assert opened == ["utterance.onnx"] and tts.backend is None


def test_corrupt_handoff_does_not_begin_vocoder_inference(mock_voice, monkeypatch):
    tts, _, events = mock_voice
    session = tts._load().sess
    original = session.utterance.run

    def damaged(*args):
        states, excitation, durations = original(*args)
        return states, excitation[:, :-1], durations

    monkeypatch.setattr(session.utterance, "run", damaged)
    with pytest.raises(RuntimeError, match="frame clock"):
        tts.synthesize("Go.", VoiceControls())
    assert [event[0] for event in events] == ["utterance.onnx"]


def test_startup_checker_does_not_hide_programming_errors(tmp_path, monkeypatch):
    import onnxruntime as ort

    class Options:
        def add_session_config_entry(self, name, value):
            pass

        def register_custom_ops_library(self, path):
            raise TypeError("invalid native API call")

    monkeypatch.setattr(ort, "SessionOptions", Options)
    with pytest.raises(TypeError, match="native API"):
        runtime._session(tmp_path, "vocoder.onnx", 2)


def test_installed_comparisons_are_balanced_before_measurement():
    from scripts.synthesis_fourier_bundle.validate import ARMS, SPEC, jobs, schedule

    blocks = list(schedule())
    assert len(blocks) == SPEC["design"]["cold_per_arm"] == 24
    assert sum(len(b["positions"]) for b in blocks) == SPEC["design"]["steady_per_arm"] == 72
    assert Counter((b["group"], b["cold"]) for b in blocks) == {(i, j): 2 for i in range(4) for j in range(3)}
    for arm in ARMS:
        assert Counter(b["arms"].index(arm) for b in blocks) == dict.fromkeys(range(4), 6)
    for block in blocks:
        reverse = next(b for b in blocks if b["group"] == block["group"] and b["repeat"] == (block["repeat"] ^ 1))
        assert block["arms"] == reverse["arms"][::-1] and block["positions"] == reverse["positions"][::-1]
    tasks = list(jobs())
    assert len(tasks) == len(dict(tasks)) == 104
    assert Counter(job["kind"] for _, job in tasks) == {"block": 100, "interrupt": 3, "outside": 1}
