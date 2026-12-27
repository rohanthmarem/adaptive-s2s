from __future__ import annotations

import errno
import hashlib
import json
import logging
import os
import platform
import stat
from importlib.metadata import version
from pathlib import Path
from threading import Lock

import numpy as np

from adaptive_s2s.config import DEFAULT_POLICY
from adaptive_s2s.tts import KokoroTTS, _active_run

MANIFEST = "fourier.json"
VOICES = "voices-v1.0.bin"
VOICE_HASH = "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d"
SPLIT = {
    "utterance.onnx": "0ee28dbbda44275cdf9a865623122bae2c1e71c32156e53b00e1c753429b8c5f",
    "vocoder.onnx": "2b758155ae43f640179212198a1c538f12abbd7eb3c901413e125251acf6b127",
    "synthesis.dylib": "503fe586d562d562903ee4455b5b8ee0421a14eec31396dec172c5d08f332553",
}
ACCELERATE = {
    "kokoro.onnx": "b9e5078fa7bd7ee6ad5bed9931d28f9442b4c8effc4535c116516e318d24896c",
    "synthesis.dylib": "371e08dba595c57683e79f95844c0c514fd429e7416dc18bf0664ee59970ce3f",
}
VERSIONS = {"kokoro-onnx": "0.6.1", "onnxruntime": "1.32.0"}
PROVIDER = "CPUExecutionProvider"
THREAD_CAP = 4
MACOS_MINIMUM = 15
FEATURES = "/decoder/decoder/generator/LeakyRelu_output_0"
SOURCE_WAVE = "/decoder/decoder/generator/Reshape_3_output_0"
DURATIONS = "/encoder/Gather_output_0"
FRAME = 300
LOOKAROUND = 20
_native_setup = Lock()


class BundleError(ValueError):
    pass


class _Unavailable(RuntimeError):
    pass


def manifest_bytes() -> bytes:
    spec = {
        "format": "inkling.kokoro.fourier", "version": 1, "sample_rate": 24000,
        "runtime": VERSIONS, "provider": PROVIDER, "max_threads": THREAD_CAP,
        "target": {"system": "Darwin", "machine": "arm64", "minimum_macos": MACOS_MINIMUM},
        "files": {VOICES: VOICE_HASH, **SPLIT, **{f"accelerate/{k}": v for k, v in ACCELERATE.items()}},
    }
    return (json.dumps(spec, indent=2, sort_keys=True) + "\n").encode()


def verify_asset(path: Path, expected: str) -> None:
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode):
            raise BundleError(f"Expected a regular bundle file for {path.name}")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        with os.fdopen(os.open(path, flags), "rb") as stream:
            if not os.path.samestat(info, os.fstat(stream.fileno())):
                raise BundleError(f"Replaced Fourier bundle file {path.name}")
            if flags & getattr(os, "O_NONBLOCK", 0):
                os.set_blocking(stream.fileno(), True)
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        after = path.lstat()
        if (actual != expected or not os.path.samestat(info, after)
                or (info.st_size, info.st_mtime_ns) != (after.st_size, after.st_mtime_ns)):
            raise BundleError(f"Unexpected Fourier bundle contents for {path.name}")
    except OSError as exc:
        raise BundleError(f"Cannot verify Fourier bundle file {path.name}") from exc


def verify_primary(manifest: Path, voices: Path) -> None:
    if manifest.name != MANIFEST:
        raise BundleError(f"Select the explicit {MANIFEST} file")
    verify_asset(manifest, hashlib.sha256(manifest_bytes()).hexdigest())
    verify_asset(voices, VOICE_HASH)
    for name, expected in SPLIT.items():
        verify_asset(manifest.parent / name, expected)


def verify_accelerate(directory: Path) -> None:
    if directory.is_symlink() or not directory.is_dir():
        raise BundleError("Expected a local Accelerate fallback directory")
    for name, expected in ACCELERATE.items():
        verify_asset(directory / name, expected)


def _check_runtime() -> None:
    major = platform.mac_ver()[0].partition(".")[0]
    if (platform.system() != "Darwin" or platform.machine() != "arm64"
            or not major.isdecimal() or int(major) < MACOS_MINIMUM):
        raise BundleError("The Fourier bundle requires macOS 15 or newer on Apple silicon")
    for name, expected in VERSIONS.items():
        if version(name) != expected:
            raise BundleError(f"The Fourier bundle requires {name} {expected}")
    if os.environ.get("S2S_FOURIER_PROFILE", "").startswith("1"):
        raise BundleError("Disable experimental native profiling for the runtime bundle")


def _session(directory: Path, graph: str, threads: int):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    with _native_setup:
        try:
            options.register_custom_ops_library(str(directory / "synthesis.dylib"))
            session = ort.InferenceSession(
                str(directory / graph), options, providers=[PROVIDER], enable_fallback=False, read_config_from_model=False,
            )
        except Exception as exc:
            native_failure = type(exc).__module__.startswith("onnxruntime.capi.")
            if isinstance(exc, OSError) and exc.errno in (errno.ENOMEM, errno.EMFILE, errno.ENFILE):
                raise
            if not native_failure and not isinstance(exc, (OSError, RuntimeError)):
                raise
            raise _Unavailable(f"{graph} failed to initialize ({type(exc).__name__})") from exc
    configured = session.get_session_options()
    if (session.get_providers() != [PROVIDER] or configured.intra_op_num_threads != threads
            or configured.inter_op_num_threads != 1 or configured.execution_mode != ort.ExecutionMode.ORT_SEQUENTIAL
            or configured.get_session_config_entry("session.intra_op.allow_spinning") != "0"):
        raise BundleError("Uncontrolled Kokoro CPU execution settings")
    return session


def _check_cancelled(options) -> None:
    if options is not None and options.terminate:
        raise InterruptedError("Synthesis cancelled")


class _Session:
    def __init__(self, utterance, vocoder=None):
        self.utterance = utterance
        self.vocoder = vocoder
        self._model_path = utterance._model_path
        if ({x.name for x in self.get_inputs()} != {"tokens", "style", "speed"}
                or [x.name for x in self.get_outputs()] != ["audio"]):
            raise BundleError("Unexpected Kokoro model interface")
        if vocoder is not None and (
            [x.name for x in utterance.get_outputs()] != [FEATURES, SOURCE_WAVE, DURATIONS]
            or {x.name for x in vocoder.get_inputs()} != {FEATURES, SOURCE_WAVE, "style", "context_omission"}
        ):
            raise BundleError("Unexpected split Kokoro interface")

    def get_inputs(self):
        return self.utterance.get_inputs()

    def get_outputs(self):
        return (self.vocoder if self.vocoder is not None else self.utterance).get_outputs()

    def get_modelmeta(self):
        return self.utterance.get_modelmeta()

    def get_providers(self):
        return self.utterance.get_providers()

    def get_session_options(self):
        return self.utterance.get_session_options()

    def run(self, output_names, input_feed, run_options=None):
        options = run_options if run_options is not None else _active_run.get()
        _check_cancelled(options)
        if self.vocoder is None:
            audio, = self.utterance.run(output_names, input_feed, options)
        else:
            states, source, durations = self.utterance.run(None, input_feed, options)
            _check_cancelled(options)
            frames = states.shape[-1] if states.ndim == 3 else 0
            if (states.dtype != np.float32 or source.dtype != np.float32 or durations.dtype != np.int64
                    or frames <= 0 or states.shape != (1, 512, frames) or source.shape != (1, frames * FRAME + LOOKAROUND)
                    or durations.shape != (input_feed["tokens"].size,) or frames != 2 * int(durations.sum())):
                raise RuntimeError("Invalid Kokoro frame clock")
            feed = {FEATURES: states, SOURCE_WAVE: source, "style": input_feed["style"],
                    "context_omission": np.zeros(2, dtype=np.int64)}
            audio, = self.vocoder.run(output_names, feed, options)
            if audio.shape != (frames * FRAME,):
                raise RuntimeError("The vocoder changed the sample clock")
        _check_cancelled(options)
        if audio.ndim != 1 or not audio.size or audio.dtype != np.float32 or not np.isfinite(audio).all():
            raise RuntimeError("Invalid Kokoro waveform")
        return [audio]


class FourierKokoroTTS(KokoroTTS):
    def __init__(self, model_path=None, voices_path=None, calibrate=True, *, cpu_threads=0, cpu_bundle=None):
        if not cpu_bundle or Path(cpu_bundle).name != MANIFEST:
            raise BundleError(f"Select an explicit {MANIFEST} file")
        if type(cpu_threads) is not int or cpu_threads < 0:
            raise ValueError("cpu_threads must be a nonnegative integer")
        root = Path(cpu_bundle).expanduser().parent.resolve()
        voices = root / VOICES if voices_path is None else Path(voices_path).expanduser().absolute()
        super().__init__(model_path=model_path, voices_path=voices, calibrate=calibrate, cpu_bundle=root,
                         cpu_threads=min(cpu_threads or os.cpu_count() or 1, THREAD_CAP))
        self.manifest = root / MANIFEST
        self.model_path = root / "utterance.onnx"
        self.backend = None
        self.fallback_reason = None

    def prepare(self) -> None:
        self._load()

    def _create_model(self):
        _check_runtime()
        verify_primary(self.manifest, self.voices_path)
        from kokoro_onnx import Kokoro

        root = self.manifest.parent
        reason = None
        try:
            session = _Session(_session(root, "utterance.onnx", self.cpu_threads),
                               _session(root, "vocoder.onnx", self.cpu_threads))
        except _Unavailable as exc:
            reason = str(exc)
        if reason is not None:
            fallback = root / "accelerate"
            verify_accelerate(fallback)
            session = _Session(_session(fallback, "kokoro.onnx", self.cpu_threads))
            logging.getLogger(__name__).warning("Using verified Accelerate after Fourier startup failed (%s)", reason)
        model = Kokoro.from_session(session, str(self.voices_path))
        self.model_path = Path(session._model_path)
        self.backend = "accelerate" if reason is not None else "fourier"
        self.fallback_reason = reason
        return model

    def synthesize(self, text, voice, cfg=DEFAULT_POLICY, *, is_current=None):
        pcm, rate = super().synthesize(text, voice, cfg, is_current=is_current)
        if pcm.size and is_current is not None and not is_current():
            return np.empty(0, dtype=np.float32), rate
        return pcm, rate
