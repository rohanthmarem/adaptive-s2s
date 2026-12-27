import os
import re
import sys
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Lock
from types import SimpleNamespace

import numpy as np
import soxr

INPUT_RATE = 16000
OUTPUT_RATE = 24000
VAD_FRAME = 512

ASR_REPO = "mlx-community/parakeet-tdt-0.6b-v2"
TURN_REPO = "mlx-community/smart-turn-v3"
TTS_REPO = "mlx-community/Kokoro-82M-bf16"
ONNX_ASR_MODEL = "nemo-parakeet-tdt-0.6b-v2"
ONNX_TURN_REPO = "pipecat-ai/smart-turn-v3"
ONNX_TURN_FILE = "smart-turn-v3.2-gpu.onnx"
TURN_SECONDS = 8
BACKEND = os.environ.get("INKLING_SPEECH", "mlx" if sys.platform == "darwin" else "onnx")


WARM_PHRASES = (
    "Ready.",
    "Sure, here is a quick answer.",
    "Start with something simple, then build up slowly as you get more comfortable with it.",
)
_speech_current: ContextVar[Callable[[], bool] | None] = ContextVar("speech_current", default=None)


class PhraseSynthesis:
    def __init__(
        self,
        pool: ThreadPoolExecutor,
        synthesize: Callable[[str], np.ndarray],
        publish: Callable[[str, np.ndarray], None],
        is_current: Callable[[], bool],
        cancel: Callable[[], None] | None = None,
    ):
        self.pool = pool
        self.synthesize = synthesize
        self.publish = publish
        self.is_current = is_current
        self.cancel = cancel
        self.pending: tuple[str, Future, Event] | None = None
        self._preview_lock = Lock()
        self.confirmed: list[Future] = []

    def _discard(self):
        if self.pending is not None:
            _, future, closed = self.pending
            self.pending = None
            with self._preview_lock:
                if closed.is_set():
                    return
                closed.set()
                if not future.cancel() and self.cancel and self.is_current() and future.running():
                    self.cancel()

    def _render(self, phrase: str, closed: Event | None = None):
        def current():
            return (closed is None or not closed.is_set()) and self.is_current()

        token = _speech_current.set(current)
        try:
            return self.synthesize(phrase) if current() else None
        finally:
            _speech_current.reset(token)
            if closed is not None:
                with self._preview_lock:
                    closed.set()

    def preview(self, phrase: str | None):
        if self.pending is not None and self.pending[0] == phrase:
            return
        self._discard()
        if phrase and self.cancel is not None and self.is_current():
            closed = Event()
            self.pending = phrase, self.pool.submit(self._render, phrase, closed), closed

    def _deliver(self, phrase: str, preview: Future | None):
        if not self.is_current():
            return
        audio = preview.result() if preview is not None else self._render(phrase)
        if audio is not None and len(audio) and self.is_current():
            self.publish(phrase, audio)

    def submit(self, phrase: str) -> bool:
        if not self.is_current():
            self._discard()
            return False
        preview = None
        if self.pending is not None and self.pending[0] == phrase:
            _, preview, _ = self.pending
            self.pending = None
        else:
            self._discard()
        self.confirmed.append(self.pool.submit(self._deliver, phrase, preview))
        return True

    def finish(self):
        self._discard()
        for job in self.confirmed:
            job.result()


def warm_recognizer(recognizer, voice):
    recognizer.warm(to_rate(voice.synthesize(" ".join(WARM_PHRASES)), OUTPUT_RATE, INPUT_RATE))


def to_rate(audio: np.ndarray, rate: int, target: int) -> np.ndarray:
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)
    return audio if rate == target else soxr.resample(audio, rate, target).astype(np.float32)


def join_words(tokens) -> list[tuple[str, float, float]]:
    words: list[list] = []
    for token in tokens:
        if token.text.startswith(" ") or not words:
            words.append([token.text.strip(), token.start, token.end])
        else:
            words[-1][0] += token.text
            words[-1][2] = token.end
    return [(w, s, e) for w, s, e in words if w]


@dataclass(frozen=True)
class RecognizedSpeech:
    text: str
    words: tuple[tuple[str, float, float], ...]
    joined: str | None = None
    segment: str | None = None

    def trace(self):
        return {"joined": self.joined, "segment": self.segment} if self.segment is not None else None


NUMBER_GAP = re.compile(r"(?<=\d) +(?=(?:[.:]\d+|,\d{3})\b)")
PERIOD_GAP = re.compile(r"(?<![a-z])([ap]) +(\.m\.)(?![a-z])", re.I)
HYPHEN_GAP = re.compile(
    r"\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety) +(-(?:one|two|three|four|five|six|seven|eight|nine))\b",
    re.I,
)


def restore_numeric_spacing(joined, segment):
    candidate = NUMBER_GAP.sub("", joined)
    candidate = PERIOD_GAP.sub(r"\1\2", candidate)
    candidate = HYPHEN_GAP.sub(r"\1\2", candidate)
    return candidate if candidate == segment.strip() else joined


def recognize_speech(recognizer, audio16, *, numeric_spacing=False) -> RecognizedSpeech:
    together = getattr(recognizer, "transcribe_with_words", None) if numeric_spacing else None
    if together is not None:
        segment, words = together(audio16)
        words = tuple(words)
        joined = " ".join(w for w, _, _ in words).strip()
        text = restore_numeric_spacing(joined, segment) if joined else segment
        return RecognizedSpeech(text, words, joined, segment)
    words = tuple(recognizer.words(audio16)) if hasattr(recognizer, "words") else ()
    text = " ".join(w for w, _, _ in words).strip()
    return RecognizedSpeech(text or recognizer.transcribe(audio16), words)


ASR_BUCKET_S = 2
ASR_WARM_S = 30


def pad_to_bucket(audio16: np.ndarray, bucket_s: int = ASR_BUCKET_S) -> np.ndarray:
    step = bucket_s * INPUT_RATE
    size = max(step, -(-len(audio16) // step) * step)
    return np.concatenate([audio16.astype(np.float32), np.zeros(size - len(audio16), dtype=np.float32)])


class MlxRecognizer:
    def __init__(self, repo: str = ASR_REPO):
        import mlx.core as mx
        from mlx_audio.stt.utils import load_model

        self.mx = mx
        self.model = load_model(repo)
        self.warm(np.zeros(INPUT_RATE, dtype=np.float32))

    def warm(self, speech16: np.ndarray):
        for seconds in range(ASR_BUCKET_S, ASR_WARM_S + 1, ASR_BUCKET_S):
            clip = np.resize(speech16, seconds * INPUT_RATE) if len(speech16) else np.zeros(seconds * INPUT_RATE, dtype=np.float32)
            self.model.generate(self.mx.array(clip.astype(np.float32)))

    def _result(self, audio16: np.ndarray):
        if len(audio16) < INPUT_RATE // 10:
            return None
        return self.model.generate(self.mx.array(pad_to_bucket(audio16)))

    def transcribe(self, audio16: np.ndarray) -> str:
        result = self._result(audio16)
        return "" if result is None else result.text.strip()

    def transcribe_with_words(self, audio16: np.ndarray) -> tuple[str, list[tuple[str, float, float]]]:
        result = self._result(audio16)
        if result is None:
            return "", []
        return result.text.strip(), join_words([t for s in result.sentences for t in s.tokens])

    def words(self, audio16: np.ndarray) -> list[tuple[str, float, float]]:
        return self.transcribe_with_words(audio16)[1]


class FrameVoiceActivity:
    def frame_probabilities(self, audio16: np.ndarray) -> np.ndarray:
        self.reset()
        count = len(audio16) // VAD_FRAME
        return np.array([self.feed(frame) for frame in audio16[:count * VAD_FRAME].reshape(count, VAD_FRAME)],
                        dtype=np.float32)


class SileroStream(FrameVoiceActivity):
    def __init__(self):
        from faster_whisper.vad import get_vad_model

        self.session = get_vad_model().session
        if [p.name for p in self.session.get_inputs()] != ["input", "h", "c"]:
            raise ValueError("Streaming VAD requires faster-whisper's Silero v6 model")
        self.reset()

    def reset(self):
        self.context = np.zeros(64, dtype=np.float32)
        self.hidden = np.zeros((1, 1, 128), dtype=np.float32)
        self.cell = np.zeros_like(self.hidden)

    def feed(self, frame: np.ndarray) -> float:
        if frame.shape != (VAD_FRAME,) or not np.isfinite(frame).all():
            raise ValueError("Expected a finite 512-sample mono VAD frame")
        x = np.concatenate((self.context, frame.astype(np.float32, copy=False)))
        inputs = {"input": x[None], "h": self.hidden, "c": self.cell}
        scores, self.hidden, self.cell = self.session.run(None, inputs)
        self.context[:] = x[-64:]
        return float(scores.item())


class VoiceActivity(FrameVoiceActivity):
    def __init__(self):
        try:
            from silero_vad import load_silero_vad
        except ModuleNotFoundError as exc:
            if exc.name != "silero_vad":
                raise
            self.stream = SileroStream()
            return
        import torch

        self.stream = None
        self.torch = torch
        self.model = load_silero_vad(onnx=True)

    def reset(self):
        if self.stream is not None:
            self.stream.reset()
        else:
            self.model.reset_states()

    def feed(self, frame: np.ndarray) -> float:
        if self.stream is not None:
            return self.stream.feed(frame)
        with self.torch.no_grad():
            return float(self.model(self.torch.from_numpy(np.ascontiguousarray(frame, dtype=np.float32)), INPUT_RATE))


class MlxTurnEnd:
    def __init__(self, repo: str = TURN_REPO):
        import mlx.core as mx
        from mlx_audio.vad.utils import load_model

        self.mx = mx
        with mx.stream(mx.cpu):
            self.model = load_model(repo)

    def probability(self, audio16: np.ndarray) -> float:
        with self.mx.stream(self.mx.cpu):
            return float(self.model.predict_endpoint(audio16[-8 * INPUT_RATE :], sample_rate=INPUT_RATE).probability)


class MlxVoice:
    def __init__(self, repo: str = TTS_REPO, voice: str = "af_heart", speed: float = 1.0):
        from mlx_audio.tts.utils import load_model

        self.model = load_model(repo)
        self.voice = voice
        self.speed = speed
        for text in WARM_PHRASES:
            self.synthesize(text)

    def synthesize(self, text: str, style=None) -> np.ndarray:
        speed = self.speed
        if style is not None and getattr(style, "speed", None) is not None:
            speed = float(np.clip(self.speed * float(style.speed), 0.88, 1.12))
        parts = [np.array(r.audio, dtype=np.float32) for r in self.model.generate(text=text, voice=self.voice, speed=speed)]
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


class MlxQwen3Voice:
    """Expressive local MLX Talker (Qwen3-TTS CustomVoice) driven by deterministic StyleDirective."""

    def __init__(
        self,
        repo: str = "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-bf16",
        voice: str = "Vivian",
    ):
        from mlx_audio.tts.utils import load_model

        self.model = load_model(repo)
        self.voice = voice
        for text in WARM_PHRASES[:1]:
            self.synthesize(text)

    def synthesize(self, text: str, style=None) -> np.ndarray:
        instruct = getattr(style, "instruct", None) or "calm, natural, direct"
        parts = [
            np.array(r.audio, dtype=np.float32)
            for r in self.model.generate_custom_voice(text=text, speaker=self.voice, instruct=instruct)
        ]
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


def onnx_providers() -> list[str]:
    import onnxruntime

    available = onnxruntime.get_available_providers()
    return [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]


def timestamped_tokens(tokens: list[str], starts: list[float], audio_s: float):
    ends = list(starts[1:]) + [audio_s]
    return [SimpleNamespace(text=t, start=s, end=e) for t, s, e in zip(tokens, starts, ends)]


class OnnxRecognizer(MlxRecognizer):
    def __init__(self, model: str = ONNX_ASR_MODEL):
        import onnx_asr

        self.model = onnx_asr.load_model(model, providers=onnx_providers()).with_timestamps()
        self.warm(np.zeros(INPUT_RATE, dtype=np.float32))

    def warm(self, speech16: np.ndarray):
        for seconds in range(ASR_BUCKET_S, ASR_WARM_S + 1, ASR_BUCKET_S):
            clip = np.resize(speech16, seconds * INPUT_RATE) if len(speech16) else np.zeros(seconds * INPUT_RATE, dtype=np.float32)
            self.model.recognize(clip.astype(np.float32), sample_rate=INPUT_RATE)

    def _result(self, audio16: np.ndarray):
        if len(audio16) < INPUT_RATE // 10:
            return None
        padded = pad_to_bucket(audio16)
        result = self.model.recognize(padded, sample_rate=INPUT_RATE)
        tokens = timestamped_tokens(result.tokens or [], result.timestamps or [], len(padded) / INPUT_RATE)
        return SimpleNamespace(text=result.text, sentences=[SimpleNamespace(tokens=tokens)])


def turn_features(audio16: np.ndarray, extractor) -> np.ndarray:
    size = TURN_SECONDS * INPUT_RATE
    audio = audio16[-size:].astype(np.float32)
    audio = np.pad(audio, (size - len(audio), 0))
    audio = (audio - audio.mean()) / max(float(audio.std()), 1e-7)
    features = extractor(audio, sampling_rate=INPUT_RATE, return_tensors="np", padding="max_length", max_length=size, do_normalize=False)
    return features.input_features.astype(np.float32)


class OnnxTurnEnd:
    def __init__(self, repo: str = ONNX_TURN_REPO, filename: str = ONNX_TURN_FILE):
        import onnxruntime
        from huggingface_hub import hf_hub_download
        from transformers import WhisperFeatureExtractor

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = onnxruntime.InferenceSession(hf_hub_download(repo, filename), options, providers=["CPUExecutionProvider"])
        self.extractor = WhisperFeatureExtractor(chunk_length=TURN_SECONDS)

    def probability(self, audio16: np.ndarray) -> float:
        return float(self.session.run(None, {"input_features": turn_features(audio16, self.extractor)})[0][0, 0])


class TorchVoice:
    def __init__(self, voice: str = "af_heart", speed: float = 1.0):
        import torch
        from kokoro import KPipeline

        self.pipeline = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device="cuda" if torch.cuda.is_available() else "cpu")
        self.voice = voice
        self.speed = speed
        for text in WARM_PHRASES:
            self.synthesize(text)

    def synthesize(self, text: str, style=None) -> np.ndarray:
        speed = self.speed
        if style is not None and getattr(style, "speed", None) is not None:
            speed = float(np.clip(self.speed * float(style.speed), 0.88, 1.12))
        parts = [np.asarray(r.audio, dtype=np.float32) for r in self.pipeline(text, voice=self.voice, speed=speed) if r.audio is not None]
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


class KokoroOnnxVoice:
    """Local Kokoro-82M ONNX TTS backed by adaptive_s2s.tts.KokoroTTS with calibrated StyleDirective speed."""

    def __init__(
        self, voice: str = "af_heart", speed: float = 1.0, model_path=None, voices_path=None, *,
        cpu_threads: int | None = None, cpu_bundle=None,
    ):
        from adaptive_s2s.tts import KokoroTTS

        if cpu_bundle is None and model_path is None:
            cpu_bundle = os.environ.get("INKLING_KOKORO_CPU")
        if cpu_threads is None:
            cpu_threads = min(4, os.cpu_count() or 1)
        bundle = Path(cpu_bundle).expanduser() if cpu_bundle else None
        self._contour = bundle is not None and (bundle / "contour.json").is_file()
        backend = KokoroTTS
        if self._contour:
            from .synthesis_contour import ContourKokoroTTS

            backend = ContourKokoroTTS
        elif bundle is not None and bundle.name == "fourier.json" and not bundle.is_dir():
            from .synthesis_fourier import FourierKokoroTTS

            backend = FourierKokoroTTS
        self.tts = backend(model_path=model_path, voices_path=voices_path, cpu_threads=cpu_threads, cpu_bundle=cpu_bundle)
        self.voice = voice
        self.speed = speed
        self._ready = False

    def warm(self) -> None:
        if not self._ready:
            self.synthesize(WARM_PHRASES[0])

    def cancel(self) -> None:
        self.tts.cancel()

    def synthesize(self, text: str, style=None) -> np.ndarray:
        from adaptive_s2s.types import VoiceControls

        if not text or not text.strip():
            return np.zeros(0, dtype=np.float32)
        target_speed = self.speed
        if style is not None and getattr(style, "speed", None) is not None:
            target_speed = float(np.clip(self.speed * float(style.speed), 0.85, 1.15))
        controls = VoiceControls(voice=self.voice, speed=target_speed)
        delivery = {"style": style} if self._contour else {}
        samples, sr = self.tts.synthesize(text, controls, is_current=_speech_current.get(), **delivery)
        if len(samples):
            self._ready = True
        return samples if sr == OUTPUT_RATE else to_rate(samples, sr, OUTPUT_RATE)


class WhisperWordRecognizer:
    """Local faster-whisper + optional Wav2Vec2 CTC word-timestamp recognizer for DuplexEngine."""

    def __init__(self, model_name: str = "base.en", align_ctc: bool = False):
        from adaptive_s2s.asr import WhisperASR

        self.asr = WhisperASR(model_name=model_name)
        self.align_ctc = align_ctc

    def warm(self, speech16: np.ndarray) -> None:
        if len(speech16) >= INPUT_RATE // 4:
            self.asr.transcribe(speech16[:INPUT_RATE])

    def transcribe_with_words(self, audio16: np.ndarray) -> tuple[str, list[tuple[str, float, float]]]:
        if len(audio16) < INPUT_RATE // 10:
            return "", []
        if self.align_ctc:
            from adaptive_s2s.delivery_words import transcribe_words

            tr = transcribe_words(audio16)
        else:
            tr = self.asr.transcribe(audio16)
        return tr.text.strip(), [(w.text, float(w.start), float(w.end)) for w in tr.words if w.text.strip()]

    def words(self, audio16: np.ndarray) -> list[tuple[str, float, float]]:
        return self.transcribe_with_words(audio16)[1]

    def transcribe(self, audio16: np.ndarray) -> str:
        if len(audio16) < INPUT_RATE // 10:
            return ""
        return self.asr.transcribe(audio16).text.strip()


class EnergyVoiceActivity:
    """Lightweight causal energy-based VAD fallback when Silero VAD is not installed."""

    def __init__(self, threshold_db: float = -38.0):
        self.threshold_db = threshold_db

    def reset(self) -> None:
        return

    def feed(self, frame: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(frame * frame))) if len(frame) else 0.0
        db = 20.0 * np.log10(max(rms, 1e-7))
        return float(1.0 / (1.0 + np.exp(-0.45 * (db - self.threshold_db))))

    def frame_probabilities(self, audio16: np.ndarray) -> np.ndarray:
        count = len(audio16) // VAD_FRAME
        return np.array([self.feed(audio16[i * VAD_FRAME : (i + 1) * VAD_FRAME]) for i in range(count)], dtype=np.float32)


class StaticTurnEnd:
    """Simple silence-only turn-end fallback (returns 1.0 once VAD silence triggers endpointing)."""

    def probability(self, audio16: np.ndarray) -> float:
        return 1.0


Recognizer, TurnEnd, Voice = (MlxRecognizer, MlxTurnEnd, MlxVoice) if BACKEND == "mlx" else (OnnxRecognizer, OnnxTurnEnd, TorchVoice)
if os.environ.get("INKLING_KOKORO_CPU"):
    Voice = KokoroOnnxVoice
