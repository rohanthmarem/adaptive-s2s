import hashlib
import json
import re
import warnings
from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np
from onnxruntime.capi import onnxruntime_pybind11_state as ort_errors

from .acoustic import HOP_MS, frame_levels_db
from .asr import WhisperASR
from .types import Transcript, Word

_ALIGNMENT_ERRORS = (
    OSError,
    RuntimeError,
    ValueError,
    ort_errors.Fail,
    ort_errors.InvalidArgument,
    ort_errors.RuntimeException,
    ort_errors.EPFail,
)
_SAMPLE_RATE = 16000
_FRAME_STRIDE = 320
_RECEPTIVE_FIELD = 400
_MAX_WINDOW_SECONDS = 15
_REVISION = "a19f851b3d42865797e410752b4c570c871e4825"
TURBO = "mlx-community/whisper-large-v3-turbo"
TURBO_REVISION = "a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb"


def _artifact(filename: str, sha256: str) -> Path:
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download("Xenova/wav2vec2-base-960h", filename, revision=_REVISION))
    with path.open("rb") as model_file:
        if hashlib.file_digest(model_file, "sha256").hexdigest() != sha256:
            raise ValueError(f"Unexpected checksum for {filename}")
    return path


@cache
def _aligner():
    import onnxruntime as ort

    model = _artifact(
        "onnx/model_quantized.onnx",
        "cd5040c147381580ed73258143dd8e0c28e800a09e74ee42ee2b3e8cb4d760a3",
    )
    vocab = _artifact(
        "vocab.json",
        "4178db26b3c7570f6a47f14ac6a1c7b32950b8c2800fb097287e53776934f1c5",
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    return session, json.loads(vocab.read_text())


def _ctc_path(scores: np.ndarray, labels: list[int]) -> np.ndarray | None:
    states = np.zeros(2 * len(labels) + 1, dtype=int)
    states[1::2] = labels
    skip = np.zeros_like(states, dtype=bool)
    skip[2:] = (states[2:] != states[:-2]) & (states[2:] != 0)
    values = np.full(len(states), -np.inf)
    values[0] = 0
    history = np.empty((len(scores), len(states)), dtype=np.uint8)
    candidates = np.full((3, len(states)), -np.inf)
    for i, frame in enumerate(scores):
        candidates[0] = values
        candidates[1, 1:] = values[:-1]
        candidates[2, 2:] = np.where(skip[2:], values[:-2], -np.inf)
        history[i] = candidates.argmax(axis=0)
        values = candidates.max(axis=0) + frame[states]
    state = len(states) - 2 + int(values[-1] > values[-2])
    if not np.isfinite(values[state]):
        return None
    path = np.empty(len(scores), dtype=int)
    for i in reversed(range(len(scores))):
        path[i] = state
        state -= int(history[i, state])
    return path


def _align_window(audio, words, session, vocab):
    labels, ranges = [], []
    for word in words:
        text = re.sub("[^A-Z']", "", word.text.upper().replace("’", "'"))
        if not text or any(c.isdigit() for c in word.text):
            return words
        if labels:
            labels.append(vocab["|"])
        start = len(labels)
        labels.extend(vocab[c] for c in text)
        ranges.append((2 * start + 1, 2 * len(labels) - 1))

    normalized = (audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)
    try:
        scores = session.run(None, {"input_values": normalized[None]})[0][0]
    except _ALIGNMENT_ERRORS as exc:
        warnings.warn(f"Using Whisper times for this window after CTC failed [{exc}]", RuntimeWarning)
        return words
    path = _ctc_path(scores, labels)
    if path is None:
        return words

    first, last = np.asarray(ranges).T
    edge = (_RECEPTIVE_FIELD - _FRAME_STRIDE) / 2
    starts = (path.searchsorted(first) * _FRAME_STRIDE + edge) / _SAMPLE_RATE
    ends = (path.searchsorted(last, side="right") * _FRAME_STRIDE + edge) / _SAMPLE_RATE
    midpoints = (ends[:-1] + starts[1:]) / 2
    starts = np.maximum(starts - 0.06, np.r_[0, midpoints])
    ends = np.minimum(ends + 0.06, np.r_[midpoints, len(audio) / _SAMPLE_RATE])
    return [
        replace(word, start=float(start), end=float(end))
        for word, start, end in zip(words, starts, ends, strict=True)
    ]


def _windows(audio: np.ndarray):
    start = 0
    hop = _SAMPLE_RATE * HOP_MS // 1000
    pause_frames = 300 // HOP_MS
    while len(audio) - start > _MAX_WINDOW_SECONDS * _SAMPLE_RATE:
        search_start = start + 8 * _SAMPLE_RATE
        search_end = start + (_MAX_WINDOW_SECONDS - 1) * _SAMPLE_RATE
        levels = frame_levels_db(audio[search_start:search_end], _SAMPLE_RATE)
        power = np.convolve(10 ** (levels / 10), np.ones(pause_frames), mode="valid")
        end = search_start + (int(power.argmin()) + pause_frames // 2) * hop
        yield start, end
        start = end
    yield start, len(audio)


def transcribe_words(audio16k: np.ndarray) -> Transcript:
    audio = np.asarray(audio16k, dtype=np.float32)
    if audio.ndim != 1 or not np.isfinite(audio).all():
        raise ValueError("Expected finite mono audio at 16 kHz")
    asr = WhisperASR("base.en")
    texts, aligned = [], []
    use_ctc = True
    for start, end in _windows(audio):
        chunk = audio[start:end]
        if len(chunk) < _RECEPTIVE_FIELD or not np.any(chunk):
            continue
        transcript = asr.transcribe(chunk)
        if transcript.text:
            texts.append(transcript.text)
        words = transcript.words
        if words and use_ctc:
            try:
                session, vocab = _aligner()
            except _ALIGNMENT_ERRORS as exc:
                warnings.warn(f"Using Whisper times because CTC is unavailable [{exc}]", RuntimeWarning)
                use_ctc = False
            else:
                words = _align_window(chunk, words, session, vocab)
        offset, limit = start / _SAMPLE_RATE, end / _SAMPLE_RATE
        for word in words:
            begin = min(limit, offset + max(0, word.start))
            finish = min(limit, offset + max(0, word.end))
            aligned.append(Word(word.text, float(begin), float(max(begin, finish)), float(word.prob)))
    return Transcript(" ".join(texts), aligned, model=asr.model_name)


def filtered_transcript(audio, intervals, recognize):
    texts, words = [], []
    previous = 0
    for region in intervals:
        start, end = region["start"], region["end"]
        if not previous <= start < end <= len(audio):
            raise ValueError("Expected ordered, non-overlapping speech intervals")
        previous = end
        samples = audio[start:end]
        if not np.any(samples):
            continue
        result = recognize(samples)
        text = result["text"].strip()
        if text:
            texts.append(text)
        offset, limit = start / _SAMPLE_RATE, end / _SAMPLE_RATE
        for segment in result["segments"]:
            for word in segment.get("words", []):
                value = word["word"].strip()
                if not value:
                    continue
                left, right = float(word["start"]), float(word["end"])
                if not 0 <= left <= right or not np.isfinite(right):
                    raise ValueError("Invalid recognizer word time")
                words.append(
                    Word(
                        value,
                        min(offset + left, limit),
                        min(offset + right, limit),
                        float(word["probability"]),
                    )
                )
    return Transcript(" ".join(texts), words, model=TURBO)


def transcribe_turbo(audio16k: np.ndarray) -> Transcript:
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    from huggingface_hub import snapshot_download

    try:
        import mlx_whisper
    except ImportError as exc:
        raise RuntimeError("Install the turbo extra on Apple Silicon to use --mlx-turbo") from exc
    audio = np.asarray(audio16k, dtype=np.float32)
    if audio.ndim != 1 or not np.isfinite(audio).all():
        raise ValueError("Expected finite mono audio at 16 kHz")
    options = VadOptions(threshold=0.3, min_silence_duration_ms=1300, speech_pad_ms=550)
    intervals = get_speech_timestamps(audio, options)
    path = snapshot_download(
        TURBO, revision=TURBO_REVISION, allow_patterns=["config.json", "weights.safetensors"]
    )

    def recognize(samples):
        return mlx_whisper.transcribe(
            samples,
            path_or_hf_repo=path,
            language="en",
            word_timestamps=True,
            condition_on_previous_text=False,
            temperature=0.0,
            hallucination_silence_threshold=2.0,
        )

    return filtered_transcript(audio, intervals, recognize)


def refine_times(audio, transcript, *, aligner=None):
    if not transcript.words:
        return transcript
    session, vocab = _aligner() if aligner is None else aligner
    centers = np.array([(w.start + w.end) / 2 for w in transcript.words])
    if (np.diff(centers) < 0).any() or not 0 <= centers[0] <= centers[-1] <= len(audio) / _SAMPLE_RATE:
        raise ValueError("Expected ordered word centers within the source recording")
    words = []
    for left, right in _windows(audio):
        stop = len(centers) if right == len(audio) else centers.searchsorted(right / _SAMPLE_RATE)
        group = transcript.words[len(words) : stop]
        if not group:
            continue
        start = max(left, round((group[0].start - 0.3) * _SAMPLE_RATE))
        end = min(right, round((group[-1].end + 0.3) * _SAMPLE_RATE))
        if end - start < _RECEPTIVE_FIELD:
            words.extend(group)
            continue
        aligned = _align_window(audio[start:end], group, session, vocab)
        if aligned is group:
            words.extend(group)
        else:
            offset = start / _SAMPLE_RATE
            words.extend(replace(w, start=w.start + offset, end=w.end + offset) for w in aligned)
    return replace(transcript, words=words)
