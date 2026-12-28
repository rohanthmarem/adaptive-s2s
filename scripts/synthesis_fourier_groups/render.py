from __future__ import annotations

import ctypes
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter_ns, process_time_ns
from types import SimpleNamespace

import numpy as np

from inkling_duplex import synthesis_fourier as runtime
from inkling_duplex.speech import KokoroOnnxVoice, PhraseSynthesis

from .study import BASE, CASES


class GroupedTTS(runtime.FourierKokoroTTS):
    def __init__(self, directory, build):
        super().__init__(cpu_threads=4, cpu_bundle=BASE / runtime.MANIFEST)
        self.directory = directory
        self.build = build

    def _create_model(self):
        runtime._check_runtime()
        runtime.verify_asset(self.directory / "grouped.json", self.build["manifest"])
        files = self.build["files"]
        runtime.verify_asset(self.voices_path, runtime.VOICE_HASH)
        runtime.verify_asset(self.model_path, runtime.SPLIT["utterance.onnx"])
        for name in ("vocoder.onnx", "synthesis.dylib"):
            runtime.verify_asset(self.directory / name, files[name])
        from kokoro_onnx import Kokoro

        session = runtime._Session(
            runtime._session(self.directory, str(self.model_path), self.cpu_threads),
            runtime._session(self.directory, "vocoder.onnx", self.cpu_threads),
        )
        model = Kokoro.from_session(session, str(self.voices_path))
        self.backend = "grouped"
        return model


def make_voice(work, build, job):
    os.environ.update(S2S_GROUP_POOLED=str(int(job["arm"] == "C")), S2S_GROUP_TRACE=str(int(job["kind"] == "trace")),
                      S2S_GROUP_OBSERVE=str(int(job["kind"] == "inflight")))
    voice = KokoroOnnxVoice(cpu_threads=4, cpu_bundle=BASE / runtime.MANIFEST)
    if not isinstance(voice.tts, runtime.FourierKokoroTTS) or voice._contour:
        raise RuntimeError("Expected the installed Fourier voice")
    if job["arm"] != "A":
        voice.tts = GroupedTTS(work / "build", build)
    return voice


def confirm(voice, arm):
    expected = "fourier" if arm == "A" else "grouped"
    if voice.tts.backend != expected or voice.tts.fallback_reason or voice.tts.cpu_threads != 4:
        raise RuntimeError("Unexpected synthesis path")


class GroupStat(ctypes.Structure):
    _fields_ = [(field, ctypes.c_uint64) for field in ("calls", "elapsed_ns", "peak", "transformed", "pooled")]


def stats(work):
    library = ctypes.CDLL(str(work / "build/synthesis.dylib"))
    read = library.SynthesisGroupStats
    read.argtypes = []
    read.restype = ctypes.POINTER(GroupStat)
    records = read()
    return [{field: getattr(records[i], field) for field, _ in GroupStat._fields_} for i in range(12)]


def audio_hash(pcm):
    if pcm.dtype != np.float32 or pcm.ndim != 1 or not pcm.size or not np.isfinite(pcm).all() or not pcm.any():
        raise ValueError("Invalid speech waveform")
    return hashlib.sha256(pcm.tobytes()).hexdigest()


def audit(inputs, raw, returned, published, speed):
    if not np.array_equal(inputs["speed"], np.array([speed], dtype=inputs["speed"].dtype)):
        raise ValueError("Uncalibrated speed")
    signature = hashlib.sha256()
    for key, data in sorted(inputs.items()):
        signature.update(f"{key} {data.dtype} {data.shape}".encode())
        signature.update(data.tobytes())
    if not np.array_equal(returned, published):
        raise ValueError("Published waveform changed")
    return dict(inputs=signature.hexdigest(), token_count=inputs["tokens"].size, speed=speed,
                raw=audio_hash(raw), returned=audio_hash(returned), published=audio_hash(published),
                raw_n=len(raw), published_n=len(published))


def onset_ms(pcm):
    step = 240
    blocks = np.pad(pcm, (0, -len(pcm) % step)).reshape(-1, step)
    active = np.flatnonzero(np.mean(blocks ** 2, axis=1) > 10 ** -4.5)
    if not len(active):
        raise ValueError("No audible onset")
    return int(active[0]) * 10


def measure(voice, pool, case, launch=None):
    speaker, target, text = CASES[case]
    voice.voice = speaker
    style = SimpleNamespace(speed=target)
    backend = voice.tts._load().sess
    original = backend.run
    calls, returns, publications = [], [], []

    def observe(outputs, inputs):
        result = original(outputs, inputs)
        calls.append((inputs, result[0]))
        return result

    def synthesize(phrase):
        audio = voice.synthesize(phrase, style=style)
        returns.append(audio)
        return audio

    def publish(phrase, audio):
        publications.append((perf_counter_ns(), process_time_ns(), phrase, audio))

    backend.run = observe
    try:
        stream = PhraseSynthesis(pool, synthesize, publish, lambda: True, voice.cancel)
        begin, cpu = perf_counter_ns(), process_time_ns()
        if not stream.submit(text):
            raise RuntimeError("The current phrase was rejected")
        stream.finish()
        used = process_time_ns() - cpu
    finally:
        backend.run = original
    (end, cpu_end, phrase, pcm), = publications
    (inputs, raw), = calls
    returned, = returns
    if phrase != text or voice.voice != speaker:
        raise RuntimeError("Wrong phrase or speaker delivered")
    speed = voice.tts.engine_speed(target, speaker)
    signature = audit(inputs, raw, returned, pcm, speed)
    first = (end - begin) / 1e6
    timing = dict(first_ms=first, full_ms=first, onset_ms=first + onset_ms(pcm), cpu_ms=used / 1e6,
                  first_cpu_ms=(cpu_end - cpu) / 1e6)
    if launch is not None:
        timing.update(cold_ms=(end - launch) / 1e6, cold_cpu_ms=cpu_end / 1e6)
    return dict(case=case, timing=timing, audit=signature | dict(phrase=phrase, voice=speaker, target=target))


def block(work, build, job):
    launch = int(os.environ["SYNTHESIS_FAST_START_NS"])
    voice = make_voice(work, build, job)
    with ThreadPoolExecutor(max_workers=1) as pool:
        cold = measure(voice, pool, job["cold"], launch) if job["kind"] == "timing" else None
        warm = [measure(voice, pool, pos) for pos in job["positions"]]
    confirm(voice, job["arm"])
    counters = stats(work) if job["arm"] != "A" else []
    if job["kind"] == "timing" and any(any(row.values()) for row in counters):
        raise ValueError("Profiled a timed process")
    return dict(cold=cold, warm=warm, counters=counters if job["kind"] == "trace" else [],
                backend=voice.tts.backend, arm=job["arm"])
