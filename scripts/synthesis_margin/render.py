from __future__ import annotations

import hashlib
import os
import resource
from concurrent.futures import ThreadPoolExecutor
from threading import Timer
from time import perf_counter_ns, process_time_ns
from types import SimpleNamespace

from scripts.synthesis_fast.bundle import SOURCE, VOICE_PATH
from scripts.synthesis_fast.study import persist
from scripts.synthesis_fast.worker import input_signature

from .cases import CONTROLS, DELAYS_MS, GROUPS, INTERRUPT
from .graph import EDGE, FEATURES, SOURCE_WAVE, session
from .plan import CPU_THREADS, STAGES, WHISPER_REVISION, WHISPER_SHA
from .policy import END_MARKS, FADE, FRAME, LOOKAROUND, RATE, Cut, predict, restore, risk


class ContextSession:
    def __init__(self, directory, arm):
        import numpy as np

        library = directory / "synthesis.dylib"
        self.utterance = session(STAGES / "utterance.onnx", library)
        self.vocoder = session(directory / "vocoder.onnx", library)
        self._model_path = self.utterance._model_path
        self.arm = arm
        self.ends = frozenset()
        self.events = []
        self.fade = (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, FADE))).astype("f")
        self.force = False

    def get_inputs(self):
        return self.utterance.get_inputs()

    def get_outputs(self):
        return self.vocoder.get_outputs()

    def get_modelmeta(self):
        return self.utterance.get_modelmeta()

    def run(self, outputs, inputs, run_options=None):
        import numpy as np
        from adaptive_s2s.tts import _active_run

        options = run_options if run_options is not None else _active_run.get()
        states, excitation, durations = self.utterance.run(None, inputs, options)
        symbols = inputs["tokens"].reshape(-1)
        frames = states.shape[-1]
        if (states.shape != (1, 512, frames) or frames != 2 * int(durations.sum())
                or excitation.shape != (1, frames * FRAME + LOOKAROUND) or symbols.shape != durations.shape
                or symbols[0] or symbols[-1]):
            raise ValueError("Unexpected Kokoro timebase")
        proposed = predict(durations, int(symbols[-2]) in self.ends)
        cut = proposed if self.arm in ("crop", "compensated") else Cut()

        def generate(bounds):
            left, end = bounds.span(frames)
            context = bounds if self.arm == "compensated" else Cut()
            data = {
                FEATURES: states[..., left:end],
                SOURCE_WAVE: excitation[:, left * FRAME:end * FRAME + LOOKAROUND],
                "style": inputs["style"],
                EDGE: np.array([context.head, context.tail], dtype=np.int64),
            }
            body, = self.vocoder.run(None, data, options)
            if body.shape != ((end - left) * FRAME,):
                raise ValueError("Vocoder clock changed")
            return body

        body = generate(cut)
        retry = None
        if cut.omitted():
            retry = "forced" if self.force else risk(body, cut)
            if retry:
                body = generate(Cut())
            else:
                body = restore(body, cut, self.fade)
        self.events.append(dict(head=cut.head, tail=cut.tail, fallback=retry, frames=frames))
        return [body]


def initialize(work, arm):
    from inkling_duplex.speech import KokoroOnnxVoice

    bundle = work / "bundles/fused" if arm == "fused" else SOURCE
    voice = KokoroOnnxVoice(cpu_threads=CPU_THREADS, cpu_bundle=bundle, voices_path=VOICE_PATH)
    if arm not in CONTROLS:
        from kokoro_onnx import Kokoro

        body = ContextSession(work / "bundles/margin", arm)
        model = Kokoro.from_session(body, str(VOICE_PATH))
        body.ends = frozenset(model.tokenizer.vocab[m] for m in END_MARKS if m in model.tokenizer.vocab)
        if not {3, 4, 5, 6} <= body.ends:
            raise ValueError("Unexpected punctuation vocabulary")
        voice.tts._model = model
        sessions = (body.utterance, body.vocoder)
    else:
        sessions = (voice.tts._load().sess,)
    for op in sessions:
        opts = op.get_session_options()
        if (op.get_providers() != ["CPUExecutionProvider"] or opts.intra_op_num_threads != CPU_THREADS
                or opts.get_session_config_entry("session.intra_op.allow_spinning") != "0"):
            raise ValueError("Uncontrolled speech session")
    return voice


def audio_hash(pcm):
    return hashlib.sha256(pcm.tobytes()).hexdigest()


def onset(pcm):
    import numpy as np

    step = RATE // 100
    block = np.pad(pcm, (0, -len(pcm) % step)).reshape(-1, step)
    active = np.flatnonzero(np.mean(block**2, axis=1) > 10**(-4.5))
    if not len(active):
        raise ValueError("No audible speech")
    return int(active[0]) * 10


def measure(voice, pool, turn, output=None, launch=None):
    import numpy as np
    from adaptive_s2s.tts import SENTENCE_GAP
    from inkling_duplex.speech import PhraseSynthesis

    voice.voice = turn.voice
    style = SimpleNamespace(speed=turn.speed)
    model = voice.tts._load()
    backend = model.sess
    run = backend.run
    if isinstance(backend, ContextSession):
        backend.events.clear()
    calls, raw, emitted = [], [], []

    def observe(outputs, inputs):
        result = run(outputs, inputs)
        calls.append((inputs, result[1] if model.has_timings else None))
        raw.append(result[0])
        return result

    def publish(text, pcm):
        emitted.append((perf_counter_ns(), process_time_ns(), text, pcm))

    backend.run = observe
    try:
        speech = PhraseSynthesis(pool, lambda phrase: voice.synthesize(phrase, style), publish, lambda: True, voice.cancel)
        started, cpu = perf_counter_ns(), process_time_ns()
        for phrase in turn.phrases:
            if not speech.submit(phrase):
                raise RuntimeError("Rejected a current turn")
        speech.finish()
        cpu_ms = (process_time_ns() - cpu) / 1e6
    finally:
        backend.run = run
    if tuple(x[2] for x in emitted) != turn.phrases:
        raise ValueError("Changed phrase order or count")
    phrases = [x[3] for x in emitted]
    expected = sum(len(SENTENCE_GAP.split(t.strip())) for t in turn.phrases)
    if len(calls) != expected:
        raise ValueError("Missing or extra model call")
    if any(x.ndim != 1 or not len(x) or x.dtype != np.float32 or not np.isfinite(x).all() or not x.any()
           for x in [*raw, *phrases]):
        raise ValueError("Invalid speech waveform")
    speed = voice.tts.engine_speed(turn.speed, turn.voice)
    first = (emitted[0][0] - started) / 1e6
    record = dict(
        first_ms=first, first_cpu_ms=(emitted[0][1] - cpu) / 1e6, first_audible_ms=first + onset(phrases[0]),
        full_ms=(emitted[-1][0] - started) / 1e6, cpu_ms=cpu_ms,
    )
    if launch is not None:
        record.update(cold_ms=(emitted[0][0] - launch) / 1e6, cold_cpu_ms=emitted[0][1] / 1e6)
    joined = np.concatenate(phrases)
    if output is not None:
        np.savez(output, rendered=joined, **{f"raw{i}": x for i, x in enumerate(raw)})
    audit = dict(
        input_sha256=input_signature(calls, speed), raw_sha256=[audio_hash(x) for x in raw],
        returned_sha256=audio_hash(joined), engine_speed=speed, sizes=[len(x) for x in phrases],
        events=list(backend.events) if isinstance(backend, ContextSession) else [],
    )
    return dict(timing=record, audit=audit)


def block(work, target, job):
    launch = int(os.environ["SYNTHESIS_FAST_START_NS"])
    start = perf_counter_ns()
    voice = initialize(work, job["arm"])
    load_ms = (perf_counter_ns() - start) / 1e6
    cases = GROUPS[job["split"]][job["group"]]
    with ThreadPoolExecutor(max_workers=1) as pool:
        cold = measure(voice, pool, cases[job["cold"]], launch=launch)
        warm = {}
        for index in job["positions"]:
            path = target / f"turn{index}.npz" if job["repeat"] == 0 else None
            warm[str(index)] = measure(voice, pool, cases[index], path)
    return dict(cold=cold, warm=warm, setup_ms=load_ms, max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)


def interrupt(voice, delay_ms, retry=False):
    backend = voice.tts._load().sess
    hook = backend.vocoder if retry else backend
    run = hook.run
    times = []
    count = 0

    def cancel():
        times.append(perf_counter_ns())
        voice.cancel()
        times.append(perf_counter_ns())

    def timed(*args, **kwargs):
        nonlocal count
        count += 1
        if count != 1 + int(retry):
            return run(*args, **kwargs)
        timer = Timer(delay_ms / 1000, cancel)
        timer.start()
        try:
            return run(*args, **kwargs)
        finally:
            timer.cancel()
            timer.join()

    if retry:
        backend.force = True
    hook.run = timed
    try:
        audio = voice.synthesize(INTERRUPT)
        finished = perf_counter_ns()
    finally:
        hook.run = run
        if retry:
            backend.force = False
    if len(times) != 2:
        raise RuntimeError("Cancellation did not reach the measured inference")
    return dict(stale=len(audio), call_ms=(times[1] - times[0]) / 1e6,
                idle_ms=(finished - times[0]) / 1e6, delay_ms=delay_ms, forced_retry=retry)


def cancel_probe(work, arm):
    from .cases import TREATMENTS

    voice = initialize(work, arm)
    recovery = "Fresh paper is on the shelf."
    expected = audio_hash(voice.synthesize(recovery))
    events = []
    for delay, forced in [*((d, False) for d in DELAYS_MS), *([(10, True)] if arm in TREATMENTS else [])]:
        row = interrupt(voice, delay, forced)
        row["recovered"] = audio_hash(voice.synthesize(recovery)) == expected
        events.append(row)
    extra = {}
    if arm in TREATMENTS:
        backend = voice.tts._load().sess
        for key, forced in (("normal", False), ("forced_retry", True)):
            backend.force = forced
            started, cpu = perf_counter_ns(), process_time_ns()
            result = voice.synthesize(INTERRUPT)
            extra[key] = dict(cpu_ms=(process_time_ns() - cpu) / 1e6, wall_ms=(perf_counter_ns() - started) / 1e6,
                              fallback=backend.events[-1]["fallback"], samples=len(result))
            if not len(result) or (forced and extra[key]["fallback"] != "forced"):
                raise RuntimeError("Missing fallback probe")
        backend.force = False
    return dict(events=events, retry_cost=extra)


def recognize(files):
    import numpy as np
    import soxr
    from benchmark_spoken_reasoning import ASR_REVISION, ASR_WEIGHTS, recognition

    if ASR_REVISION != WHISPER_REVISION or ASR_WEIGHTS != WHISPER_SHA:
        raise ValueError("The independent recognizer changed")
    recognizer = recognition()
    heard = {}
    for path, checksum in files:
        with np.load(path) as record:
            audio = record["rendered"]
        if audio_hash(audio) != checksum:
            raise ValueError("Changed returned waveform")
        transcript = recognizer.transcribe(soxr.resample(audio, RATE, 16000))
        heard[checksum] = transcript.text
        if len(heard) % 20 == 0:
            print("ASR", len(heard), "/", len(files), flush=True)
    return heard
