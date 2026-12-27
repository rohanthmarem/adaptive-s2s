from __future__ import annotations

import hashlib
import json
import os
import resource
import sys
from pathlib import Path
from threading import Timer
from time import perf_counter_ns, process_time_ns
from types import SimpleNamespace

from .bundle import MODES, SOURCE, VOICE_PATH, build, digest
from .study import CANCEL_TEXT, INTERRUPT_MS, SPLITS, THREADS, persist


def elapsed(start):
    return (perf_counter_ns() - start) / 1e6


def cpu_elapsed(start):
    return (process_time_ns() - start) / 1e6


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def initialize(bundle):
    launch = int(os.environ["SYNTHESIS_FAST_START_NS"])
    from inkling_duplex.speech import WARM_PHRASES, KokoroOnnxVoice

    start = perf_counter_ns()
    cpu = process_time_ns()
    voice = KokoroOnnxVoice(cpu_bundle=bundle, cpu_threads=THREADS, voices_path=VOICE_PATH)
    model = voice.tts._load()
    setup, setup_cpu = elapsed(start), cpu_elapsed(cpu)
    options = model.sess.get_session_options()
    if (model.sess.get_providers() != ["CPUExecutionProvider"] or options.intra_op_num_threads != THREADS
            or options.get_session_config_entry("session.intra_op.allow_spinning") != "0" or voice._contour):
        raise ValueError("Unexpected accelerator or session settings")
    start = perf_counter_ns()
    cpu = process_time_ns()
    first = voice.synthesize(WARM_PHRASES[0])
    first_ms, first_cpu = elapsed(start), cpu_elapsed(cpu)
    startup_ms, startup_cpu = elapsed(launch), process_time_ns() / 1e6
    return voice, first, dict(
        setup_wall_ms=setup, setup_cpu_ms=setup_cpu, cold_wall_ms=first_ms, cold_cpu_ms=first_cpu,
        launch_to_pcm_ms=startup_ms, launch_cpu_ms=startup_cpu, cold_peak_mib=peak(),
    )


def input_signature(calls, speed):
    import numpy as np

    signature = hashlib.sha256()
    for feed, duration in calls:
        if not np.array_equal(feed["speed"], np.array([speed], dtype=feed["speed"].dtype)):
            raise ValueError("The engine did not use the calibrated speed")
        values = feed if duration is None else feed | {"duration": duration}
        for key, data in sorted(values.items()):
            signature.update(f"{key} {data.dtype} {data.shape}".encode())
            signature.update(data.tobytes())
    return signature.hexdigest()


def render(voice, prompt):
    import numpy as np

    voice.voice = prompt.voice
    style = SimpleNamespace(speed=prompt.speed)
    model = voice.tts._load()
    run = model.sess.run
    clips, calls = [], []

    def observe(outputs, inputs):
        result = run(outputs, inputs)
        calls.append((inputs, result[1] if model.has_timings else None))
        return result

    model.sess.run = observe
    try:
        start = perf_counter_ns()
        cpu = process_time_ns()
        for i, phrase in enumerate(prompt.phrases):
            samples = voice.synthesize(phrase, style)
            if i == 0:
                first_wall, first_cpu = elapsed(start), cpu_elapsed(cpu)
            clips.append(samples)
        wall, total_cpu = (elapsed(start), cpu_elapsed(cpu)) if len(clips) > 1 else (first_wall, first_cpu)
    finally:
        model.sess.run = run
    if len(calls) < len(clips):
        raise ValueError("A phrase did not reach the backend")
    active = np.flatnonzero(np.abs(clips[0]) > 0.001)
    if not len(active):
        raise ValueError("No detectable first phrase")
    speed = voice.tts.engine_speed(prompt.speed, prompt.voice)
    timing = dict(
        first_wall_ms=first_wall, first_cpu_ms=first_cpu, full_wall_ms=wall, full_cpu_ms=total_cpu,
        first_audible_ms=first_wall + int(active[0]) / 24, samples=sum(map(len, clips)),
        first_samples=len(clips[0]), engine_speed=speed, graph_calls=len(calls),
        signature=input_signature(calls, speed), graph_reports_duration=model.has_timings,
    )
    return clips, timing


def interrupt(voice, delay_ms):
    session = voice.tts._load().sess
    original = session.run
    stamps = []

    def cancel():
        stamps.append(perf_counter_ns())
        voice.cancel()
        stamps.append(perf_counter_ns())

    def timed(*args, **kwargs):
        timer = Timer(delay_ms / 1000, cancel)
        timer.start()
        try:
            return original(*args, **kwargs)
        finally:
            timer.cancel()
            timer.join()

    session.run = timed
    try:
        audio = voice.synthesize(CANCEL_TEXT, SimpleNamespace(speed=0.94))
        done = perf_counter_ns()
    finally:
        session.run = original
    if len(stamps) != 2:
        raise RuntimeError("Cancellation did not occur during one model invocation")
    return dict(delay_ms=delay_ms, stale_samples=len(audio), idle_ms=(done - stamps[0]) / 1e6,
                call_ms=(stamps[1] - stamps[0]) / 1e6)


def run(bundle, directory, job):
    import numpy as np
    from inkling_duplex.speech import WARM_PHRASES

    voice, first, setup = initialize(bundle)
    waves = {"cold": first}
    result = {"setup": setup}
    if job["kind"] == "cancel":
        result["interrupts"] = []
        for delay in INTERRUPT_MS:
            observation = interrupt(voice, delay)
            recovered = voice.synthesize(WARM_PHRASES[0])
            observation["own_recovery_exact"] = bool(np.array_equal(first.view("u4"), recovered.view("u4")))
            waves[f"recovery_{delay}"] = recovered
            result["interrupts"].append(observation)
    else:
        group = SPLITS[job["split"]][job["group"]]
        result["turns"] = {}
        for position in job["positions"]:
            clips, timing = render(voice, group[position])
            waves.update({f"{position}_{i}": clip for i, clip in enumerate(clips)})
            result["turns"][str(position)] = timing
    for wave in waves.values():
        if wave.dtype != np.float32 or wave.ndim != 1 or not wave.size or not np.isfinite(wave).all() or not wave.any():
            raise ValueError("Invalid returned PCM")
    setup["render_peak_mib"] = peak()
    np.savez(directory / "audio.npz", **waves)
    persist(directory / "metrics.json", result)


def main():
    if os.environ.get("SYNTHESIS_FAST_PARENT") != str(os.getppid()):
        raise SystemExit("Use the guarded synthesis_fast launcher")
    directory = Path(sys.argv[1])
    job = json.loads((directory / "job.json").read_text())
    bundles = Path(job["bundles"])
    if job["kind"] == "build":
        build(bundles, job["modes"])
    elif job["kind"] == "probe":
        from .probe import probe

        persist(directory / "metrics.json", probe(bundles / job["arm"] / "synthesis.dylib"))
    elif job["kind"] == "verify":
        from .bundle import verified_source

        verified_source()
        for arm in job["modes"]:
            result = json.loads((bundles / arm / "manifest.json").read_text())
            for name, field in (("kokoro.onnx", "graph_sha256"), ("synthesis.dylib", "library_sha256")):
                if digest(bundles / arm / name) != result[field]:
                    raise ValueError(f"Changed {name} in {arm} bundle")
        return
    elif job["kind"] in ("cancel", "block") and job["arm"] in ("control", *MODES):
        bundle = SOURCE if job["arm"] == "control" else bundles / job["arm"]
        run(bundle, directory, job)
    else:
        raise ValueError("Unknown job")


if __name__ == "__main__":
    main()
