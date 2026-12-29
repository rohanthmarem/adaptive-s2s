from __future__ import annotations

import gc
import hashlib
import math
import os
import random
import resource
import sys
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean, median
from threading import get_native_id
from time import perf_counter_ns, process_time_ns

from scripts.decode_d20 import complete_voice

TEXTS = (
    "I can stay with you for a minute.",
    "Would it help to go through that together?",
    "Take your time. We can wait until you feel ready.",
    "You found a quieter place to work, and that sounds like a relief.",
    "I've got the note right here.",
    "Let's start with the first page. What did you want to change?",
    "You can put the smaller box on the bottom shelf.",
    "That sounds exciting! What are you looking forward to most?",
    "Is the appointment on Tuesday or Thursday?",
    "We could take a short break before we try the next part.",
    "That's a lot to keep track of. I can write it down.",
    "I hear you. Which step would you like me to explain again?",
)
ORDER = ("AB", "BA", "BA", "AB", "BA", "AB", "AB", "BA", "AB", "BA", "BA", "AB")
JOBS = tuple((pair, arm) for pair, arms in enumerate(ORDER) for arm in arms)
RATE = 24000
PHASES = ("fresh", "reopened")


def require(condition, name):
    if not condition:
        raise ValueError(name)


def schedule(pair, phase):
    require(type(pair) is int and 0 <= pair < len(TEXTS), "pair")
    shift = PHASES.index(phase)
    return tuple((pair + shift + offset) % len(TEXTS) for offset in (0, 4, 8))


def fingerprint(samples):
    import numpy as np

    require(
        samples.ndim == 1 and samples.dtype == np.float32 and samples.size
        and np.isfinite(samples).all(),
        "PCM format",
    )
    audible = np.flatnonzero(np.abs(samples) > 1e-4)
    require(audible.size, "silent reply")
    return {
        "frames": len(samples),
        "onset": int(audible[0]),
        "last": int(audible[-1]),
        "sha256": hashlib.sha256(samples.tobytes()).hexdigest(),
    }


def render(request, speaker, scheduler, index, start_ns):
    from inkling_duplex.speech import PhraseSynthesis

    phrase = TEXTS[index]
    events = []
    confirmed = []

    def publish(text, samples):
        events.append((perf_counter_ns(), process_time_ns(), text, samples))

    speech = PhraseSynthesis(scheduler, speaker.synthesize, publish, lambda: True, speaker.cancel)

    def submit(text, _elapsed):
        confirmed.append((perf_counter_ns(), process_time_ns()))
        return speech.submit(text)

    request.deliver(lambda turn, current: phrase, lambda: True, submit)
    speech.finish()
    require(len(events) == len(confirmed) == 1, "one complete publication")
    ready, cpu_end, published, audio = events[0]
    begin, cpu_start = confirmed[0]
    require(published == phrase and start_ns <= begin <= ready, "publication")
    return {
        "index": index,
        "ready_ms": (ready - begin) / 1e6,
        "cpu_ms": (cpu_end - cpu_start) / 1e6,
        "from_start_ms": (ready - start_ns) / 1e6,
        "pcm": fingerprint(audio),
    }


def session(pair, arm, phase, factory, request, thread_count):
    start, cpu = perf_counter_ns(), process_time_ns()
    raw = factory()
    cancellations = []
    owner = arm == "B"
    with complete_voice(raw, lambda: cancellations.append(True), owner=owner) as speaker:
        speaker.warm()
        warm = perf_counter_ns()
        with ThreadPoolExecutor(1, thread_name_prefix="inkling-tts") as scheduler:
            turns = [
                render(request, speaker, scheduler, index, start)
                for index in schedule(pair, phase)
            ]
            threads = thread_count()
            speaker.cancel()
    duration = perf_counter_ns() - start
    process = process_time_ns() - cpu
    require(cancellations == [True], "session invalidation")
    warm_thread, *renders = raw.calls
    require(len(renders) == 3 and len(set(renders)) == 1, "render thread changed")
    require((warm_thread == renders[0]) == owner, "wrong warm thread")
    require((warm_thread == get_native_id()) != owner, "warm owner")
    return {
        "phase": phase,
        "turns": turns,
        "same_thread": owner,
        "threads": threads,
        "startup_ms": (warm - start) / 1e6,
        "session_wall_ms": duration / 1e6,
        "session_cpu_ms": process / 1e6,
        "start_ns": start,
    }


def worker(pair, arm, launch_ns):
    require((pair, arm) in JOBS and type(pair) is int, "job")
    require(sys.platform == "darwin" and 0 < launch_ns <= perf_counter_ns(), "launch")
    require(os.environ.get("ONNX_PROVIDER") == "CPUExecutionProvider", "CPU only")
    bundle = Path("out/synthesis/accelerate").resolve()
    require(Path(os.environ["INKLING_KOKORO_CPU"]) == bundle, "bundle")
    import numpy as np

    from inkling_duplex.endpoint_audio import EndpointAudio
    from inkling_duplex.speech import KokoroOnnxVoice, OUTPUT_RATE
    from scripts.decode_live_asr_gamma.efficient.thread_count import threads

    require(OUTPUT_RATE == RATE, "output rate")
    engines = []

    class TracedVoice(KokoroOnnxVoice):
        def __init__(self):
            super().__init__(voice="af_heart", speed=1.0, cpu_threads=4)
            self.calls = []

        def warm(self):
            if self._ready:
                return
            super().warm()
            require(self._ready and self.tts.cpu_bundle == bundle and not self._contour, "warm")
            engine = self.tts._load().sess
            require(engine.get_providers() == ["CPUExecutionProvider"], "provider")
            require(engine.get_session_options().intra_op_num_threads == 4, "intra")
            engines.append(weakref.ref(engine))

        def synthesize(self, text, style=None):
            self.calls.append(get_native_id())
            return super().synthesize(text, style=style)

    request = EndpointAudio.capture(np.zeros(1280, dtype=np.float32), "Synthetic turn", [])
    sessions = []
    for position, phase in enumerate(PHASES):
        sessions.append(session(pair, arm, phase, TracedVoice, request, threads))
        gc.collect()
        require(len(engines) == position + 1 and all(ref() is None for ref in engines), "session lifetime")
    return {
        "pair": pair,
        "arm": arm,
        "sessions": sessions,
        "launch_ms": (sessions[0]["start_ns"] - launch_ns) / 1e6,
        "worker_ms": (perf_counter_ns() - launch_ns) / 1e6,
        "worker_cpu_ms": process_time_ns() / 1e6,
        "peak_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
    }


def number(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def validate(job, result):
    pair, arm = job
    require(type(result["pair"]) is int and (result["pair"], result["arm"]) == job, "job order")
    for field in ("launch_ms", "worker_ms", "worker_cpu_ms", "peak_mib"):
        require(number(result[field]), field)
    require(result["worker_ms"] >= result["launch_ms"] and result["peak_mib"] > 0, "worker")
    elapsed = result["launch_ms"]
    for phase, block in zip(PHASES, result["sessions"], strict=True):
        require(block["phase"] == phase and block["same_thread"] is (arm == "B"), "routing")
        require(type(block["threads"]) is int and block["threads"] >= 1, "threads")
        for field in ("startup_ms", "session_wall_ms", "session_cpu_ms"):
            require(number(block[field]), field)
        elapsed += block["session_wall_ms"]
        previous = block["startup_ms"]
        for index, turn in zip(schedule(pair, phase), block["turns"], strict=True):
            require(type(turn["index"]) is int and turn["index"] == index, "reply order")
            require(all(number(turn[k]) for k in ("ready_ms", "cpu_ms", "from_start_ms")), "turn time")
            require(previous + turn["ready_ms"] <= turn["from_start_ms"] + 1e-6, "clock order")
            require(turn["from_start_ms"] <= block["session_wall_ms"], "session clock")
            previous = turn["from_start_ms"]
            pcm = turn["pcm"]
            require(all(type(pcm[k]) is int for k in ("onset", "last", "frames")), "sample index")
            require(0 <= pcm["onset"] <= pcm["last"] < pcm["frames"], "nonquiet sample")
            digest = pcm["sha256"]
            require(type(digest) is str and len(digest) == 64 and bytes.fromhex(digest).hex() == digest, "digest")
    require(elapsed <= result["worker_ms"] + 1e-6, "worker clock")


def paired(jobs):
    require(len(jobs) == len(JOBS), "incomplete trial")
    for job, result in zip(JOBS, jobs, strict=True):
        validate(job, result)
    pairs = []
    for i in range(0, len(jobs), 2):
        a, b = sorted(jobs[i:i + 2], key=lambda r: r["arm"])
        for x, y in zip(a["sessions"], b["sessions"], strict=True):
            for left, right in zip(x["turns"], y["turns"], strict=True):
                require(left["pcm"] == right["pcm"], "PCM mismatch")
        pairs.append((a, b))
    return pairs


def p95(values):
    return sorted(values)[math.ceil(len(values) * 0.95) - 1]


def contrast(pairs):
    left, right = zip(*pairs, strict=True)
    deltas = [y - x for x, y in pairs]
    return {
        "n": len(pairs),
        "control": summary(left),
        "owner": summary(right),
        "delta": summary(deltas),
        "faster": sum(d < 0 for d in deltas),
    }


def summary(values):
    return {
        "mean": fmean(values), "p50": median(values), "p95": p95(values),
        "max": max(values), "sum": sum(values),
    }


def onset(turn, field="ready_ms"):
    return turn[field] + 1000 * turn["pcm"]["onset"] / RATE


def phase_metrics(blocks):
    stats = {
        key: contrast([(a[key], b[key]) for a, b in blocks])
        for key in ("startup_ms", "session_wall_ms", "session_cpu_ms", "threads")
    }
    stats["open_to_nonquiet_ms"] = contrast([
        (onset(a["turns"][0], "from_start_ms"), onset(b["turns"][0], "from_start_ms"))
        for a, b in blocks
    ])
    for name, positions in (("first", (0,)), ("steady", (1, 2))):
        turns = [(a["turns"][i], b["turns"][i]) for a, b in blocks for i in positions]
        stats[name] = {
            "ready_ms": contrast([(a["ready_ms"], b["ready_ms"]) for a, b in turns]),
            "nonquiet_ms": contrast([(onset(a), onset(b)) for a, b in turns]),
            "cpu_ms": contrast([(a["cpu_ms"], b["cpu_ms"]) for a, b in turns]),
        }
    return stats


def within(metric, key, factor):
    return metric["owner"][key] <= factor * metric["control"][key]


def score(jobs):
    pairs = paired(jobs)
    stats = {
        phase: phase_metrics([(a["sessions"][i], b["sessions"][i]) for a, b in pairs])
        for i, phase in enumerate(PHASES)
    }
    for key in ("worker_ms", "worker_cpu_ms", "peak_mib", "launch_ms"):
        stats[key] = contrast([(a[key], b[key]) for a, b in pairs])
    launched = [
        tuple(r["launch_ms"] + onset(r["sessions"][0]["turns"][0], "from_start_ms") for r in pair)
        for pair in pairs
    ]
    stats["launch_to_nonquiet_ms"] = contrast(launched)
    differences = [
        onset(b["sessions"][0]["turns"][0]) - onset(a["sessions"][0]["turns"][0])
        for a, b in pairs
    ]
    rng = random.Random(201926)
    means = sorted(fmean(rng.choices(differences, k=len(pairs))) for _ in range(5000))
    stats["first_delta_mean_ci95_ms"] = [means[124], means[4874]]
    checks = {
        "first_gain": fmean(differences) <= -100,
        "first_upper_bound": means[4874] <= -50,
        "launch": within(stats["launch_to_nonquiet_ms"], "mean", 1),
        "worker_cpu": within(stats["worker_cpu_ms"], "mean", 1.05),
        "worker_wall": within(stats["worker_ms"], "mean", 1.05),
        "peak": within(stats["peak_mib"], "max", 1.05),
    }
    for phase in PHASES:
        section = stats[phase]
        checks[phase] = (
            section["first"]["nonquiet_ms"]["delta"]["mean"] <= -100
            and within(section["first"]["nonquiet_ms"], "p95", 1)
            and within(section["open_to_nonquiet_ms"], "mean", 1.05)
            and all(
                within(section["steady"][key], clock, 1.05)
                for key in ("nonquiet_ms", "ready_ms", "cpu_ms") for clock in ("mean", "p95")
            )
        )
    return {
        "paired_turns": len(pairs) * 6, "metrics": stats, "checks": checks,
        "screen_pass": all(checks.values()), "promotion": False,
    }
