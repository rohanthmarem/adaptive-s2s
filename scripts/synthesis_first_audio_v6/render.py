from __future__ import annotations

import hashlib
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import perf_counter_ns, process_time_ns
from types import SimpleNamespace

from .guard import write
from .study import BLOCK, OUTPUT, PERIOD_NS, PLAN, ROOT, ROWS, encode, require_slot, schedule


def load_voice(backend):
    from inkling_duplex.speech import KokoroOnnxVoice
    from inkling_duplex.synthesis_fourier import (
        VOICES, VOICE_HASH, verify_accelerate, verify_asset,
    )

    manifest = ROOT / PLAN["bundle"]
    if backend == "A":
        directory = ROOT / PLAN["current"]
        verify_accelerate(directory)
        verify_asset(manifest.parent / VOICES, VOICE_HASH)
        voice = KokoroOnnxVoice(cpu_threads=4, cpu_bundle=directory, voices_path=manifest.parent / VOICES)
    elif backend == "C":
        voice = KokoroOnnxVoice(cpu_threads=4, cpu_bundle=manifest)
    else:
        raise ValueError("Expected a registered backend")
    voice.warm()
    session = voice.tts._load().sess
    if (not voice._ready or session.get_providers() != ["CPUExecutionProvider"]
            or session.get_session_options().intra_op_num_threads != 4):
        raise RuntimeError("Uncontrolled production speaker")
    return voice


def style_for(speed):
    return SimpleNamespace(speed=speed) if speed is not None else None


def wave_hash(data):
    return hashlib.sha256(memoryview(data)).hexdigest()


def exercise(voice, tts, reply, request, row):
    import numpy as np

    from inkling_duplex.interruption import ClipKey

    from .speaker import Speaker

    kind, name, speed, text = PLAN["fixtures"][row["case"]]
    voice.voice = name
    speaker = Speaker(voice, tts, early=row["arm"] in ("B", "D"))
    turn = speaker.start(ClipKey(row["case"], row["repeat"], 0, 0), style=style_for(speed), trim=row["trim"])
    if not turn.authorize():
        raise RuntimeError("Release refused")
    nonquiet = 10 ** (PLAN["measurement"]["nonquiet_dbfs"] / 10)
    first = audible = None
    blocks = []
    late = dropped = 0
    tick = row["phase_ms"] * 1_000_000
    timer = Event()

    def deliver():
        turn.deliver(request, lambda source, current: text)
        return perf_counter_ns(), process_time_ns()

    started = perf_counter_ns()
    cpu = process_time_ns()
    running = reply.submit(deliver)
    while not running.done() or audible is None:
        if running.done():
            running.result()
            if turn.handed == turn.queued:
                raise ValueError("Speaker completed without nonquiet samples")
        if tick > 6_000_000_000:
            raise RuntimeError("First transfer or suffix exceeded the deadline")
        due = started + tick
        timer.wait(max(0.0, (due - perf_counter_ns()) / 1e9))
        buffer = np.empty(BLOCK, np.float32)
        n = speaker.transfer(buffer)
        actual = perf_counter_ns()
        late = max(late, actual - due)
        missed = max(0, (actual - due) // PERIOD_NS)
        dropped += missed
        tick += PERIOD_NS * (1 + missed)
        if not n:
            continue
        if first is None:
            first = actual
        if audible is None and float(np.dot(buffer, buffer)) >= BLOCK * nonquiet:
            audible = actual
        blocks.append(buffer[:n])

    finished, ended_cpu = running.result()
    while turn.handed < turn.queued:
        buffer = np.empty(BLOCK, np.float32)
        n = speaker.transfer(buffer)
        if n <= 0:
            raise RuntimeError("Pending audio could not drain")
        blocks.append(buffer[:n])
    audio = np.concatenate(blocks)
    history = turn.cancel()
    if (not turn.done or turn.failed or history != text or turn.handed != len(audio)
            or not np.isfinite(audio).all() or speaker.transfer(buffer) or buffer.any()):
        raise ValueError("Unfinished or corrupted delivery")
    digest = wave_hash(audio)
    if not row["repeat"] and row["arm"] in ("A", "C"):
        with (OUTPUT / f"{row['case']}-{row['arm']}.f32").open("xb") as stream:
            stream.write(memoryview(audio))
    return row | dict(
        kind=kind, voice=name, style_speed=speed, engine_speed=voice.tts.engine_speed(speed or 1, name),
        early=turn.early, samples=len(audio), sha256=digest, stalls=turn.stalls,
        first_ready_ms=(turn.first_ready_ns - started) / 1e6, first_transfer_ms=(first - started) / 1e6,
        first_nonquiet_ms=(audible - started) / 1e6, render_ms=(finished - started) / 1e6,
        cpu_ms=(ended_cpu - cpu) / 1e6, max_late_ms=late / 1e6, missed_ticks=dropped,
    )


class RunTrace:
    def __init__(self, voice, target):
        import onnxruntime as ort

        session = voice.tts._load().sess
        self.session = getattr(session, "vocoder", None) or getattr(session, "utterance", session)
        self.code = ort.InferenceSession.run.__code__
        self.target = target
        self.began = Event()
        self.calls = []
        self.native = []

    def observe(self, frame, event, arg):
        if frame.f_code is not self.code or frame.f_locals.get("self") is not self.session:
            return
        now = perf_counter_ns()
        if event == "call":
            self.calls.append([now, None])
            if len(self.calls) == self.target:
                self.began.set()
        elif event == "return":
            self.calls[-1][1] = now
        elif getattr(arg, "__name__", None) == "run":
            if event == "c_call":
                self.native.append([now, None])
            elif event in ("c_return", "c_exception") and self.native:
                self.native[-1][1] = now


def interruption(voice, tts, reply, request, mode, expected):
    import numpy as np

    from inkling_duplex.interruption import ClipKey

    from .speaker import Speaker

    config = PLAN["cancellation"]
    _, name, speed, text = PLAN["fixtures"][config["probe_case"]]
    voice.voice = name
    speaker = Speaker(voice, tts, early=mode != "during_first")
    turn = speaker.start(ClipKey(0, 0, 0, 0), style=style_for(speed))
    turn.authorize()
    trace = RunTrace(voice, 1 if mode == "during_first" else 2)
    block = np.empty(BLOCK, np.float32)
    tts.submit(sys.setprofile, trace.observe).result()
    try:
        task = reply.submit(turn.deliver, request, lambda source, current: text)
        reached = trace.began.wait(3)
        if mode == "suffix_after_transfer":
            speaker.transfer(block)
        if reached:
            trigger = trace.calls[trace.target - 1][0] + config["delay_ms"] * 1_000_000
            Event().wait(max(0.0, (trigger - perf_counter_ns()) / 1e9))
        pending = turn.queued
        handed = turn.handed
        turn.hold()
        muted = not speaker.transfer(block) and not block.any()
        start = perf_counter_ns()
        spoken = turn.cancel()
        stopped = perf_counter_ns()
        task.result(timeout=3)
        released = perf_counter_ns()
    finally:
        tts.submit(sys.setprofile, None).result()

    muted = muted and not speaker.transfer(block) and not block.any()
    _, name, speed, text = PLAN["fixtures"][config["recovery_case"]]
    voice.voice = name
    recovery = speaker.start(ClipKey(1, 1, 0, 0), style=style_for(speed))
    recovery.authorize()
    recovery.deliver(request, lambda source, current: text)
    buffer = np.empty(recovery.queued, np.float32)
    n = speaker.transfer(buffer)
    recovered = n == len(buffer) and wave_hash(buffer) == expected and recovery.cancel() == text
    span = trace.calls[trace.target - 1] if reached else (None, None)
    active = reached and span[1] is not None and span[0] <= start < span[1]
    native = any(a <= start < b for a, b in trace.native if b is not None)
    proper_stage = pending == 0 if mode == "during_first" else pending > 0 and turn.early
    proper_handoff = handed == (BLOCK if mode == "suffix_after_transfer" else 0)
    return dict(
        mode=mode, in_run=active, c_run_spans=len(trace.native), in_c_run=native,
        phase_ok=proper_stage, handoff_ok=proper_handoff, muted=muted, history=spoken, recovered=recovered,
        queued=pending, handed=handed, stale=turn.handed - handed, call_ms=(stopped - start) / 1e6,
        released_ms=(released - start) / 1e6,
        verified=bool(active and (native or not trace.native) and proper_stage and proper_handoff and muted
                      and spoken == "" and recovered and turn.handed == handed),
    )


def run(repeat, backend):
    require_slot()
    import numpy as np

    from inkling_duplex.endpoint_audio import EndpointAudio

    jobs = [row for row in schedule() if row["repeat"] == repeat and row["backend"] == backend]
    if len(jobs) != 2 * len(PLAN["fixtures"]):
        raise ValueError("Incomplete or unexpected job")
    voice = load_voice(backend)
    cold_ms = (perf_counter_ns() - int(os.environ["SYNTHESIS_V6_START_NS"])) / 1e6
    request = EndpointAudio.capture(np.full(512, 0.01, np.float32), "Explain that.", ())
    session = voice.tts._load().sess
    evidence = dict(
        backend=getattr(voice.tts, "backend", "accelerate"),
        fallback=getattr(voice.tts, "fallback_reason", None), cold_ms=cold_ms, interruptions=[],
        providers=session.get_providers(), intra_op=session.get_session_options().intra_op_num_threads,
        inter_op=session.get_session_options().inter_op_num_threads,
    )
    with ThreadPoolExecutor(1) as tts, ThreadPoolExecutor(1) as reply, ROWS.open("ab") as stream:
        expected = None
        for row in jobs:
            result = exercise(voice, tts, reply, request, row)
            stream.write(encode(result))
            stream.flush()
            if row["arm"] == backend and row["case"] == PLAN["cancellation"]["recovery_case"]:
                expected = result["sha256"]
        if repeat == 0:
            for mode in PLAN["cancellation"]["probes"]:
                event = interruption(voice, tts, reply, request, mode, expected)
                evidence["interruptions"].append(event)
                print("V6 cancellation", backend, mode, event["verified"], flush=True)
    write(OUTPUT / f"{repeat}-{backend}.json", evidence)
    print("V6 warm block", repeat, backend, len(jobs), flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
