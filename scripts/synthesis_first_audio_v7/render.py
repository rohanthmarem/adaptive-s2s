from __future__ import annotations

import os
import sys
from threading import get_native_id
from time import perf_counter_ns, process_time_ns

from .guard import PLAN, ROOT
from .study import ROWS, WORKERS, encode, require_slot, starts, turns


def construct(backend):
    from inkling_duplex.speech import KokoroOnnxVoice
    from inkling_duplex.synthesis_fourier import VOICES, VOICE_HASH, verify_accelerate, verify_asset
    from scripts.synthesis_first_audio_v6.study import PLAN as bundles

    manifest = ROOT / bundles["bundle"]
    threads = PLAN["limits"]["ort"]
    if backend == "C":
        return KokoroOnnxVoice(cpu_threads=threads, cpu_bundle=manifest)
    if backend != "A":
        raise ValueError("Unknown V7 backend")
    directory = ROOT / bundles["current"]
    verify_accelerate(directory)
    verify_asset(manifest.parent / VOICES, VOICE_HASH)
    return KokoroOnnxVoice(cpu_threads=threads, cpu_bundle=directory, voices_path=manifest.parent / VOICES)


def runtime(voice, backend):
    session = voice.tts._load().sess
    configured = session.get_session_options()
    resolved = getattr(voice.tts, "backend", "accelerate")
    if (resolved != {"A": "accelerate", "C": "fourier"}[backend] or getattr(voice.tts, "fallback_reason", None)
            or session.get_providers() != ["CPUExecutionProvider"]
            or configured.intra_op_num_threads != PLAN["limits"]["ort"]
            or configured.get_session_config_entry("session.intra_op.allow_spinning") != "0"):
        raise RuntimeError("Unregistered synthesis runtime")
    return dict(engine=resolved, providers=session.get_providers(),
                ort_intra=configured.intra_op_num_threads, ort_inter=configured.inter_op_num_threads)


def check_thread(preparation, arm, thread):
    main = get_native_id()
    if (thread == main or (preparation.warm_thread == thread) != (arm == "W")
            or (preparation.warm_thread == main) != (arm != "W")
            or (preparation.started_thread is None) != (arm == "L")
            or preparation.started_thread not in (None, thread)):
        raise ValueError("Wrong warmup or rendering thread")


def run(index):
    require_slot()
    from scripts.synthesis_first_audio_v6.render import interruption

    from .loop import Loop
    from .session import prepare

    worker = list(starts())[index]
    if worker["id"] != index:
        raise ValueError("Unexpected worker index")
    launch = int(os.environ["SYNTHESIS_V6_START_NS"])
    begin = perf_counter_ns()
    info = worker | dict(
        main_thread=get_native_id(), imports_ms=(begin - launch) / 1e6, interruptions=[], completed=0,
    )
    try:
        voice = construct(worker["backend"])
        info["construction_ms"] = (perf_counter_ns() - begin) / 1e6
        if voice.voice != PLAN["warm"]["voice"] or voice.speed != PLAN["warm"]["speed"]:
            raise RuntimeError("Warmup identity changed")
        with prepare(voice, worker["arm"]) as preparation:
            info.update(warm_thread=preparation.warm_thread, started_thread=preparation.started_thread,
                        warm_ms=preparation.warm_ms, **runtime(voice, worker["backend"]))
            with Loop(voice, preparation.pool) as loop, ROWS.open("ab") as stream:
                setup = (perf_counter_ns() - launch) / 1e6
                setup_cpu = process_time_ns() / 1e6
                info.update(setup_ms=setup, setup_cpu_ms=setup_cpu)
                first = None
                for job in turns(worker):
                    row = loop.run(job)
                    before = (row.pop("start_ns") - launch) / 1e6
                    end_cpu = row.pop("end_cpu_ns") / 1e6
                    if first is None:
                        first = row["sha256"]
                        info.update(thread=row["thread"], cold_ms=before + row["first_nonquiet_ms"],
                                    cold_render_ms=before + row["render_ms"], cold_cpu_ms=end_cpu,
                                    first_wait_ms=before - setup)
                        for key in ("setup_ms", "setup_cpu_ms", "cold_ms", "cold_cpu_ms", "cold_render_ms", "warm_ms"):
                            row[key] = info[key]
                    stream.write(encode(row))
                    stream.flush()
                    info["completed"] += 1
                    check_thread(preparation, worker["arm"], row["thread"])
                    if row["thread"] != info["thread"]:
                        raise RuntimeError("Synthesis thread replaced")
                if worker["group"] == PLAN["cancellation"]["group"]:
                    for mode in PLAN["cancellation"]["modes"]:
                        event = interruption(voice, preparation.pool, loop.replies, loop.request, mode, first)
                        info["interruptions"].append(event)
        info["elapsed_ms"] = (perf_counter_ns() - launch) / 1e6
        info["process_cpu_ms"] = process_time_ns() / 1e6
    except BaseException as exc:
        info["failure"] = type(exc).__name__
        raise
    finally:
        with WORKERS.open("ab") as ledger:
            ledger.write(encode(info))


if __name__ == "__main__":
    run(int(sys.argv[1]))
