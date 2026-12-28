from __future__ import annotations

import os
import sys
from importlib.metadata import version
from threading import get_native_id
from time import perf_counter_ns, process_time_ns

from .study import PLAN, ROWS, WORKERS, encode, prior, require_slot, starts, turns


def run(index):
    require_slot()
    from scripts.synthesis_first_audio_v7.render import runtime
    from scripts.synthesis_first_audio_v8.probes import CANCEL, interrupt
    from scripts.synthesis_first_audio_v8.render import construct, prepare
    from scripts.synthesis_first_audio_v8.traces import development

    from scripts.synthesis_first_audio_v9.stream import ObservedLoop

    worker = list(starts())[index]
    if worker["id"] != index:
        raise ValueError("Unexpected V9 worker")
    launch = int(os.environ["SYNTHESIS_V6_START_NS"])

    def elapsed():
        return (perf_counter_ns() - launch) / 1e6

    info = worker | dict(main=get_native_id(), imports_ms=elapsed(), completed=0, interruptions=[])
    try:
        versions = {name: version(name) for name in prior.REFERENCE["versions"]}
        if versions != prior.REFERENCE["versions"]:
            raise RuntimeError("Changed speech dependencies")
        traces = development()
        before = elapsed()
        raw = construct()
        info.update(construction_ms=elapsed() - before, versions=versions)
        if raw.voice != prior.PLAN["warm"]["voice"] or raw.speed != prior.PLAN["warm"]["speed"]:
            raise ValueError("V9 startup voice changed")
        arm = worker["arm"]
        with prepare(raw, "I" if arm == "W" else arm) as (speaker, scheduler, renderer, warm_ms):
            speaker.warm()
            if raw.calls != 1 or not raw._ready:
                raise ValueError("V9 requires exactly one warm call")
            info.update(warm_thread=raw.call_thread, warm_ms=warm_ms, **runtime(raw, "A"))
            with ObservedLoop(speaker, scheduler, raw, arm) as loop, ROWS.open("ab") as stream:
                info.update(setup_ms=elapsed(), setup_cpu_ms=process_time_ns() / 1e6)
                for job in turns(worker):
                    trace = traces[job["case"]]
                    calls = raw.calls
                    row = loop.run(job, trace)
                    start_ms = (row.pop("start_ns") - launch) / 1e6
                    end_cpu = row.pop("end_cpu_ns") / 1e6
                    if not job["position"]:
                        first_trace, first_phrase = trace, row["phrases"][0]
                        info.update(
                            cold_ms=start_ms + row["first_nonquiet_ms"], cold_cpu_ms=end_cpu,
                            cold_render_ms=start_ms + row["render_ms"], first_wait_ms=start_ms - info["setup_ms"],
                            scheduler=first_phrase["scheduler"], worker=first_phrase["worker"],
                        )
                        for key in ("setup_ms", "setup_cpu_ms", "warm_ms", "cold_ms", "cold_cpu_ms", "cold_render_ms"):
                            row[key] = info[key]
                    row["calls"] = raw.calls - calls
                    stream.write(encode(row))
                    stream.flush()
                    info["completed"] += 1
                    if job["position"] == 2:
                        info.update(primary_ms=elapsed(), primary_cpu_ms=process_time_ns() / 1e6)
                info.update(timed_ms=elapsed(), timed_cpu_ms=process_time_ns() / 1e6)
                if worker["pair"] in PLAN["probes"]["after_all_turns_in_pairs"]:
                    for mode in CANCEL["modes"]:
                        event = interrupt(raw, speaker, scheduler, renderer, mode, first_trace, first_phrase)
                        info["interruptions"].append(event)
        info.update(elapsed_ms=elapsed(), process_cpu_ms=process_time_ns() / 1e6)
    except BaseException as error:
        info["failure"] = type(error).__name__
        raise
    finally:
        with WORKERS.open("ab") as ledger:
            ledger.write(encode(info))


if __name__ == "__main__":
    run(int(sys.argv[1]))
