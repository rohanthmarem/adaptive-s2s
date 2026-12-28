from __future__ import annotations

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from importlib.metadata import version
from threading import get_native_id
from time import perf_counter_ns, process_time_ns

from .study import PLAN, REFERENCE, ROOT, ROWS, WORKERS, encode, require_slot, starts, turns


def construct():
    from inkling_duplex.speech import KokoroOnnxVoice
    from inkling_duplex.synthesis_fourier import VOICES, VOICE_HASH, verify_accelerate, verify_asset
    from scripts.synthesis_first_audio_v6.study import PLAN as bundles

    class MeteredVoice(KokoroOnnxVoice):
        calls = 0

        def synthesize(self, text, style=None):
            self.entered_ns = perf_counter_ns()
            self.call_thread = get_native_id()
            self.last_style = style
            self.calls += 1
            if self.calls == 1 and (text != PLAN["warm"]["text"] or style is not None):
                raise ValueError("Expected only the ordinary startup phrase")
            return super().synthesize(text, style=style)

    directory = ROOT / bundles["current"]
    voices = (ROOT / bundles["bundle"]).parent / VOICES
    verify_accelerate(directory)
    verify_asset(voices, VOICE_HASH)
    return MeteredVoice(cpu_threads=PLAN["limits"]["ort"], cpu_bundle=directory, voices_path=voices)


@contextmanager
def prepare(raw, arm):
    from inkling_duplex.synthesis_prepared import prepared_voice
    from scripts.synthesis_first_audio_v7.session import prepare as baseline

    if arm == "L":
        with baseline(raw, arm) as prepared:
            yield raw, prepared.pool, prepared.pool, prepared.warm_ms
    elif arm == "I":
        with prepared_voice(raw) as speaker, ThreadPoolExecutor(1, thread_name_prefix="inkling-tts") as pool:
            yield speaker, pool, speaker._worker.pool, speaker._worker.warm_ms
    else:
        raise ValueError("Unknown V8 condition")


def run(index):
    require_slot()
    from scripts.synthesis_first_audio_v7.render import runtime

    from .probes import CANCEL, PROFILE, attribute, interrupt
    from .stream import StreamingLoop
    from .traces import development

    worker = list(starts())[index]
    if worker["id"] != index:
        raise ValueError("Unexpected process")
    launch = int(os.environ["SYNTHESIS_V6_START_NS"])

    def elapsed():
        return (perf_counter_ns() - launch) / 1e6

    info = worker | dict(
        main=get_native_id(), imports_ms=elapsed(), completed=0, interruptions=[], attribution=[],
    )
    try:
        versions = {name: version(name) for name in REFERENCE["versions"]}
        if versions != REFERENCE["versions"]:
            raise RuntimeError("Changed speech dependencies")
        traces = development()
        before = elapsed()
        raw = construct()
        info.update(construction_ms=elapsed() - before, versions=versions)
        if raw.voice != PLAN["warm"]["voice"] or raw.speed != PLAN["warm"]["speed"]:
            raise ValueError("Unexpected warm voice")
        with prepare(raw, worker["arm"]) as (speaker, scheduler, renderer, warm_ms):
            speaker.warm()
            if raw.calls != 1 or not raw._ready:
                raise ValueError("Wrong warm count")
            info.update(warm_thread=raw.call_thread, warm_ms=warm_ms, **runtime(raw, "A"))
            with StreamingLoop(speaker, scheduler, raw) as loop, ROWS.open("ab") as stream:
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
                info.update(timed_ms=elapsed(), timed_cpu_ms=process_time_ns() / 1e6)
                if worker["pair"] in PLAN["probes"]["after_all_timed_turns_in_pairs"]:
                    for mode in CANCEL["modes"]:
                        event = interrupt(raw, speaker, scheduler, renderer, mode, first_trace, first_phrase)
                        info["interruptions"].append(event)
                    reverse = (worker["pair"] // 9 + int(worker["arm"] == "I")) % 2
                    for mode in PROFILE["modes"][::-1 if reverse else 1]:
                        info["attribution"].append(attribute(raw, mode))
        info.update(elapsed_ms=elapsed(), process_cpu_ms=process_time_ns() / 1e6)
    except BaseException as error:
        info["failure"] = type(error).__name__
        raise
    finally:
        with WORKERS.open("ab") as ledger:
            ledger.write(encode(info))


if __name__ == "__main__":
    run(int(sys.argv[1]))
