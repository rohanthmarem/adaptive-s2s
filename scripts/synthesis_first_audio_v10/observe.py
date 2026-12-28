from __future__ import annotations

import json
import os
import resource
import sys
from time import monotonic_ns, perf_counter_ns, process_time_ns
from unittest.mock import patch

from .eligibility import Opportunity, Snapshot
from .study import OUTPUT, ORDER, PREPARED, evidence, mask, require_worker, write


def instrument(worker, decoder):
    class TimedRecord(worker.Record):
        def __init__(self, *args):
            super().__init__(*args)
            self.observation = Opportunity()
            self.pending = None
            self.consumed = 0

        def create_stream(self, **kwargs):
            stream = super().create_stream(**kwargs)
            update = stream.update_transcription

            def returning(*args, **options):
                result = update(*args, **options)
                if not self.stopping:
                    if self.pending is not None:
                        raise ValueError("Multiple native partials per push")
                    self.pending = Snapshot.partial(result.lines)
                return result

            stream.update_transcription = returning
            return stream

        def publish(self, stop, taker, t):
            super().publish(stop, taker, t)
            self.observation.frame(stop, self.quiet)

        def receipt(self, audio, trace):
            base = super().receipt(audio, trace)
            if self.observation.returned is None:
                self.observation.finish(None, monotonic_ns())
            record = self.observation.receipt()
            if (self.pending is not None or len(record["partial_returns"]) != base["partials"]
                    or self.consumed != trace["consumed"]):
                raise ValueError("Incomplete partial accounting")
            return base | {"observation": record}

    class TimedTurn(worker.MeasuredTurn):
        def push(self, audio16):
            super().push(audio16)
            self.record.consumed += len(audio16)
            if self.record.pending is not None:
                self.record.observation.partial(self.record.pending, self.record.consumed)
                self.record.pending = None

    class TimedASR(worker.SharedASR):
        def recognition(self, *args, **kwargs):
            speech = super().recognition(*args, **kwargs)
            at = monotonic_ns()
            decoder.current.observation.finish(Snapshot.endpoint(speech), at)
            return speech

    return patch.multiple(worker, Record=TimedRecord, MeasuredTurn=TimedTurn, SharedASR=TimedASR)


def redact(result, key):
    endpoints, drops = result["endpoints"], result["abandoned"]
    all_turns = endpoints + drops
    if (result["invalid_words"] or result["cache"] or result["calls"]
            or any(not t["ordered"] or t["native_errors"] or t["trace"]["error"]
                   or t["trace"]["draining"] or not t["schedule_matches"] for t in all_turns)
            or any(t["fallback"] or t["repeat"] or not t["retired"] or t["trace"]["status"] != "ok"
                   or t["trace"]["received"] != t["trace"]["consumed"]
                   or t["stop"] - t["last_voice"] != 19 * 512 for t in endpoints)
            or any(t["trace"]["status"] != "cancelled" for t in drops)):
        raise ValueError("Invalid terminal, fallback or PCM order")
    state = [
        result["id"], result["pcm"], result["silero"], result["text_sha256"], result["timing_sha256"],
        result["counts"], result["positions"], result["unfinished"],
        [[t["trace"][k] for k in ("status", "received")] for t in all_turns],
        [[t[k] for k in ("first", "stop", "last_voice", "output", "fallback", "repeat")] for t in endpoints],
    ]
    return {
        "window": mask(key, result["id"]), "parity": mask(key, state),
        "partial_parity": mask(key, [t["partial_digest"] for t in all_turns]),
        "samples": result["samples"], "frames": len(result["arrival"]),
        "cpu_ms": result["cpu"], "wall_ms": result["wall"], "unfinished": result["unfinished"],
        "callbacks_max_ms": max(result["callback"]), "arrival_max_ms": max(result["arrival"]),
        "endpoints": [t["ms"] for t in endpoints], "abandoned": len(drops),
        "partials": sum(t["partials"] for t in all_turns),
        "revisions": sum(t["revisions"] for t in all_turns),
        "partial_counts": [t["partials"] for t in all_turns], "threads": result["threads"],
        "unconsumed": sum(t["trace"]["received"] - t["trace"]["consumed"] for t in drops),
        "observations": [t["observation"] for t in all_turns if "observation" in t],
    }


def observe(index):
    require_worker(index)
    key = bytes.fromhex(os.environ.pop("SYNTHESIS_V10_MASK"))
    origin = int(os.environ["SYNTHESIS_V6_START_NS"])

    from decode_live_asr_gamma.cadence_paired import protocol

    sys.addaudithook(protocol.exclude)
    from decode_live_asr_gamma import cadence_paired_exploratory as original
    from decode_live_asr_gamma.cadence import cohort, plan, run, worker
    from decode_live_asr_gamma.cadence_paired import panel
    from decode_live_asr_gamma.empty.design import SPEC

    block, arm = ORDER[index]
    home = original.PREPARE
    if home.resolve(strict=True) != PREPARED.resolve(strict=True):
        raise ValueError("Unexpected panel location")
    with (
        patch.multiple(plan, LOCK=original.LOCK),
        patch.multiple(run, PRIVATE=original.PRIVATE, ROOT=original.ROOT),
        patch.multiple(panel, ROOT=original.ROOT, PANEL=original.PANEL),
        patch.multiple(cohort, HOME=home, PANEL=original.PANEL, load=panel.load, validate=panel.validate),
    ):
        rows, totals = run.runtime("paired")
    if totals != evidence()["panel"]:
        raise ValueError("Changed AMI cohort")
    waves = {
        row["id"]: worker.np.fromfile(home / (row["id"] + ".pcm"), dtype="<i2").astype(worker.np.float32) / 32768.0
        for row in rows if row["block"] == block
    }
    worker.torch.set_num_threads(1)
    worker.torch.set_num_interop_threads(1)
    root = worker.native.select("stock", worker.previous.assets.API)
    model = worker.previous.StreamingASR.load()
    adapter = worker.StreamingAdapter(model)
    try:
        fallback = worker.session.Whisper(run.whisper_path())
        voice = worker.SileroStream()
        warmup = worker.previous.warm(adapter, fallback, voice)
        decoder = model.decoder = worker.MeasuredDecoder(model.decoder)
        ready = perf_counter_ns()
        journal = OUTPUT / f"{index}.jsonl"
        with journal.open("x") as stream:
            for row in rows:
                if row["block"] != block:
                    continue
                audio = waves[row["id"]]
                if arm == "tap":
                    with instrument(worker, decoder):
                        result = worker.measured(adapter, decoder, fallback, voice, "stock", row, audio)
                else:
                    result = worker.measured(adapter, decoder, fallback, voice, "stock", row, audio)
                stream.write(json.dumps(redact(result, key), allow_nan=False) + "\n")
                stream.flush()
    finally:
        adapter.close()
    runtime = worker.native.loaded("stock", root)
    if runtime != SPEC["runtime"]:
        raise ValueError("Unexpected native implementation")
    write(OUTPUT / f"{index}.json", {
        "block": block, "arm": arm, "runtime": runtime, "warmup": warmup, "adapter": adapter.counts,
        "journal_sha256": worker.source.digest(journal), "ready_ms": (ready - origin) / 1e6,
        "threads": worker.thread_count.threads(), "peak_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        "process_cpu_ms": process_time_ns() / 1e6, "process_wall_ms": (perf_counter_ns() - origin) / 1e6,
    })


if __name__ == "__main__":
    observe(int(sys.argv[1]))
