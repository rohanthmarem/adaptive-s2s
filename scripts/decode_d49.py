from __future__ import annotations

import argparse
import gc
import os
import resource
import signal
import sys
import weakref
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns

from scripts import decode_d47 as paced
from scripts import decode_d48 as lane
from scripts import decode_d49_seal as seal
from scripts.decode_d49_native import Meter
from scripts.reasoning_audio_repair.common import ROOT, encoded, require, sha, write_once


def measured_voice(base, meter, trace):
    class Voice(base):
        def render(self, work):
            job = {"preview": work.preview, "finished": False}
            trace["jobs"].append(job)
            try:
                super().render(work)
                job["finished"] = True
            finally:
                job.update(aborted=work.aborted.is_set(), thread_cpu_ns=work.cpu, wall_ns=work.end - work.start,
                           frames=sum(len(c.samples) for c in work.calls if c.samples is not None),
                           calls=len(work.calls), ops=meter.read())

    return Voice


def inspect_engine(voice):
    engine = voice._load().sess
    options = engine.get_session_options()
    require(engine.get_providers() == ["CPUExecutionProvider"] and options.intra_op_num_threads == 1
            and options.get_session_config_entry("session.intra_op.allow_spinning") == "0", "changed_session")
    return weakref.ref(engine)


def cycle(agent, streams, payload, contract, folder, report, admitted, meter, trace, baseline):
    import mlx.core as mx

    from inkling_duplex.sentence_preview import OnsetKokoro, OnsetSession
    from scripts import v6_call as calls

    tiled = trace["variant"] == "tiles"
    bundle = seal.BUILD if tiled else seal.CONTROL
    require(calls.KOKORO.resolve() == seal.CONTROL and not meter.read(), "voice_crossover")
    trace["library_sha256"] = seal.binary(bundle / seal.LIBRARY)
    require(trace["library_sha256"] == (contract.candidate if tiled else seal.CONTROL_SHA), "changed_library")
    start, cpu = perf_counter_ns(), process_time_ns()
    voice = measured_voice(OnsetKokoro, meter, trace)(cpu_bundle=bundle, cpu_threads=1)
    voice.model_path = seal.CONTROL / "kokoro.onnx"
    with OnsetSession(agent.generator, agent.vocab, voice) as session:
        session.agent = agent
        try:
            session.warm()
        finally:
            trace["warm_ops"] = meter.read()
            trace["voice_warm_ns"] = perf_counter_ns() - start
            trace["voice_cpu_ns"] = process_time_ns() - cpu
        require(len(trace["warm_ops"]) == (96 if tiled else 0), "warm_route")
        handle = inspect_engine(voice)
        gc.collect()
        if baseline is None:
            report["voice_warm_ns"] = trace["voice_warm_ns"]
            baseline = paced.checkpoint(report["memory"], "before_turns", mx=mx)
        first = report["runs"][0] if trace["index"] else None
        row = lane.turn(session, streams, payload, trace, contract, folder, admitted, first)
        report["observations"].append(row)
        trace["released_streams"] = agent.generator.released
        require(trace["released_streams"] == trace["index"] + 1 and row["words_sha256"] == contract.control["words_sha256"]
                and row["offer_after"] == contract.control["offer_after"], "d48_identity")
        jobs = trace["jobs"]
        require(len(jobs) == len(contract.segments) and all(
            job["finished"] and not job["aborted"] and job["calls"] == 1 and job["frames"] == segment["frames"]
            and len(job["ops"]) == (96 if tiled else 0)
            for job, segment in zip(jobs, contract.segments, strict=True)
        ), "native_jobs")
        trace["disposal_begin_ns"] = perf_counter_ns() - admitted
    return handle, baseline


def serve(agent, streams, payload, contract, folder, report, admitted):
    import mlx.core as mx

    from scripts import decode_d45_stage as stage
    from scripts.v6_sentence_preview_record import voice_runtime

    voice_runtime()
    require(stage.verify_voice() == contract.runtime, "voice_runtime")
    meter = Meter(contract.candidate)
    report.update(native_sha256=contract.native, candidate_sha256=contract.candidate, observations=[])
    baseline = None
    for i, variant in enumerate(seal.ORDER):
        trace = {
            "index": i, "mode": "preview", "arm": "worker", "variant": variant,
            "cycle_start_ns": perf_counter_ns() - admitted, "memory": {}, "jobs": [],
        }
        report["runs"].append(trace)
        cpu = process_time_ns()
        handle, baseline = cycle(agent, streams, payload, contract, folder, report, admitted, meter, trace, baseline)
        gc.collect()
        trace["disposed"] = handle() is None
        require(trace["disposed"] and not meter.read(), "voice_release")
        trace["disposal_end_ns"] = perf_counter_ns() - admitted
        active = paced.checkpoint(trace["memory"], "after_turn", mx=mx)
        trace["retained_mlx_delta_bytes"] = active - baseline
        require(active <= baseline + paced.d42.CACHE_BYTES, "retained_activations")
        trace["cycle_cpu_ns"] = process_time_ns() - cpu
        trace["cycle_end_ns"] = perf_counter_ns() - admitted
    report["signature_sha256"] = contract.signature
    report["first_admitted_to_ready_ns"] = (
        report["runs"][0]["admitted_to_capture_ns"] + report["observations"][0]["ns"]["capture_to_ready"]
    )


def run(path, folder, report, admitted):
    from scripts.reasoning_audio_repair.slim_pilot import bind

    require(paced.registration is lane.prior_contract, "previous_registration")
    with bind(paced, "registration", seal.registration), bind(paced, "serve", serve):
        paced.run(path, folder, report, admitted)


def main(argv=None):
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--file", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args(argv)
    path = args.file.expanduser().resolve(strict=True)
    out = args.out.expanduser().absolute()
    require(out == seal.OUTPUT / "pace" and out.resolve() == out, "d49_output")
    require(os.environ.get("MLX_ENABLE_TF32") == "0" and "mlx" not in sys.modules, "fresh_precision")
    os.chdir(ROOT)
    sys.path[:0] = [str(ROOT / name) for name in (
        "src", "scripts", "out/e2v_study/lib", "out/encoder_v6/lib", "out/encoder_v6/apple_inference/lib",
    )]
    from guard_spoken_reasoning import environment, preflight

    from scripts.local_gpu import acquire_gpu

    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    report = {
        "study": "D49", "status": "stopped", "playback": False, "external_guard_required": True,
        "memory": {}, "runs": [], "promotion": False, "live_latency_claim": False, "quality_claim": False,
        "protocol_sha256": seal.PROTOCOL_SHA, "d48_sha256": seal.PRIOR_SHA,
    }

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, stop)
    start = perf_counter_ns()
    try:
        preflight()
        os.environ.update(environment())
        with acquire_gpu("D49 paired voice tiles"), TemporaryDirectory(dir=out) as tmp:
            admitted = perf_counter_ns()
            report["preflight_ns"] = admitted - start
            folder = Path(tmp) / "replies"
            folder.mkdir(mode=0o700)
            run(path, folder, report, admitted)
            folder.rename(out / "replies")
        report["status"] = "matched"
    except BaseException as exc:
        report["error"] = type(exc).__name__
        frame = exc.__traceback__
        report["failure_lines"] = []
        while frame:
            name = Path(frame.tb_frame.f_code.co_filename).name
            if name.startswith("decode_d4") or name == "sentence_preview.py":
                report["failure_lines"].append([name, frame.tb_lineno])
            frame = frame.tb_next
        raise SystemExit("D49 stopped") from None
    finally:
        signal.signal(signal.SIGTERM, previous)
        children = resource.getrusage(resource.RUSAGE_CHILDREN)
        report["wall_ns"] = perf_counter_ns() - start
        report["process_cpu_ns"] = process_time_ns()
        report["children_cpu_ns"] = round((children.ru_utime + children.ru_stime) * 1e9)
        receipt = encoded(report) + b"\n"
        write_once(out / "model.json", receipt)
    print(encoded({"status": report["status"], "sha256": sha(receipt), "wall_ns": report["wall_ns"]}).decode())


if __name__ == "__main__":
    main()
