from __future__ import annotations

import gc
import os
import sys
from time import perf_counter_ns, process_time_ns

from scripts import decode_d47 as paced
from scripts import decode_d48 as lane
from scripts import decode_d49 as tiles
from scripts import decode_d49_seal as seal
from scripts.decode_d49 import inspect_engine
from scripts.reasoning_audio_repair.common import ROOT, require

from .audit import authority
from .clocks import graph_cost, measured
from .contract import BUILD, ORDER, OUTPUT, protocol
from .native import Meter, check_route, routed_voice


def cycle(agent, streams, payload, contract, folder, report, admitted, meter, trace, baseline):
    import mlx.core as mx

    from inkling_duplex.sentence_preview import OnsetKokoro, OnsetSession
    from scripts import v6_call as calls
    from scripts.reasoning_audio_repair.slim_pilot import bind

    tiled = trace["variant"] == "tiles"
    bundle = BUILD if tiled else seal.CONTROL
    require(calls.KOKORO.resolve() == seal.CONTROL and not meter.read(), "voice_crossover")
    trace["library_sha256"] = seal.binary(bundle / seal.LIBRARY)
    require(trace["library_sha256"] == (contract.candidate if tiled else seal.CONTROL_SHA), "changed_library")
    start, cpu = perf_counter_ns(), process_time_ns()
    voice = routed_voice(OnsetKokoro, meter, trace)(cpu_bundle=bundle, cpu_threads=1)
    voice.model_path = seal.CONTROL / "kokoro.onnx"
    with OnsetSession(agent.generator, agent.vocab, voice) as session:
        session.agent = agent
        try:
            session.warm()
        finally:
            trace["warm_ops"] = meter.read()
            trace["voice_warm_ns"] = perf_counter_ns() - start
            trace["voice_cpu_ns"] = process_time_ns() - cpu
        check_route(trace["variant"], -1, trace["warm_scope"], trace["warm_ops"])
        handle = inspect_engine(voice)
        gc.collect()
        if baseline is None:
            report["voice_warm_ns"] = trace["voice_warm_ns"]
            baseline = paced.checkpoint(report["memory"], "before_turns", mx=mx)
        first = report["runs"][0] if trace["index"] else None
        trace["graph"] = []
        with bind(agent, "generator", measured(agent.generator, trace["graph"])):
            row = lane.turn(session, streams, payload, trace, contract, folder, admitted, first)
        origin = admitted + trace["admitted_to_capture_ns"] + trace["request_ns"]
        for mark in trace["graph"]:
            mark[1:] = [stamp - origin for stamp in mark[1:]]
        delivery = trace["delivery"]
        graph_cost(trace["graph"], delivery["steps_ns"], delivery["work"][0]["issued_ns"])
        report["observations"].append(row)
        trace["released_streams"] = agent.generator.released
        require(trace["released_streams"] == trace["index"] + 1 and row["words_sha256"] == contract.control["words_sha256"]
                and row["offer_after"] == contract.control["offer_after"], "d48_identity")
        jobs = trace["jobs"]
        require(len(jobs) == len(contract.segments) and all(
            job["finished"] and not job["aborted"] and job["calls"] == 1 and job["frames"] == segment["frames"]
            for job, segment in zip(jobs, contract.segments, strict=True)
        ), "native_jobs")
        for slot, job in enumerate(jobs):
            ops = check_route(trace["variant"], slot, job["scope"], job["ops"])
            if tiled and slot == 0:
                require(ops["dimensions_sha256"] == contract.dimensions, "preview_operators")
        trace["disposal_begin_ns"] = perf_counter_ns() - admitted
    return handle, baseline


def run(report, start):
    require(paced.registration is lane.prior_contract and ORDER == seal.ORDER, "changed_harness")
    require(os.environ.get("MLX_ENABLE_TF32") == "0" and "mlx" not in sys.modules, "fresh_precision")
    sys.path[:0] = [str(ROOT / name) for name in (
        "src", "scripts", "out/e2v_study/lib", "out/encoder_v6/lib", "out/encoder_v6/apple_inference/lib",
    )]
    from guard_spoken_reasoning import environment, preflight
    from scripts.local_gpu import acquire_gpu
    from scripts.reasoning_audio_repair.slim_pilot import bind

    path = ROOT / protocol()["input"]["file"]
    require(path.resolve(strict=True) == path, "exposed_input")
    out = OUTPUT / "pace"
    report.update(memory={}, runs=[], playback=False, external_guard_required=True, promotion=False,
                  live_latency_claim=False, quality_claim=False, d48_sha256=seal.PRIOR_SHA)
    preflight()
    os.environ.update(environment())
    with acquire_gpu("D56 first preview screen"):
        admitted = perf_counter_ns()
        report["preflight_ns"] = admitted - start
        folder = out / "replies"
        folder.mkdir(mode=0o700)
        with (
            bind(tiles, "Meter", Meter),
            bind(tiles, "cycle", cycle),
            bind(paced, "registration", authority),
            bind(paced, "serve", tiles.serve),
        ):
            paced.run(path, folder, report, admitted)
