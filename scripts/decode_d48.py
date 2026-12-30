from __future__ import annotations

import argparse
import gc
import os
import resource
import signal
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns, thread_time_ns

from scripts import decode_d47 as paced
from scripts.decode_d47 import registration as prior_contract
from scripts.decode_d48_lane import CAPACITY, Lane
from scripts.reasoning_audio_repair.common import ROOT, encoded, require, sha, write_once


PLAN = Path("experiments/decode/d48/plan.json")
PROTOCOL = PLAN.with_name("protocol.json")
PROTOCOL_SHA = "761450429c9057b6ded08dbaa56a52f8a13cc04bc5eebcfbbb9b883db3b0487f"
PRIOR = paced.PLAN.with_name("result.json")
PRIOR_SHA = "f83f21fe0601ae2bbb1930903381522459a70e9e43d88e7e287b367ec2871b76"
OUTPUT = ROOT / "out/decode/d48"


def registration():
    from scripts import decode_d45_results as audit
    from scripts import decode_d48_metrics as metrics

    raw = audit.read(PLAN)
    require(raw == subprocess.check_output(["git", "show", "HEAD:" + str(PLAN)], stdin=subprocess.DEVNULL),
            "uncommitted_seal")
    seal = audit.parse(raw)
    audit.match(seal, study="D48", protocol_sha256=PROTOCOL_SHA, d47_sha256=PRIOR_SHA,
                max_combined_mib=paced.CAP_BYTES // 1024**2, playback=False)
    for name, digest in seal["sources"].items():
        require(sha(audit.read(Path(name))) == digest, "changed_source")
    policy, earlier = audit.read(PROTOCOL), audit.read(PRIOR)
    require(sha(policy) == PROTOCOL_SHA and sha(earlier) == PRIOR_SHA, "changed_registration")
    spec, history = audit.parse(policy), audit.parse(earlier)
    audit.match(spec, study="D48", order=list(metrics.ORDER), pairs_serial_worker=list(map(list, metrics.PAIRS)),
                mode="preview", playback=False)
    audit.match(spec["runtime"], max_inflight_including_executing=CAPACITY, max_combined_mib=6144)
    contract = prior_contract()
    audit.match(history, study="D47", plan_sha256=contract.plan, matched=True, public_inputs=1,
                turns=7, order=spec["prior"]["order"], **{k: spec["identity"][k] for k in (
                    "generated_count", "sample_rate", "samples", "pcm_sha256", "signature_sha256",
                )})
    require(history["signature_sha256"] == contract.signature and len(history["evidence"]) == 7
            and len(history["summary"]["warm"]) == 6 and spec["input"]["pcm_sha256"] == paced.d42.SMOKE,
            "d47_authority")
    contract.plan = sha(raw)
    return contract


def capture(source, load, payload, expected, trace, *, now=perf_counter_ns, wait=None):
    from scripts.decode_d47_clock import capture as listen

    start = now()
    lane = Lane(trace["arm"], load, expected, trace, now=now)
    try:
        trace["asr_setup_ns"] = now() - start
        paced.checkpoint(trace["memory"], "asr_loaded")
        options = {} if wait is None else {"wait": wait}
        origin, transcript = listen(source, lane, payload, expected, trace, now=now, **options)
    finally:
        lane.close()
    lane.relative(origin)
    return origin, transcript


def turn(session, streams, payload, trace, contract, folder, admitted, previous):
    from decode_live_asr_gamma.pipeline import StreamingASR

    from scripts import decode_d48_metrics as metrics

    cpu, foreground = process_time_ns(), thread_time_ns()
    start = perf_counter_ns()
    origin, transcript = capture(session.agent.source, lambda: StreamingASR.load(**streams),
                                 payload, paced.d42.SMOKE, trace)
    trace["setup_to_capture_ns"] = origin - start
    trace["admitted_to_capture_ns"] = origin - admitted
    if previous:
        require(trace["lane"]["words_sha256"] == previous["lane"]["words_sha256"], "changed_alignment")
    paced.checkpoint(trace["memory"], "asr_closed")
    trial, prompt, pcm = paced.measure(session, transcript, trace, origin)
    trace["turn_wall_ns"] = perf_counter_ns() - start
    trace["turn_cpu_ns"] = process_time_ns() - cpu
    trace["foreground_thread_cpu_ns"] = thread_time_ns() - foreground
    signature = paced.verify_delivery(trace, trial, prompt, pcm, contract)
    if previous:
        require(trace["delivery"]["audio"]["segments"] == previous["delivery"]["audio"]["segments"],
                "changed_segments")
    paced.save_wave(folder, trace, signature, pcm)
    row, _ = metrics.observation(trace, paced.timings(trace, signature), paced.d42.SMOKE)
    trace["verified_ns"] = perf_counter_ns() - origin
    return row


def serve(agent, streams, payload, contract, folder, report, admitted):
    import mlx.core as mx

    from inkling_duplex.sentence_preview import OnsetKokoro, OnsetSession
    from scripts import decode_d45_stage as stage
    from scripts import decode_d48_metrics as metrics
    from scripts import v6_call as calls
    from scripts.v6_sentence_preview_record import voice_runtime

    voice_runtime()
    require(stage.verify_voice() == contract.runtime, "voice_runtime")
    start = perf_counter_ns()
    voice = OnsetKokoro(cpu_bundle=calls.KOKORO, cpu_threads=1)
    rows = []
    with OnsetSession(agent.generator, agent.vocab, voice) as session:
        session.agent = agent
        session.warm()
        report["voice_warm_ns"] = perf_counter_ns() - start
        gc.collect()
        baseline = paced.checkpoint(report["memory"], "before_turns", mx=mx)
        for index, arm in enumerate(metrics.ORDER):
            trace = {"index": index, "mode": "preview", "arm": arm, "memory": {}}
            report["runs"].append(trace)
            first = report["runs"][0] if index else None
            rows.append(turn(session, streams, payload, trace, contract, folder, admitted, first))
            trace["released_streams"] = agent.generator.released
            require(trace["released_streams"] == index + 1, "language_stream_count")
            gc.collect()
            active = paced.checkpoint(trace["memory"], "after_turn", mx=mx)
            trace["retained_mlx_delta_bytes"] = active - baseline
            require(active <= baseline + paced.d42.CACHE_BYTES, "retained_activations")
    report["summary"] = metrics.summary(rows)
    report["signature_sha256"] = contract.signature
    report["first_admitted_to_ready_ns"] = report["runs"][0]["admitted_to_capture_ns"] + rows[0]["ns"]["capture_to_ready"]


def run(path, folder, report, admitted):
    from scripts.reasoning_audio_repair.slim_pilot import bind

    require(paced.registration is prior_contract, "prior_registration")
    with bind(paced, "registration", registration), bind(paced, "serve", serve):
        paced.run(path, folder, report, admitted)


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    path = args.file.expanduser().resolve(strict=True)
    out = args.out.expanduser().absolute()
    require(out == OUTPUT / "pace" and out.resolve() == out, "d48_output")
    require(os.environ.get("MLX_ENABLE_TF32") == "0" and "mlx" not in sys.modules, "fresh_precision")
    os.chdir(ROOT)
    sys.path[:0] = [str(ROOT / name) for name in (
        "src", "scripts", "out/e2v_study/lib", "out/encoder_v6/lib", "out/encoder_v6/apple_inference/lib",
    )]
    from guard_spoken_reasoning import environment, preflight

    from scripts.local_gpu import acquire_gpu

    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    report = {
        "study": "D48", "status": "stopped", "playback": False, "external_guard_required": True,
        "memory": {}, "runs": [], "promotion": False, "live_latency_claim": False, "quality_claim": False,
        "protocol_sha256": PROTOCOL_SHA, "d47_sha256": PRIOR_SHA,
    }

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, stop)
    start = perf_counter_ns()
    try:
        preflight()
        os.environ.update(environment())
        with acquire_gpu("D48 bounded ASR intake"), TemporaryDirectory(dir=out) as tmp:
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
        raise SystemExit("D48 stopped") from None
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
