from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import resource
import signal
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns

from scripts import decode_d42 as prior


ROOT = Path(__file__).resolve().parents[1]
PLAN = Path("experiments/decode/d45/plan.json")
ATTEMPTS = prior.PLAN.with_name("attempts.json")
OUTPUT = ROOT / "out/decode/d45"
REQUEST = (
    "input_pcm_sha256", "prompt_sha256", "speech_sha256", "code", "token_sha256",
    "generated_count", "prompt_tokens", "input_samples", "limited", "incomplete", "status",
)
AUDIO = ("pcm_sha256", "samples", "rate")
IDENTITY = ("asr_sha256", "text_sha256", "sentence_sha256", "eligible")
ORDER = ("whole", "whole", "split", "preview", "preview", "split", "whole")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def exact(observed, expected, keys):
    for key in keys:
        value = observed[key]
        if type(value) is not type(expected[key]) or value != expected[key]:
            raise ValueError(f"D45 mismatch {key}")


def options(argv):
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--file", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--mode", choices=("complete", "early"), default="complete")
    cli.add_argument("--replay", action="store_true")
    cli.add_argument("--reference", type=Path)
    cli.add_argument("--reference-sha256")
    args = cli.parse_args(argv)
    linked = args.replay or args.mode == "early"
    if args.replay and args.mode != "complete":
        cli.error("Replay is complete only")
    if linked != bool(args.reference) or linked != bool(args.reference_sha256):
        cli.error("Only replay and early require --reference and --reference-sha256")
    return args


def protocol():
    raw = PLAN.read_bytes()
    if raw != subprocess.check_output(["git", "show", "HEAD:" + str(PLAN)], stdin=subprocess.DEVNULL):
        raise ValueError("Uncommitted D45 registration")
    spec = json.loads(raw)
    if (
        spec["study"] != "D45" or tuple(spec["early_order"]) != ORDER
        or spec["input_pcm_sha256"] != prior.SMOKE
    ):
        raise ValueError("Unexpected D45 protocol")
    for name, digest in spec["sources"].items():
        path = ROOT / name
        if not path.is_relative_to(ROOT) or path.resolve() != path or sha(path.read_bytes()) != digest:
            raise ValueError("Changed D45 source")
    data = ATTEMPTS.read_bytes()
    if sha(data) != spec["d42_attempts_sha256"]:
        raise ValueError("Changed D42 aggregate")
    stream = json.loads(data)["stream"]
    baseline = {k: stream["request"][k] for k in REQUEST} | {k: stream["audio"][k] for k in AUDIO}
    if (
        baseline["input_pcm_sha256"] != prior.SMOKE or baseline["rate"] != 24000
        or baseline["status"] != "candidate" or baseline["limited"] or baseline["incomplete"]
    ):
        raise ValueError("Missing D42 stream anchor")
    return sha(raw), baseline


def reference(raw, args, plan, baseline):
    if sha(raw) != args.reference_sha256:
        raise ValueError("Changed D45 reference")
    previous = json.loads(raw)
    if (
        previous["study"] != "D45" or previous["plan_sha256"] != plan
        or previous["status"] != "matched" or previous["mode"] != "complete"
        or previous["replay"] is not (args.mode == "early")
    ):
        raise ValueError("Wrong D45 reference")
    row = previous["signature"]
    exact(row, baseline, REQUEST + AUDIO)
    if (
        not isinstance(row["sentence_sha256"], list) or not row["sentence_sha256"]
        or any(not re.fullmatch("[0-9a-f]{64}", value)
               for value in (row["asr_sha256"], row["text_sha256"], *row["sentence_sha256"]))
        or type(row["eligible"]) is not bool or (args.mode == "early" and not row["eligible"])
    ):
        raise ValueError("Missing or unsafe D45 text approval")
    return baseline | {k: row[k] for k in IDENTITY}


def stage(name, inputs, info, lock):
    row = info["stages"][name] = {"launch_ns": perf_counter_ns()}
    job = inputs | {"stage": name, "owner": os.getpid(), "group": os.getpgrp(), "lock": lock}
    with subprocess.Popen(
        [sys.executable, "-B", "-m", "scripts.decode_d45_stage"],
        cwd=ROOT, pass_fds=(lock,), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ) as child:
        try:
            raw, _ = child.communicate(json.dumps(job, allow_nan=False).encode())
        except BaseException:
            child.kill()
            child.wait()
            raise
        row.update(exit_code=child.returncode, reaped_ns=perf_counter_ns())
    result = json.loads(raw)
    row.update(result["report"])
    if child.returncode or "error" in result or row["pid"] != child.pid:
        row["error"] = result.get("error", "StageFailure")
        raise RuntimeError("Stopped at failed D45 stage")
    return result["handoff"]


def write_audio(folder, blob, expected, info):
    import numpy as np
    import soundfile as sf

    from scripts import v6_attention_reply as app

    raw = base64.b64decode(blob, validate=True)
    if len(raw) != expected["samples"] * 4 or sha(raw) != expected["pcm_sha256"]:
        raise ValueError("Changed PCM handoff")
    with TemporaryDirectory(dir=folder) as tmp:
        wav = Path(tmp) / "reply.wav"
        sf.write(wav, np.frombuffer(raw, "<f4"), 24000, subtype="FLOAT")
        if info["mode"] == "complete":
            timing = {
                "delivery": info["stages"]["synthesize"]["delivery"],
                "rate": 24000, "samples": expected["samples"],
            }
            record = app.audio_record(wav, timing, info["stages"]["decode"]["request"])
            if not record or record["pcm_sha256"] != expected["pcm_sha256"]:
                raise ValueError("Unverified complete delivery")
        else:
            pcm, rate = sf.read(wav, dtype="float32")
            if rate != 24000 or pcm.ndim != 1 or app.pcm_sha256(pcm) != expected["pcm_sha256"]:
                raise ValueError("Unverified preview delivery")
        os.link(wav, folder / "reply.wav")


def pipeline(args, expected, info, run):
    stages = info["stages"]
    transcript = run("listen", {"file": str(args.file), "replay": args.replay})
    heard = stages["listen"]
    cue = heard["cue"]
    if cue["tick_source"] != ("replay" if args.replay else "stream"):
        raise ValueError("Changed AMI listener order")
    exact(cue, expected, ("input_pcm_sha256", "input_samples", "speech_sha256", "code"))
    if "asr_sha256" in expected:
        exact(cue, expected, ("asr_sha256",))
    body = run("decode", {
        "transcript": transcript, "cue": cue, "mode": args.mode, "expected": expected, "order": ORDER,
    })
    decoded = stages["decode"]
    if decoded["loader"]["limit_restored"] is not True:
        raise ValueError("Missing D42 cache reset")
    request = decoded["request"]
    signature = cue | request
    exact(signature, expected, REQUEST)
    if "text_sha256" in expected:
        exact(signature, expected, IDENTITY)
    if args.mode == "complete":
        blob = run("synthesize", {
            "text": body, "identity": {k: request[k] for k in IDENTITY[1:]}, "expected": expected,
        })
        spoken = stages["synthesize"]
        origin = heard["recognized_ns"]
        setup = decoded["decode_start_ns"] - origin
        info["after_recognition_ns"] = {
            "decode_start": setup,
            "first_token": setup + round(request["first_token_s"] * 1e9),
            "offer": setup + round(request["first_phrase_s"] * 1e9),
            "first_nonzero_pcm": spoken["synthesis_start_ns"] - origin
            + round(spoken["delivery"]["first_nonzero_pcm_s"] * 1e9),
        }
    else:
        blob, spoken = body, decoded
        runs = decoded["runs"]
        if [r["mode"] for r in runs] != list(ORDER):
            raise ValueError("Incomplete early comparison")
        for row in runs:
            if (
                row["status"] != "accepted"
                or row["audio"]["pcm"] != expected["pcm_sha256"]
                or row["audio"]["frames"] != expected["samples"]
                or row["audio"]["first_nonzero_ready_ns"] < row["decision_ns"]
            ):
                raise ValueError("Unverified early comparison")
            exact(cue | row["decoder"], expected, REQUEST + IDENTITY)
    exact(spoken, heard, ("runtime",))
    exact(spoken, expected, ("samples", "pcm_sha256"))
    info["signature"] = {k: signature[k] for k in REQUEST + IDENTITY} | {
        "rate": 24000, "samples": spoken["samples"], "pcm_sha256": spoken["pcm_sha256"],
    }
    write_audio(args.out, blob, expected, info)
    info["published_after_recognition_ns"] = perf_counter_ns() - heard["recognized_ns"]


def main(argv=None):
    args = options(argv)
    if os.environ.get("MLX_ENABLE_TF32") != "0" or "mlx.core" in sys.modules:
        raise RuntimeError("Launch fresh with MLX_ENABLE_TF32=0")
    args.file = args.file.expanduser().resolve(strict=True)
    args.out = args.out.expanduser().absolute()
    if args.out.resolve() != args.out or args.out.parent != OUTPUT:
        raise ValueError("Use a new directory immediately under out/decode/d45")
    os.chdir(ROOT)
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
    from guard_spoken_reasoning import environment, preflight

    from scripts.local_gpu import acquire_gpu

    started = perf_counter_ns()
    plan, expected = protocol()
    if args.reference:
        path = args.reference.absolute()
        if path.resolve() != path or path.parent.parent != OUTPUT or path.name != "model.json":
            raise ValueError("Expected D45 model.json")
        expected = reference(path.read_bytes(), args, plan, expected)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    info = {
        "study": "D45", "mode": args.mode, "replay": args.replay, "plan_sha256": plan,
        "reference_sha256": args.reference_sha256, "stages": {}, "status": "stopped",
        "started_ns": started, "external_guard_required": True, "playback": False,
    }

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        preflight()
        os.environ.update(environment())
        with acquire_gpu("D45 isolated public speech") as lock:
            info["admitted_ns"] = perf_counter_ns()
            pipeline(args, expected, info, lambda name, job: stage(name, job, info, lock.fileno()))
            heard = info["stages"]["listen"]
            info["startup_ns"] = heard["recognized_ns"] - heard["recognition_ns"] - info["admitted_ns"]
        info["status"] = "matched"
    except BaseException as exc:
        info["error"] = type(exc).__name__
        raise SystemExit("D45 stopped") from None
    finally:
        signal.signal(signal.SIGTERM, previous)
        children = resource.getrusage(resource.RUSAGE_CHILDREN)
        info.update(
            wall_ns=perf_counter_ns() - started, coordinator_cpu_ns=process_time_ns(),
            children_cpu_ns=round((children.ru_utime + children.ru_stime) * 1e9),
        )
        with (args.out / "model.json").open("xb") as file:
            receipt = (json.dumps(info, allow_nan=False, indent=2) + "\n").encode()
            file.write(receipt)
    print(json.dumps({"status": info["status"], "sha256": sha(receipt), "wall_ns": info["wall_ns"]}))


if __name__ == "__main__":
    main()
