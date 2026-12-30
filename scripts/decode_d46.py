from __future__ import annotations

import argparse
import json
import os
import resource
import signal
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

from scripts import decode_d45 as serial
from scripts.reasoning_audio_repair.common import check_id, encoded, require, sha
from scripts.reasoning_audio_repair.weight_header import unique


PLAN = Path("experiments/decode/d46/plan.json")
OUTPUT = serial.ROOT / "out/decode/d46"
ORDER = ("reference", "sealed", "sealed", "reference")
CHECKS = ("checkpoint", "checkpoint_layout", "reference_pin", "tensors", "bytes")


def protocol():
    raw = PLAN.read_bytes()
    require(raw == subprocess.check_output(["git", "show", "HEAD:" + str(PLAN)], stdin=subprocess.DEVNULL),
            "uncommitted_registration")
    spec = json.loads(raw, object_pairs_hook=unique)
    anchor, baseline = serial.protocol()
    require(spec["study"] == "D46" and tuple(spec["order"]) == ORDER and spec["d45_sha256"] == anchor
            and spec["input_pcm_sha256"] == serial.prior.SMOKE
            and spec["guard"] == json.loads(serial.PLAN.read_bytes())["guard"], "registration")
    for name, digest in spec["sources"].items():
        path = serial.ROOT / name
        require(path.resolve() == path and path.is_relative_to(serial.ROOT)
                and sha(path.read_bytes()) == digest, "changed_source")
    return sha(raw), anchor, baseline


def receipt(name, digest, root):
    path = Path(name).absolute()
    require(path.name == "model.json" and path.parent.parent == root and path.resolve(strict=True) == path
            and path.is_file() and path.stat().st_size <= 2**20, "receipt_path")
    raw = path.read_bytes()
    require(sha(raw) == check_id(digest), "receipt_digest")
    return raw


def audit(stage, original, arm, table):
    serial.exact(stage, original, ("context",))
    loader = stage["loader"]
    require(loader["limit_restored"] is True and loader["cache_limit_bytes"] == serial.prior.CACHE_BYTES,
            "cache_limit")
    comparison = loader["comparison"]
    serial.exact(comparison, original["loader"]["comparison"], CHECKS)
    digests = stage["digests"]
    require(type(digests) is list and len(digests) == comparison["tensors"] == 335
            and all(check_id(d) for d in digests) and (table is None or digests == table), "table_changed")
    raw = encoded(digests)
    require(stage["digest_table_bytes"] == len(raw) <= 24 * 1024 and stage["digest_table_sha256"] == sha(raw)
            and stage["checkpoint_hash_ns"] > 0 and stage["checkpoint_bytes"] == 1_746_942_600, "table_proof")
    reference = arm == "reference"
    require(stage["cpu_reference_payload_bytes"] == (1_746_882_752 if reference else 0)
            and stage["cpu_reference_postcast_bytes"] == (comparison["bytes"] if reference else 0),
            "reference_route")
    return digests


def history(args, plan, anchor, baseline):
    require(len(args.after) < len(ORDER), "schedule_complete")
    raw = receipt(args.d45, args.reference_sha256, serial.OUTPUT)
    expected = serial.reference(raw, args, anchor, baseline)
    proof = json.loads(raw, object_pairs_hook=unique)
    original = proof["stages"]
    require(proof["external_guard_required"] is True and original["listen"]["cue"]["tick_source"] == "stream"
            and original["decode"]["loader"]["limit_restored"] is True
            and proof["published_after_recognition_ns"] > 0, "d45_publication")
    previous, table, rows = args.reference_sha256, None, []
    for index, (name, digest) in enumerate(args.after):
        row = json.loads(receipt(name, digest, OUTPUT), object_pairs_hook=unique)
        link = {
            "study": "D46", "plan_sha256": plan, "previous_sha256": previous, "status": "matched",
            "d45_sha256": args.reference_sha256, "external_guard_required": True,
            "index": index, "arm": ORDER[index], "mode": "complete", "replay": False,
        }
        serial.exact(row, link, link)
        serial.exact(row["signature"], expected, serial.REQUEST + serial.IDENTITY + serial.AUDIO)
        serial.exact(row["stages"]["listen"], original["listen"], ("runtime",))
        table = audit(row["stages"]["decode"], original["decode"], row["arm"], table)
        require(row["elapsed_ns"] == clocks(row), "changed_clocks")
        rows.append(row)
        previous = digest
    return expected, original, previous, table, rows


def decoder(job, row, lock):
    row["launch_ns"] = perf_counter_ns()
    job.update(stage="decode", owner=os.getpid(), group=os.getpgrp(), lock=lock)
    with subprocess.Popen(
        [sys.executable, "-B", "-m", "scripts.decode_d46_stage"],
        cwd=serial.ROOT, pass_fds=(lock,), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ) as child:
        try:
            raw, _ = child.communicate(encoded(job))
        except BaseException:
            child.kill()
            child.wait()
            raise
        row.update(exit_code=child.returncode, reaped_ns=perf_counter_ns())
    result = json.loads(raw, object_pairs_hook=unique)
    row.update(result["report"])
    if child.returncode or "error" in result or row["pid"] != child.pid:
        row["error"] = result.get("error", "StageFailure")
        raise RuntimeError("D46 decode stopped")
    return result["handoff"]


def clocks(info):
    decode = info["stages"]["decode"]
    comparison = decode["loader"]["comparison"]
    recognition = info["stages"]["listen"]["recognized_ns"]
    published = recognition + info["published_after_recognition_ns"]
    return {
        "published_from_start": published - info["started_ns"],
        "published_from_admission": published - info["admitted_ns"],
        "published_from_recognition": info["published_after_recognition_ns"],
        "internal_nonzero_from_recognition": info["after_recognition_ns"]["first_nonzero_pcm"],
        "language_setup": decode["language_setup_ns"],
        "decoder_cpu": decode["process_cpu_ns"],
        "checkpoint_hash": decode["checkpoint_hash_ns"],
        "reference": comparison["reference_ns"],
        "load_and_compare": comparison["load_and_compare_ns"],
    }


def comparison(first, second, prep):
    a, b = (first, second) if first["arm"] == "reference" else (second, first)
    require((a["arm"], b["arm"]) == ("reference", "sealed"), "pair_order")
    left, right = clocks(a), clocks(b)
    delta = {key: left[key] - right[key] for key in left}
    gain = delta["published_from_recognition"]
    return {
        "reference_minus_sealed_ns": delta,
        "initial_reference_ns": prep,
        "uses_if_prep_charged_separately": prep // gain + 1 if gain > 0 else None,
    }


def execute(args, info, expected, original, table, lock):
    stages = info["stages"]

    def run(name, job):
        if name != "decode":
            return serial.stage(name, job, info, lock)
        serial.exact(stages["listen"], original["listen"], ("runtime",))
        inputs = job | {"arm": info["arm"], "digests": table if info["arm"] == "sealed" else None}
        stages[name] = {}
        text = decoder(inputs, stages[name], lock)
        audit(stages[name], original[name], info["arm"], table)
        return text

    serial.pipeline(args, expected, info, run)
    heard = stages["listen"]
    info["startup_ns"] = heard["recognized_ns"] - heard["recognition_ns"] - info["admitted_ns"]
    info["elapsed_ns"] = clocks(info)


def main(argv=None):
    started = perf_counter_ns()
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--file", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--d45", type=Path, required=True)
    cli.add_argument("--d45-sha256", dest="reference_sha256", required=True)
    cli.add_argument("--after", nargs=2, action="append", metavar=("RECEIPT", "SHA256"), default=[])
    cli.set_defaults(mode="complete", replay=False)
    args = cli.parse_args(argv)
    require(os.environ.get("MLX_ENABLE_TF32") == "0" and "mlx.core" not in sys.modules, "fresh_process")
    args.file = args.file.expanduser().resolve(strict=True)
    args.out = args.out.expanduser().absolute()
    require(args.out.resolve() == args.out and args.out.parent == OUTPUT, "output_path")
    os.chdir(serial.ROOT)
    sys.path[:0] = [str(serial.ROOT / "src"), str(serial.ROOT / "scripts")]
    from guard_spoken_reasoning import environment, preflight
    from scripts.local_gpu import acquire_gpu

    plan, anchor, baseline = protocol()
    expected, original, previous, table, rows = history(args, plan, anchor, baseline)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    info = {
        "study": "D46", "mode": "complete", "replay": False, "plan_sha256": plan,
        "index": len(rows), "arm": ORDER[len(rows)], "d45_sha256": args.reference_sha256,
        "previous_sha256": previous, "started_ns": started, "status": "stopped", "stages": {},
        "external_guard_required": True, "playback": False,
    }

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    prior = signal.signal(signal.SIGTERM, stop)
    try:
        preflight()
        os.environ.update(environment())
        with acquire_gpu("D46 isolated public speech") as lock:
            info["admitted_ns"] = perf_counter_ns()
            execute(args, info, expected, original, table, lock.fileno())
        if len(rows) % 2:
            info["pair"] = comparison(rows[-1], info, rows[0]["elapsed_ns"]["reference"])
        info["status"] = "matched"
    except BaseException as exc:
        info["error"] = type(exc).__name__
        raise SystemExit("D46 stopped") from None
    finally:
        signal.signal(signal.SIGTERM, prior)
        children = resource.getrusage(resource.RUSAGE_CHILDREN)
        info.update(
            wall_ns=perf_counter_ns() - started, coordinator_cpu_ns=process_time_ns(),
            children_cpu_ns=round((children.ru_utime + children.ru_stime) * 1e9),
        )
        raw = encoded(info) + b"\n"
        with (args.out / "model.json").open("xb") as stream:
            stream.write(raw)
    print(json.dumps({"status": info["status"], "sha256": sha(raw), "wall_ns": info["wall_ns"]}))


if __name__ == "__main__":
    main()
