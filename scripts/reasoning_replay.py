import argparse
import math
import os
import signal
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from types import FunctionType

from scripts import reasoning_replay_common as proof
from scripts import reasoning_replay_lock as lock
from scripts import reasoning_softprefix as p97
from scripts import reasoning_softprefix_lock as old


require = proof.require
TRAINER = Path("scripts") / proof.WORKER


def request(meta, setup, until, preview_sha, job, start):
    plan = lock.plan()
    runtime = plan["runtime"]
    stop = min(int(until), start + runtime["max_attempt_seconds"]) - runtime["cleanup_seconds"]
    data = meta | {"job": job, "allocated": start, "stop": stop, "preview": preview_sha}
    proof.validate_request(plan, data, proof.read(p97.LEASE, setup["source"]), setup, meta["files"])
    return data


def command_for(folder, target, signature, version):
    job = signature["job"]
    names = sorted({Path(k).parts[0] for k in proof.UPLOAD} | {"source.json"})
    command = [
        "colab-pool", "run", "--account", "auto", "--gpu", "T4", "--session",
        "replay-" + job[:8], "--pip", "transformers==" + version,
    ]
    for name in names:
        command.extend(["--upload", f"{folder / name}:/content/{name}"])
    return command + [
        "--download", f"/content/results:{target}", "--download-on-fail", "--timeout",
        str(signature["stop"] - signature["allocated"]), str(folder / "colab_entry.py"),
        "--", "--job", job, "--study", proof.STUDY, "--source", old.fingerprint(signature),
    ]


def stage(folder, target, files, signature):
    from scripts import v6_frozen_job

    version = old.plan()["model"]["transformers"]
    command = v6_frozen_job.stage(
        folder, target, proof.STUDY, signature["job"], TRAINER, files, signature, version,
        signature["stop"] - signature["allocated"],
    )
    require(command == command_for(folder, target, signature, version), "Changed transport or launch policy")
    source = old.fingerprint(signature)
    proof.checked(target / "source.json", source)
    proof.checked(folder / "source.json", source)
    proof.bundle(folder, signature)
    return command


def vacant():
    for path in (lock.JOB, lock.LEASE, lock.EXIT, *map(lock.record, lock.CHAIN[2:])):
        old.require_local(path)
        require(not path.exists(), "Only one P111 attempt")


def preview():
    vacant()
    files, meta, setup, _ = lock.payload()
    start = int(time.time())
    trial = request(meta, setup, start + lock.plan()["runtime"]["max_attempt_seconds"],
                    "0" * 64, uuid.uuid4().hex, start)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        folder = root / "payload"
        folder.mkdir()
        stage(folder, root / "scratch", files, trial)
    return meta


def release_check(release, signature, source, runtime):
    start, stop = signature["allocated"], signature["stop"]
    require(set(release) == {"job", "source", "issued", "exit", "released", "ended", "pool_seconds"}
            and release["job"] == signature["job"] and release["source"] == source
            and release["issued"] == start and release["exit"] == 0 and release["released"] is True
            and start < release["ended"] <= stop + runtime["cleanup_seconds"] and release["pool_seconds"] > 0,
            "Incomplete or late replay release")
    charge = math.ceil(max(release["ended"] - start, release["pool_seconds"]))
    require(charge + runtime["original_charge_seconds"] <= runtime["total_seconds"],
            "Combined replay budget exceeded")
    return charge


def execute(command, signature, runtime):
    session = command[command.index("--session") + 1]
    source = old.fingerprint(signature)
    process = code = None
    released = False
    began = time.monotonic()
    prior = signal.signal(signal.SIGTERM, p97.interrupt)
    try:
        with old.host_guard(signature["stop"] + 45):
            remaining = signature["stop"] - time.time()
            require(remaining > signature["forecast_seconds"], "Not enough time after staging")
            env = os.environ | {"PYTHONUNBUFFERED": "1", "COLAB_CLI_ASSIGN_RETRIES": "0",
                                "COLAB_CLI_REQUEST_TIMEOUT": "120"}
            process = subprocess.Popen(command, env=env, start_new_session=True, stdin=subprocess.DEVNULL)
            code = process.wait(timeout=remaining + 45)
    finally:
        try:
            try:
                p97.terminate(process)
            finally:
                released = p97.cleanup(session)
        finally:
            signal.signal(signal.SIGTERM, prior)
            release = {
                "job": signature["job"], "source": source, "issued": signature["allocated"], "exit": code,
                "released": released, "ended": time.time(), "pool_seconds": time.monotonic() - began,
            }
            old.write(lock.EXIT, release)
            print("P111 pool release verified", released, "exit", code, flush=True)
    release_check(release, signature, source, runtime)


def launch(until):
    with tempfile.TemporaryDirectory() as tmp:
        with old.host_guard(until):
            vacant()
            files, meta, setup, _ = lock.validated()
            runtime = lock.plan()["runtime"]
            require(p97.pool_status() > 0, "No ready and free Colab account")
            job = uuid.uuid4().hex
            require("replay-" + job[:8] not in p97.sessions(), "Replay session name collision")
            signature = request(meta, setup, until, old.committed(lock.record("preview")), job, int(time.time()))
            old.write(lock.LEASE, signature)
            command = stage(Path(tmp).resolve(), lock.JOB, files, signature)
            proof.checked(lock.LEASE, old.fingerprint(signature))
            require(lock.validated()[1] == meta, "Stale replay reservation")
            print("P111 single T4 reservation", job, signature["allocated"], signature["stop"], flush=True)
        execute(command, signature, runtime)
    with old.host_guard(until):
        proof.checked(lock.LEASE, old.fingerprint(signature))
        require(lock.validated()[1] == meta, "Replay custody changed")


def returned():
    from scripts.run_v6_colab import verify_download

    _, meta, setup, fits = lock.validated()
    for path in (lock.JOB, lock.LEASE, lock.EXIT):
        old.require_local(path)
    signature = proof.read(lock.LEASE)
    job, start, stop = (signature[k] for k in ("job", "allocated", "stop"))
    runtime = lock.plan()["runtime"]
    require(signature == request(meta, setup, stop + runtime["cleanup_seconds"],
                                 old.committed(lock.record("preview")), job, start), "Changed replay request")
    source = old.fingerprint(signature)
    proof.checked(lock.LEASE, source)
    artifacts = proof.outputs(lock.JOB, proof.WORKER_OUTPUTS | {"complete.json", "source.json"})
    require(artifacts["source.json"] == source, "Unbound replay return")
    release_sha = proof.digest(proof.regular(lock.EXIT))
    release = proof.read(lock.EXIT, release_sha)
    charge = release_check(release, signature, source, runtime)
    complete = proof.read(lock.JOB / "complete.json", artifacts["complete.json"])
    worker = proof.read(lock.JOB / "worker.json", artifacts["worker.json"])
    proof.validate_completion(complete, worker, signature, source, setup)
    require(complete["outputs"] == {k: artifacts[k] for k in proof.WORKER_OUTPUTS}
            and complete["wall_seconds"] <= release["ended"] - start, "Changed replay evidence or timing")
    verify_download(lock.JOB, job)
    probe = setup["probe"]
    return {
        "job": job, "attempt": source, "release": release_sha, "complete": artifacts["complete.json"],
        "outputs": complete["outputs"], "wall_seconds": release["ended"] - start,
        "setup_seconds": worker["setup_seconds"], "worker_seconds": worker["wall_seconds"],
        "pool_seconds": release["pool_seconds"], "reload_seconds": worker["reload_seconds"],
        "charged_seconds": charge, "combined_seconds": charge + runtime["original_charge_seconds"],
        "gpu_reserved": worker["peak_reserved_bytes"], "cpu_bytes": worker["peak_cpu_bytes"],
        "child_peak_cpu_bytes": complete["child_peak_cpu_bytes"],
        "controller_peak_cpu_bytes": complete["controller_peak_cpu_bytes"],
        "torch": worker["torch"], "transformers": worker["transformers"], "device": worker["device"],
        "order": worker["order"], "workload": worker["workload"], "replay": worker["replay"],
        "preflight": probe, "fits": fits["arms"], "preflight_seconds": probe["seconds"],
        "training_seconds": sum(r["seconds"] for r in fits["arms"].values()),
        "conditions": {
            arm: {"prediction_sha256": meta["files"][f"p97/{arm}_prediction.npz"],
                  "seconds": None, "peak_cpu_bytes": None, "copied": True}
            for arm in proof.ARMS
        },
        "original": {
            "job": meta["origin"], "attempt": setup["source"], "release": lock.plan()["original"]["release_sha256"],
            "stop": lock.plan()["original"]["pins"]["stop"], "charged_seconds": runtime["original_charge_seconds"],
            "protocol_completed": False, "peak_verified": False, "cpu_guard_failed": True,
            "setup_seconds": setup["setup_seconds"], "peak_cpu_bytes": None,
        },
        "repeated_fits": 0, "repeated_forward_schedules": 0, "promotion": False,
    }


def independent():
    predictions = lock.read("predictions")
    require(returned() == predictions, "Changed replay seal")
    from scripts import reasoning_softprefix_score as local

    checks = local.verify(lock.JOB, predictions)
    bits = {}
    for arm in proof.ARMS:
        first = local.unpack(p97.JOB, predictions, arm, "prediction")
        second = local.unpack(lock.JOB, predictions, arm, "replay")
        error = local.compare_outputs(first, second)
        require(first.keys() == second.keys() and all(
            left.dtype == second[name].dtype and left.shape == second[name].shape
            and (name == "scores" or left.tobytes() == second[name].tobytes())
            for name, left in first.items()
        ), "Independent discrete replay mismatch")
        changes = sum(
            a.tobytes() != b.tobytes()
            for a, b in zip(first["scores"].flat, second["scores"].flat, strict=True)
        )
        detail = {"tokens_and_lengths_bitwise": True, "score_bitwise": changes == 0,
                  "score_bits_changed_values": changes}
        require(error == checks[arm]["score_max_abs"] and all(
            value == predictions["replay"][arm][key] for key, value in detail.items()
        ), "Disagreement between replay and original archives")
        bits[arm] = detail
    return {"seal": old.committed(lock.record("predictions")), "independent_checks": checks, "bit_checks": bits}


def operator_check(sha):
    require(sha == old.committed(lock.record("predictions")), "Expected the owner-inspected replay seal digest")
    checks = lock.read("independent")
    require(checks == independent() and checks["seal"] == sha, "Independent replay verification changed")
    return {"owner_verified": sha, "independent_checks": checks["independent_checks"],
            "bit_checks": checks["bit_checks"], "independent": old.committed(lock.record("independent"))}


class GradeReceipts:
    plan = staticmethod(old.plan)
    committed = staticmethod(old.committed)

    @staticmethod
    def read(stage):
        if stage == "inputs":
            return old.read(stage)
        require(stage in ("predictions", "verified"), "Unregistered replay grade input")
        return lock.read(stage)

    @staticmethod
    def record(stage):
        require(stage == "predictions", "Unregistered replay grade proof")
        return lock.record(stage)


def verified():
    token = lock.read("verified")
    require(token == operator_check(token["owner_verified"]), "Replay verification must match the committed seal")
    return lock.read("predictions")


def grade():
    predictions = verified()
    from scripts import reasoning_softprefix_score as local

    original = local.grade
    grader = FunctionType(original.__code__, vars(local) | {"lock": GradeReceipts}, original.__name__,
                          original.__defaults__, original.__closure__)
    result = grader(lock.JOB, predictions)
    require(result["gate"]["promotion"] is False and result["scope"] == old.plan()["scope"]
            and returned() == predictions, "Changed inputs during grading")
    return result


def grade_proof(result):
    gate = result["gate"]
    require(gate["promotion"] is False and gate["all_pass"] is all(gate["conditions"].values())
            and set(result["results"]) == set(proof.ARMS)
            and result["scope"] == old.plan()["scope"], "Unexpected aggregate")
    return {
        "result": old.committed(lock.record("result")), "aggregate": old.fingerprint(result),
        "verified": old.committed(lock.record("verified")), "match": True,
        "scientific_gate": gate["all_pass"], "promotion": False, "original_protocol_completed": False,
    }


def reverify():
    expected = lock.read("result")
    result = grade()
    require(old.encoded(result) == old.encoded(expected), "Committed aggregate cannot be reproduced")
    return grade_proof(result)


def identity():
    attestation = lock.read("reverified")
    require(attestation == grade_proof(lock.read("result")), "Missing aggregate replay proof")
    predictions = verified()
    sha = predictions["fits"]["g960"]["checkpoint"]
    proof.checked(lock.WEIGHT, sha)
    require(sha == predictions["outputs"]["g960.pt"], "Changed original G960 checkpoint")
    return {
        "study": "P111", "plan": lock.PLAN_SHA,
        "chain": [[k, old.committed(lock.record(k))] for k in lock.CHAIN],
        "origin": predictions["original"]["job"], "job": predictions["job"], "g960": sha,
        "scientific_gate": attestation["scientific_gate"], "promotion": False, "research_only": True,
    }


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("preview", "launch", "seal", "independent", "verify", "grade", "reverify"))
    cli.add_argument("--start")
    cli.add_argument("--until")
    cli.add_argument("--blocked", action="append", default=[])
    cli.add_argument("--owner-verified")
    args = cli.parse_args()
    old.one_thread()
    require((args.owner_verified is not None) == (args.stage == "verify"), "Attest only during owner verification")
    until = None
    if args.start or args.until or args.blocked or args.stage == "launch":
        require(args.start and args.until, "Set the authorized --start and --until in UTC")
        until = p97.window(args.start, args.until, args.blocked, time.time())
    if args.stage == "launch":
        launch(until)
        return
    key, compute = {
        "preview": ("preview", preview), "seal": ("predictions", returned), "independent": ("independent", independent),
        "verify": ("verified", lambda: operator_check(args.owner_verified)), "grade": ("result", grade),
        "reverify": ("reverified", reverify),
    }[args.stage]
    with old.host_guard(until):
        require(not lock.record(key).exists(), "Replay stage already recorded")
        lock.publish(key, compute())
        print("peak host MiB", round(old.peak() / 1024**2, 2), flush=True)


if __name__ == "__main__":
    main()
