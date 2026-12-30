import argparse
import json
import math
import os
import signal
import subprocess
import tempfile
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from scripts import reasoning_softprefix_lock as lock


require = lock.require
TRAINER = Path("scripts/reasoning_softprefix_gpu.py")
JOB = lock.ROOT / "job"
LEASE = lock.ROOT / "attempt.json"
EXIT = lock.ROOT / "release.json"
LOCAL = {
    TRAINER.name: TRAINER,
    "plan.json": lock.record("plan"),
    "inkling_duplex/reasoning_softprefix.py": Path("src/inkling_duplex/reasoning_softprefix.py"),
    "inkling_duplex/acoustic_generation.py": Path("src/inkling_duplex/acoustic_generation.py"),
    "v6_reply_reduction.py": Path("scripts/v6_reply_reduction.py"),
}
NAMES = {"train_language.npz", "train_proxy.npz", "train_features.npz",
         "test_language.npz", "test_proxy.npz", "test_features.npz", "fixed_swap.npz"}


def instant(value):
    stamp = datetime.fromisoformat(value)
    require(stamp.tzinfo == UTC, "Supply an explicit UTC clock")
    return stamp.timestamp()


def window(start, until, blocked, now):
    start, until = instant(start), instant(until)
    require(start <= now < until, "Outside the owner clock block")
    for interval in blocked:
        a, b = map(instant, interval.split("/"))
        require(a < b and (b <= start or a >= until), "Conflicting clock block")
    return until


def pool_status():
    status = subprocess.run(["colab-pool", "status", "--json"], check=True, timeout=20,
                            stdin=subprocess.DEVNULL, capture_output=True)
    accounts = json.loads(status.stdout)["accounts"]
    return sum(a.get("status") == "ready" and bool(a.get("free")) and a.get("active_assignments") == 0
               for a in accounts)


def payload():
    inputs = lock.read("inputs")["files"]
    require(set(inputs) == NAMES, "Expected only seven numeric packs")
    files = LOCAL.copy()
    pins = {name: lock.committed(path) for name, path in files.items()}
    for name, spec in inputs.items():
        path = lock.ROOT / "packs" / name
        lock.require_local(path)
        require(path.stat().st_size == spec["bytes"] and lock.digest(path) == spec["sha"],
                "Input pack changed")
        files[name], pins[name] = path, spec["sha"]
    size = sum(p.stat().st_size for p in files.values())
    require(size + 65536 <= 1024**3, "P97 upload budget exceeded")
    return files, {"files": pins, "payload_bytes": size, "study": "softprefix",
                   "trainer": pins[TRAINER.name], "inputs": lock.committed(lock.record("inputs")),
                   "sources": lock.sources()}


def stage(folder, out, files, signature):
    from scripts import v6_frozen_job

    args = v6_frozen_job.stage(
        folder, out, "softprefix", signature["job"], TRAINER, files, signature,
        lock.plan()["model"]["transformers"], 6960,
    )
    require(args[:6] == ["colab-pool", "run", "--account", "auto", "--gpu", "T4"]
            and args.count("--account") == args.count("--gpu") == args.count("--session") == 1
            and "--download-on-fail" in args and not {"--env", "--keep"}.intersection(args)
            and args[args.index("--session") + 1] == "softprefix-" + signature["job"][:8],
            "Unexpected accelerator, session or cleanup policy")
    return args


def preview():
    from scripts import reasoning_softprefix_data as data
    from scripts import reasoning_softprefix_gpu as study

    data.validate_inputs()
    files, meta = payload()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "payload"
        folder.mkdir()
        probe = meta | {"job": uuid.uuid4().hex}
        stage(folder, Path(tmp) / "scratch", files, probe)
        cfg = study.verify_files(folder, probe)
        study.load_data(folder, "train", cfg)
        test = study.load_data(folder, "test", cfg)
        fixed = study.load_data(folder, "fixed", cfg)
        meta["workload"] = study.schedule(test, fixed)
    return meta


def sessions():
    result = subprocess.run(["colab-pool", "sessions"], check=True, timeout=20,
                            stdin=subprocess.DEVNULL, capture_output=True, text=True)
    return result.stdout


def cleanup(session):
    for account in ("mac", "vm", None):
        try:
            if session not in sessions():
                return True
        except (OSError, subprocess.SubprocessError):
            pass
        if account is not None:
            try:
                subprocess.run(["colab-pool", "stop", "-a", account, "-s", session],
                               stdin=subprocess.DEVNULL, capture_output=True, timeout=30)
            except (OSError, subprocess.SubprocessError):
                pass
    return False


def terminate(process):
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGINT)
        try:
            process.wait(timeout=45)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)
    except ProcessLookupError:
        process.wait(timeout=5)


def interrupt(signum, frame):
    raise KeyboardInterrupt


def execute(command, signature):
    session = command[command.index("--session") + 1]
    process = None
    released = False
    code = None
    began = time.monotonic()
    prior = signal.signal(signal.SIGTERM, interrupt)
    try:
        remaining = signature["stop"] - time.time()
        require(remaining > 0, "Clock expired in staging")
        env = os.environ | {"PYTHONUNBUFFERED": "1", "COLAB_CLI_ASSIGN_RETRIES": "0",
                            "COLAB_CLI_REQUEST_TIMEOUT": "120"}
        process = subprocess.Popen(command, env=env, start_new_session=True, stdin=subprocess.DEVNULL)
        code = process.wait(timeout=remaining + 45)
    finally:
        try:
            try:
                terminate(process)
            finally:
                released = cleanup(session)
        finally:
            signal.signal(signal.SIGTERM, prior)
            stamp = {"job": signature["job"], "source": lock.digest(JOB / "source.json"),
                     "issued": signature["allocated"], "exit": code, "released": released,
                     "ended": time.time(), "pool_seconds": time.monotonic() - began}
            lock.write(EXIT, stamp)
            print("P97 pool release verified", released, "exit", code, flush=True)
    require(released and code == 0 and stamp["ended"] <= signature["stop"] + 240,
            "Failed, unreleased or late run. Inspect the recorded attempt without retrying")


def launch(until):
    previewed = lock.read("preview")
    files, current = payload()
    require(current | {"workload": previewed["workload"]} == previewed, "Preflight inventory changed")
    for path in (JOB, LEASE, EXIT, lock.record("predictions")):
        lock.require_local(path)
        require(not path.exists(), "One attempt only")
    require(pool_status() > 0, "No available Colab allocation")
    job = uuid.uuid4().hex
    require("softprefix-" + job[:8] not in sessions(), "Session name collision")
    start = int(time.time())
    stop = min(int(until), start + 7200) - 240
    require(start < stop, "Missing time for work and release")
    signature = previewed | {"job": job, "allocated": start, "stop": stop,
                             "preview": lock.committed(lock.record("preview"))}
    with tempfile.TemporaryDirectory() as tmp:
        command = stage(Path(tmp), JOB, files, signature)
        lock.write(LEASE, signature)
        print("single T4 reservation", job, start, stop, flush=True)
        execute(command, signature)


def returned():
    from scripts.run_v6_colab import verify_download

    previewed = lock.read("preview")
    _, files = payload()
    require(previewed == files | {"workload": previewed["workload"]}, "Changed staged inventory")
    for path in (JOB, LEASE, EXIT):
        lock.require_local(path)
    signature = json.loads(LEASE.read_bytes())
    job = signature["job"]
    start, stop = signature["allocated"], signature["stop"]
    require(uuid.UUID(hex=job).hex == job and 0 < stop - start <= 6960
            and signature == previewed | {"job": job, "allocated": start, "stop": stop,
                                           "preview": lock.committed(lock.record("preview"))}
            and json.loads((JOB / "source.json").read_bytes()) == signature, "Changed T4 attempt")
    released = json.loads(EXIT.read_bytes())
    require(released["job"] == job and released["exit"] == 0 and released["released"] is True
            and released["issued"] == start and start < released["ended"] <= stop + 240
            and released["source"] == lock.digest(JOB / "source.json"), "Unconfirmed release")
    cfg = lock.plan()
    arms, conditions = cfg["fit"]["arms"], cfg["evaluation"]["predictions"]
    expected = {"preflight.json", "fits.json"} | {arm + ".pt" for arm in arms} | {
        f"{arm}_{phase}.npz" for arm in conditions for phase in ("prediction", "replay")
    }
    require({p.name for p in JOB.iterdir()} == expected | {"complete.json", "source.json"}
            and all(p.is_file() and not p.is_symlink() for p in JOB.iterdir()), "Unexpected T4 return")
    complete = json.loads((JOB / "complete.json").read_bytes())
    require(set(complete["outputs"]) == expected, "Incomplete predictions or replay")
    verify_download(JOB, job)
    setup = json.loads((JOB / "preflight.json").read_bytes())
    fits = json.loads((JOB / "fits.json").read_bytes())
    require(all(complete[k] == setup[k] == fits[k] for k in (
        "job", "plan", "body", "source", "device", "transformers", "torch", "setup_seconds", "deterministic",
        "threads", "workspace",
    )), "Different worker receipts")
    require(complete["plan"] == lock.PLAN_SHA and complete["source"] == released["source"]
            and complete["body"] == complete["body_after"] == cfg["model"]["body"]
            and complete["transformers"] == cfg["model"]["transformers"]
            and complete["threads"] == 1 and complete["workspace"] == ":4096:8"
            and "T4" in complete["device"].split() and complete["deterministic"] is True
            and 0 < complete["wall_seconds"] <= stop - start
            and set(complete["predictions"]) == set(complete["replay"]) == set(conditions),
            "Unregistered run, frozen body change or timing violation")
    probe, trained = setup["probe"], fits["arms"]
    require(set(trained) == set(arms) and probe["padding_and_words_equal"] is True
            and probe["greedy_replay_equal"] is True and 0 <= probe["final_loss"] < probe["initial_loss"]
            and probe["active_logp_max_abs"] > 1e-6
            and 0 < probe["forecast_remaining"] < probe["available_remaining"]
            and 0 < probe["seconds"] + complete["setup_seconds"] < complete["wall_seconds"],
            "Preflight was unsuccessful")
    for arm, result in trained.items():
        require(result["checkpoint"] == complete["outputs"][arm + ".pt"] and result["steps"] == 34
                and result["swaps"] == (202 if arm == "shuffled" else 0)
                and math.isfinite(result["mean_step_loss"])
                and all(result[k] == trained["g960"][k] for k in ("order", "initial")),
                "Mismatched training schedule")
    totals = [complete, probe, *trained.values(), *complete["predictions"].values(),
              *complete["replay"].values()]
    for item in totals:
        require(0 < item["peak_cpu_bytes"] <= 5 * 1024**3
                and 0 < item["peak_allocated_bytes"] <= item["peak_reserved_bytes"] <= 12 * 1024**3,
                "Peak memory violation")
    require(all(0 <= report["score_max_abs"] <= 1e-5 for report in complete["replay"].values()),
            "Reported replay disagreement")
    return {"job": job, "attempt": lock.digest(LEASE), "release": lock.digest(EXIT),
            "complete": lock.digest(JOB / "complete.json"), "outputs": complete["outputs"],
            "wall_seconds": released["ended"] - start, "setup_seconds": complete["setup_seconds"],
            "worker_seconds": complete["wall_seconds"], "pool_seconds": released["pool_seconds"],
            "preflight": probe, "fits": trained,
            "preflight_seconds": probe["seconds"], "training_seconds": sum(r["seconds"] for r in trained.values()),
            "reload_seconds": complete["reload_seconds"], "gpu_reserved": complete["peak_reserved_bytes"],
            "cpu_bytes": complete["peak_cpu_bytes"], "torch": complete["torch"],
            "conditions": complete["predictions"], "replay": complete["replay"]}


def operator_check(sha):
    expected = lock.committed(lock.record("predictions"))
    require(sha == expected, "Owner must independently inspect and attest this prediction and replay receipt")
    predictions = lock.read("predictions")
    require(returned() == predictions, "Predictions changed after commitment")
    from scripts import reasoning_softprefix_score as local

    return {"owner_verified": sha, "independent_checks": local.verify(JOB, predictions)}


def grade():
    token = lock.read("verified")
    require(token == operator_check(token["owner_verified"]), "Invalid owner verification")
    from scripts import reasoning_softprefix_score as local

    return local.grade(JOB, lock.read("predictions"))


def action(args):
    if args.stage == "seal":
        return "predictions", returned()
    if args.stage == "verify":
        return "verified", operator_check(args.owner_verified)
    if args.stage == "grade":
        return "result", grade()
    if args.stage == "prepare":
        pool_status()
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.stage == "preview":
        return "preview", preview()
    from scripts import reasoning_softprefix_data as data

    return ("audit", data.audit()) if args.stage == "audit" else ("inputs", data.prepare())


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("audit", "prepare", "preview", "launch", "seal", "verify", "grade"))
    cli.add_argument("--start")
    cli.add_argument("--until")
    cli.add_argument("--blocked", action="append", default=[])
    cli.add_argument("--owner-verified")
    args = cli.parse_args()
    lock.one_thread()
    require(bool(args.owner_verified) == (args.stage == "verify"), "Expected owner attestation only at verification")
    until = None
    if args.start or args.until or args.blocked or args.stage in {"launch", "prepare"}:
        require(args.start and args.until, "Set the authorized --start and --until in UTC")
        until = window(args.start, args.until, args.blocked, time.time())
    if args.stage == "launch":
        launch(until)
        return
    with lock.host_guard(until):
        stage, body = action(args)
        lock.publish(stage, body)
        print("peak host MiB", round(lock.peak() / 1024**2, 2), flush=True)


if __name__ == "__main__":
    main()
