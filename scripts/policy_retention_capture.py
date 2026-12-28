import argparse
import os
import resource
import subprocess
import sys
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from scripts.local_gpu import acquire_gpu
from scripts.policy_ground_capture import (
    RUNTIME,
    append,
    check_files,
    inference,
    receipt,
    records,
    reservation,
    validate,
)
from scripts.policy_ground_inputs import canonical, digest, parse, require, sha, write_once
from scripts.policy_retention import CALLS, RECEIPT, RESOURCES, registration, requests

BATCH = 18


def prepare(binding):
    from huggingface_hub.constants import HF_HUB_CACHE
    from transformers import AutoTokenizer

    rev = RUNTIME["revision"]
    name = "models--" + RUNTIME["model"].replace("/", "--")
    snapshot = Path(HF_HUB_CACHE) / name / "snapshots" / rev
    vocab = Path(RUNTIME["tokenizer_root"]) / rev
    check_files(snapshot, RUNTIME["weights"])
    check_files(vocab, RUNTIME["tokenizer"])
    tokenizer = AutoTokenizer.from_pretrained(vocab, local_files_only=True, token=False)
    stops = [tokenizer.convert_tokens_to_ids(v) for v in RUNTIME["stops"]]
    require(
        tokenizer.pad_token_id == RUNTIME["pad"]
        and len(set(stops)) == 2
        and all(
            tokenizer.encode(s, add_special_tokens=False) == [t]
            for s, t in zip(RUNTIME["stops"], stops, strict=True)
        ),
        "Stop tokens changed",
    )
    prompts = requests()
    require(digest(prompts) == binding["ordered_prompts"], "Request manifest changed")
    encoded = []
    for dialogue in prompts:
        rendered = tokenizer.apply_chat_template(
            dialogue, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        tokens = tokenizer.encode(rendered, add_special_tokens=False)
        require(
            0 < len(tokens) <= RUNTIME["max_input_tokens"]
            and all(0 <= t < RUNTIME["vocab"] for t in tokens)
            and set(tokens).isdisjoint({RUNTIME["pad"], 248070, 248076, 248071}),
            "Model input overflow, padding or audio token",
        )
        encoded.append(tokens)
    require(len(set(map(tuple, encoded))) == len(prompts), "Colliding rendered requests")
    runtime = {
        "versions": {k: version(k) for k in ("mlx", "mlx-lm", "torch", "transformers")},
        "stops": stops,
        "rendered": digest(encoded),
        "prompt_lengths": list(map(len, encoded)),
    }
    return {"registration": binding, "runtime": runtime}, (snapshot, tokenizer, encoded, runtime)


def reserve_batch(path, header, generate, limit=BATCH):
    if not path.exists():
        append(path, header)
    start = len(records(path.read_bytes(), header))
    end = min(start + limit, header["registration"]["count"])
    for index in range(start, end):
        ticket = reservation(header, index)
        append(path, ticket)
        result = generate(index)
        validate(result, header["runtime"]["stops"])
        append(path, {"ticket": ticket["ticket"], "result": result})
    return end


def count(binding):
    if not CALLS.exists():
        return 0
    raw = CALLS.read_bytes()
    header = parse(raw.splitlines()[0])
    require(header["registration"] == binding, "Changed registration on resume")
    return len(records(raw, header))


def worker():
    owner, lock = map(int, os.environ["RETENTION_PARENT"].split(","))
    require(owner == os.getppid() and os.fstat(lock).st_ino > 0, "Supervisor required")
    header, args = prepare(registration())
    if CALLS.exists():
        records(CALLS.read_bytes(), header)
    print(canonical({"reserved": reserve_batch(CALLS, header, inference(*args))}), flush=True)


def stop_reason(sample, peak, growth, remaining, initial):
    if sample.pressure != 1:
        return "pressure"
    if sample.free < 800 or growth > 8:
        return "swap"
    if sample.available < (8 if initial else 5) or peak > 5632:
        return "memory"
    if remaining < (15 if initial else 3):
        return "window"


def supervise(lock, watch, deadline, low, binding):
    from guard_spoken_reasoning import environment, usage

    initial = watch.sample()
    reserved = count(binding)
    low = min(low, initial.used)
    growth = initial.used - low
    stop = stop_reason(initial, 0, growth, deadline - time.time(), True)
    require(not stop, f"Preflight hold for {stop}")
    env = environment() | {"RETENTION_PARENT": f"{os.getpid()},{lock.fileno()}"}
    started = time.time()
    peak = 0
    minimum = initial.available
    free = initial.free
    pressure = initial.pressure
    child = subprocess.Popen(
        [sys.executable, "-B", "-u", "-m", "scripts.policy_retention_capture", "worker"],
        env=env, stdin=subprocess.DEVNULL, pass_fds=(lock.fileno(),),
    )
    try:
        while child.poll() is None:
            try:
                stats = usage(child.pid)
            except OSError:
                if child.poll() is not None:
                    break
                raise
            peak = max(
                peak, max(stats.resident_bytes, stats.physical_bytes, stats.peak_physical_bytes) / 2**20
            )
            s = watch.sample()
            minimum = min(minimum, s.available)
            free = min(free, s.free)
            low = min(low, s.used)
            growth = max(growth, s.used - low)
            pressure = max(pressure, s.pressure)
            stop = stop_reason(s, peak, growth, deadline - time.time(), False)
            if stop:
                break
            try:
                child.wait(timeout=0.08)
            except subprocess.TimeoutExpired:
                pass
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=2)
        final = watch.sample()
        minimum = min(minimum, final.available)
        low = min(low, final.used)
        growth = max(growth, final.used - low)
        pressure = max(pressure, final.pressure)
        free = min(free, final.free)
        peak = max(peak, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20)
        stop = stop or stop_reason(final, peak, growth, deadline - time.time(), False)
        end = count(binding)
        report = {
            "from": reserved, "to": end, "started": started, "ended": time.time(),
            "stop": stop, "status": child.returncode, "deadline": deadline,
            "min_available_gib": minimum, "min_swap_mib": free, "max_growth_mib": growth,
            "pressure": pressure, "peak_mib": peak, "preflight_gib": initial.available,
        }
        append(RESOURCES, report)
        print(canonical(report), flush=True)
    require(
        not stop and child.returncode == 0 and end == min(reserved + BATCH, binding["count"]),
        "Stopped, preserve all reservations and coordinate before resuming",
    )
    return low


def seal(binding, raw, resources):
    archive, _ = receipt(raw, binding)
    cursor = 0
    previous = 0
    for line in resources.splitlines():
        row = parse(line)
        require(
            cursor == row["from"] <= row["to"] <= cursor + BATCH
            and previous <= row["started"] <= row["ended"] <= row["deadline"],
            "Invalid capture chronology",
        )
        if not row["status"] and not row["stop"]:
            require(
                row["preflight_gib"] >= 8 and row["min_available_gib"] >= 5
                and row["pressure"] == 1 and row["max_growth_mib"] <= 8
                and row["min_swap_mib"] >= 800 and row["peak_mib"] <= 5632,
                "Invalid resource receipt",
            )
        cursor, previous = row["to"], row["ended"]
    require(cursor == archive["reserved"], "Missing capture record")
    return {**archive, "resources_sha256": sha(resources)}


def capture(until, resume):
    from synthesis_focus_slot import Slot

    require(until.tzinfo and until.utcoffset() == UTC.utcoffset(None), "Use an explicit UTC deadline")
    deadline = min(time.time() + 180, until.timestamp())
    require(time.time() + 15 < deadline and not RECEIPT.exists(), "Expired or already frozen")
    with acquire_gpu("public task retention MLX 0.8B") as lock:
        require(resume == (CALLS.exists() or RESOURCES.exists()), "Check explicit resume state")
        binding = registration()
        status = subprocess.run(
            ["colab-pool", "status"], stdin=subprocess.DEVNULL, capture_output=True,
            text=True, check=True, timeout=12,
        ).stdout
        for line in status.splitlines():
            if line.lstrip().startswith(("Memory:", "mac ", "vm ")):
                print("|".join(line.split("|")[:2]), flush=True)
        watch = Slot()
        first = watch.sample()
        print(first, flush=True)
        low = first.used
        while count(binding) < binding["count"]:
            low = supervise(lock, watch, deadline, low, binding)
        write_once(RECEIPT, seal(binding, CALLS.read_bytes(), RESOURCES.read_bytes()))


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("manifest")
    commands.add_parser("worker")
    run = commands.add_parser("capture")
    run.add_argument("--until", type=datetime.fromisoformat, required=True)
    run.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.action == "manifest":
        print(canonical(registration()))
    elif args.action == "worker":
        worker()
    else:
        capture(args.until, args.resume)


if __name__ == "__main__":
    main()
