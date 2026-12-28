from __future__ import annotations

import hashlib
import io
import json
import os
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "tests")]

from scripts.reasoning_direct_store import digest, file_hash, parse, require, save, save_bytes, sha, timestamp
from scripts.reasoning_first_data import PIN, PRIVATE, clock_join, histories, observations, plan, records
from scripts.reasoning_multicat_stage import Monitor, Stop

PUBLIC = ROOT / "experiments/reasoning/first_action"
PREVIOUS = {"score": "play", "play": "dev_clock", "dev_clock": "fit", "fit": "train_inventory"}
TIMES = {
    "fixtures": ("21:37:00", "21:38:00", 25, 90),
    "fit": ("21:52:00", "21:56:00", 180, 330),
    "dev_clock": ("21:57:00", "21:58:30", 30, 128),
    "play": ("21:59:00", "22:03:00", 180, 330),
    "score": ("22:04:00", "22:06:30", 75, 210),
}


def limits(stage):
    require(stage in TIMES, "Unapproved stage")
    first, last, seconds, cap = TIMES[stage]
    return f"2026-12-28T{first}Z", f"2026-12-28T{last}Z", seconds, cap


def raw(path):
    require(path.resolve() == path and path.is_file(), "Untrusted path")
    return path.read_bytes()


def blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def signed(path, pin):
    data = raw(path)
    require(blob(data) == pin, "Uncommitted or changed input")
    return parse(data)


def valid_sources(sources):
    require(bool(sources), "Missing source pins")
    for name, pin in sources.items():
        require(blob(raw(ROOT / name)) == pin, "Runtime changed")


def chain(stage, execution, previous):
    require(stage in PREVIOUS, "Invalid dependency chain")
    approvals = {}
    while stage != "fit":
        stage = PREVIOUS[stage]
        lock = signed(PUBLIC / (stage + ".json"), previous)
        result = lock["result"]
        require(result["passed"] and result["stage"] == stage and result["protocol"] == PIN and
                result["execution"] == execution, "Unsuccessful or stale dependency")
        data = raw(PRIVATE / stage / "receipt.json")
        require(sha(data) == lock["sha256"] and parse(data) == result, "Invalid local receipt")
        approvals[stage] = result
        previous = result["previous"]
    prior = signed(PUBLIC / "train_inventory.json", previous)
    inventory, clock = prior["inventory"], prior["clock"]
    inventory.pop("command")
    clock.pop("command")
    initial = raw(PRIVATE / "inventory/receipt.json")
    require(parse(initial) == inventory and parse(raw(PRIVATE / "train_clock/receipt.json")) == clock,
            "Changed private training receipt")
    require(inventory["passed"] and inventory["stage"] == "inventory" and inventory["protocol"] == PIN and
            inventory["summary"]["rows"] == 10581 and inventory["summary"]["ticks"] == 93311, "Invalid inventory")
    require(clock["passed"] and clock["stage"] == "train_clock" and clock["protocol"] == PIN and
            clock["summary"]["ordered"] == 10581 and clock["summary"]["members"] == 128 and
            clock["inventory"] == sha(initial), "Unverified training clocks")
    return approvals


def artifact(locks, stage, name):
    expected = locks[stage]["artifacts"][name]
    data = raw(PRIVATE / stage / name)
    require(sha(data) == expected, "Changed private artifact")
    return data


def fixtures():
    import unittest

    stream = io.StringIO()
    suite = unittest.defaultTestLoader.loadTestsFromName("test_reasoning_first_job")
    result = unittest.TextTestRunner(stream=stream).run(suite)
    if not result.wasSuccessful():
        print(stream.getvalue()[-2400:], file=sys.stderr)
    require(result.testsRun == 5 and result.wasSuccessful() and not result.skipped, "Receipt tests failed")
    return dict(tests=result.testsRun), ()


def training(folder):
    import numpy as np

    from scripts.reasoning_first_fit import fit
    from scripts.reasoning_first_model import Head

    head, summary = fit()
    stream = io.BytesIO()
    original = head.pack()
    np.savez(stream, **original)
    restored = Head.load(io.BytesIO(stream.getvalue())).pack()
    require(original.keys() == restored.keys() and all(np.array_equal(v, restored[k]) for k, v in original.items()),
            "Non-equivalent serialized policy")
    save_bytes(folder / "head.npz", stream.getvalue())
    return summary, ("head.npz",)


def development_clock(folder):
    timing, ordering = clock_join("dev")
    save(folder / "order.json", ordering)
    save(folder / "timing.json", timing)
    return dict(considered=len(timing["outcomes"]), members=len(timing["members"]), ordered=sum(map(len, ordering)),
                groups=len(ordering)), ("order.json", "timing.json")


def play(folder, locks):
    from scripts.reasoning_first_fit import examples
    from scripts.reasoning_first_model import Head
    from scripts.reasoning_first_report import duration_report, play as replay

    head = Head.load(io.BytesIO(artifact(locks, "fit", "head.npz")))
    order = parse(artifact(locks, "dev_clock", "order.json"))
    rows = records("dev")
    output = replay(head, rows, histories("dev", rows), dict(examples("dev", rows)), order)
    require(len(output) == locks["dev_clock"]["summary"]["ordered"], "Missing events")
    payload = json.dumps(output, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    save_bytes(folder / "blind.json", payload)
    return dict(rows=len(rows), ordered=len(output), callback=duration_report(output)), ("blind.json",)


def score(locks):
    from scripts.reasoning_first_report import evaluate

    predictions = parse(artifact(locks, "play", "blind.json"))
    clocks = parse(artifact(locks, "dev_clock", "timing.json"))
    rows = observations("dev", records("dev"))
    return evaluate(rows, predictions, clocks["outcomes"]), ()


def run(stage, folder, execution, previous, proof):
    if stage == "fixtures":
        return fixtures()
    attested = signed(PUBLIC / "fixtures.json", proof)
    result = attested["result"]
    require(result["passed"] and result["stage"] == "fixtures" and result["execution"] == execution and
            result["summary"]["tests"] == 5 and digest(result) == attested["sha256"] and
            sha(raw(PRIVATE / "fixtures/receipt.json")) == attested["sha256"], "Missing fixture seal")
    locks = chain(stage, execution, previous)
    if stage != "dev_clock":
        sys.path.append(str(ROOT / ".venv/lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"))
    if stage == "fit":
        return training(folder)
    if stage == "dev_clock":
        return development_clock(folder)
    if stage == "play":
        return play(folder, locks)
    require(stage == "score", "Unregistered stage")
    return score(locks)


def execute(stage, execution, previous, proof, status_utc):
    os.umask(0o077)
    first, last, seconds, cap = limits(stage)
    start = time.monotonic()
    guard = Monitor(dict(stop_before_utc=last, peak_mib_exclusive=cap, launch_free_inactive_gib=8.5,
                         live_free_inactive_gib=7, pressure=1))
    require(datetime.fromisoformat(first).timestamp() <= datetime.fromisoformat(status_utc).timestamp()
            <= time.time() < guard.stop - 12, "Outside authorized time")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        require(os.getenv(key) == "1", "Invalid thread count")
    guard.stop = min(guard.stop, time.time() + seconds - 3)
    folder = PRIVATE / stage
    require(folder.resolve() == folder, "Unsafe path")
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    report = dict(stage=stage, protocol=PIN, execution=execution, previous=previous, proof=proof,
                  started=timestamp(), status_utc=status_utc, guard=guard.log, passed=False)
    try:
        with guard:
            low = guard.low
            since = time.monotonic()
            while time.monotonic() - since < 10:
                signal.pause()
                guard.check(launch=True)
                require(guard.low == low, "Unstable swap")
            report["stable_seconds"] = round(time.monotonic() - since, 3)
            spec = signed(PUBLIC / "execution.json", execution)
            require(spec["protocol"] == PIN and spec["windows"][stage] == list(limits(stage)), "Invalid release")
            valid_sources(spec["sources"])
            plan()
            begin = time.monotonic()
            summary, outputs = run(stage, folder, execution, previous, proof)
            report["payload_s"] = round(time.monotonic() - begin, 5)
            valid_sources(spec["sources"])
            artifacts = {name: file_hash(folder / name) for name in outputs}
            require(not any(k in sys.modules for k in ("torch", "mlx", "onnxruntime", "transformers")), "Heavy import")
        report.update(passed=True, summary=summary, artifacts=artifacts)
    except (Stop, Exception) as err:
        report["failure"] = type(err).__name__
        if isinstance(err, Stop):
            report["reason"] = str(err)
        trace, lines = err.__traceback__, []
        while trace:
            name = Path(trace.tb_frame.f_code.co_filename).name
            if name.startswith("reasoning_first_"):
                lines.append([name, trace.tb_lineno])
            trace = trace.tb_next
        report["lines"] = lines
    report.update(ended=timestamp(), elapsed_s=round(time.monotonic() - start, 4))
    receipt = folder / "receipt.json"
    save(receipt, report)
    print(json.dumps(dict(result=report, sha256=file_hash(receipt)), allow_nan=False, sort_keys=True, indent=2))
    return int(not report["passed"])


if __name__ == "__main__":
    sys.exit(execute(*sys.argv[1:]))
