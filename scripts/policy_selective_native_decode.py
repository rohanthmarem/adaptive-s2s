import argparse
import fcntl
import json
import math
import sqlite3
import statistics
import time
from collections import Counter
from contextlib import closing
from pathlib import Path

from scripts import policy_confidence_decode as backend
from scripts import policy_confidence_ledger as ledger
from scripts import policy_confidence_panel as panel
from scripts import policy_confidence_resume as recovery
from scripts import policy_confidence_signal as signal
from scripts import policy_selective_native_data as data

METHODS = data.ROOT / "methods.json"
STREAM = data.LOCAL / "predictions.jsonl"
DATABASE = data.LOCAL / "attempts.sqlite3"
RUNTIME = data.ROOT / "runtime.json"
SAFE_REASONS = {
    "truncated_answer", "missing_or_non_cold_completion", "unsafe_stream",
    "unexpected_control", "invalid_token_alignment", "other_invalid_signal",
}


def plan():
    spec = data.spec()
    settings = panel.read(Path(spec["decoder"]["source"]))
    if settings["inputs"]["factual_system"] != spec["instructions"]["factual"]:
        raise ValueError("Changed factual baseline")
    panel.checked(Path(settings["inputs"]["anchor_source"]), settings["inputs"]["anchor_sha256"])
    settings["decoder"]["n_predict"] = spec["decoder"]["limit_tokens"]
    return settings


def schedule(cohort, spec):
    physical = []
    roles = {}
    instructions = spec["instructions"]
    order = spec["decoder"]["order"]
    for index, (key, (whisper, google)) in enumerate(cohort.items()):
        seen = {}
        arms = order[index % len(order)]
        readings = {"whisper": whisper, "google": google}
        if sorted(arms) != list("ABCD"):
            raise ValueError("Missing or repeated arm")
        for arm in arms:
            task, first, *other = spec["arms"][arm]
            text = readings[first]
            if other:
                text = instructions["pair"].format(left=text, right=readings[other[0]])
            body = signal.prompt(instructions[task], text)
            if body not in seen:
                seen[body] = len(physical)
                physical.append(ledger.Request(key, arm, body, None))
            roles[key, arm] = seen[body]
    return physical, roles


def bindings(jobs, roles):
    scripts = sorted(Path("scripts").glob("policy_selective_native_*.py"))
    scripts.extend(sorted(Path("scripts").glob("policy_confidence_*.py")))
    sources = [
        data.DESIGN, data.SOURCE, data.COHORT, panel.DESIGN, ledger.SERVER,
        Path(data.spec()["review"]["protocol"]),
        Path(plan()["inputs"]["anchor_source"]),
        Path("tests/test_policy_selective_native.py"),
    ]
    return {
        "implementation": ledger.lock(scripts + sources),
        "requests": panel.digest(panel.packed([r.identity() for r in jobs])),
        "aliases": panel.digest(panel.packed([[k, a, i] for (k, a), i in roles.items()])),
        "limit": plan()["decoder"]["n_predict"],
        "logical": len(roles), "physical": len(jobs),
    }


def prepared(freeze=False):
    data.locked(data.COHORT)
    cohort = data.cohort()
    jobs, roles = schedule(cohort, data.spec())
    receipt = bindings(jobs, roles)
    if freeze:
        if STREAM.exists() or DATABASE.exists():
            raise ValueError("Decoder has already started")
        panel.freeze(METHODS, receipt)
    elif data.locked(METHODS) != receipt:
        raise ValueError("Changed methods or test assignments")
    return cohort, jobs, roles


def timing(rows):
    elapsed = sorted(r["seconds"] for r in rows if r["seconds"] is not None)
    return {
        "n": len(rows), "timed": len(elapsed),
        "status": dict(Counter(r["status"] for r in rows)),
        "sum_s": sum(elapsed), "median_s": statistics.median(elapsed) if elapsed else None,
        "p95_s": elapsed[math.ceil(.95 * len(elapsed)) - 1] if elapsed else None,
        "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        "answer_tokens": sum(r["output_tokens"] for r in rows),
    }


def audit(jobs, roles, rows):
    ledger.validate_outputs(jobs, rows)
    limit = data.spec()["decoder"]["limit_tokens"]
    if any(r["output_tokens"] >= limit for r in rows):
        raise ValueError("Exceeded token cap")
    expanded = {pair: rows[i] for pair, i in roles.items()}
    if set(roles.values()) != set(range(len(rows))) or any(
        row["key"] != key for (key, _), row in expanded.items()
    ):
        raise ValueError("Cross-question alias")
    report = {
        "methods": panel.fingerprint(METHODS),
        "predictions": panel.fingerprint(STREAM),
        "physical": timing(rows),
        "logical": {
            k: timing([v for (_, arm), v in expanded.items() if arm == k]) for k in "ABCD"
        },
        "reused": len(expanded) - len(rows),
    }
    return report, expanded


def publish(jobs, roles, rows, session):
    payload = "".join(panel.packed(r) + "\n" for r in rows)
    recovery.publish(STREAM, payload.encode())
    report, _ = audit(jobs, roles, rows)
    report["runtime"] = panel.fingerprint(RUNTIME)
    report["session"] = session
    panel.freeze(data.PREDICTIONS, report)
    print("predictions", panel.fingerprint(data.PREDICTIONS), panel.packed(report))


def verified():
    receipt = data.locked(data.PREDICTIONS)
    cohort, jobs, roles = prepared()
    panel.checked(STREAM, receipt["predictions"])
    rows = [json.loads(line) for line in STREAM.read_bytes().splitlines()]
    result, by_arm = audit(jobs, roles, rows)
    panel.checked(RUNTIME, receipt["runtime"])
    with closing(sqlite3.connect(DATABASE.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        result["session"] = diagnostic(db)
    result["runtime"] = panel.fingerprint(RUNTIME)
    if receipt != result:
        raise ValueError("Prediction receipt mismatch")
    return cohort, by_arm


def diagnostic(db):
    progress = recovery.status(db)
    issues = Counter()
    for name, count in db.execute("SELECT reason,count(*) FROM issues GROUP BY reason"):
        if name not in SAFE_REASONS:
            raise ValueError("Unrecognized failure category")
        issues[name] = count
    sessions = db.execute("SELECT start,deadline,stop FROM sessions").fetchall()
    if any(stop is None or not start <= stop <= limit for start, limit, stop in sessions):
        raise ValueError("Unclosed or invalid session clock")
    return {
        "progress": progress,
        "invalid_signals": dict(issues),
        "active_s": math.fsum(stop - start for start, _, stop in sessions),
    }


def connect(journal, port, deadline):
    started = time.monotonic()
    controls = plan()
    original = panel.read(Path(controls["inputs"]["anchor_source"]))["decoder"]
    client = backend.LocalServer(port, deadline)
    identity = backend.handshake(client, original)
    if identity != (panel.read(ledger.SERVER)["identity"] | {"port": port}):
        raise ValueError("Frozen Q2 configuration mismatch")
    markers = client.markers()
    if identity["markers"] != panel.digest(panel.packed(markers)):
        raise ValueError("Tokenizer drift")

    def generate(text, probabilities=True):
        return backend.complete(client, text, controls["decoder"], markers, original["lora"], probabilities)

    if not RUNTIME.exists():
        if journal.rows:
            raise ValueError("Missing runtime lock")
        journal.reserve_probes()
        checks = backend.probe(ledger.systems(), generate)
        panel.freeze(RUNTIME, {
            "identity": identity, "checks": checks, "warmup_s": time.monotonic() - started,
            "methods": panel.fingerprint(METHODS),
        })
        journal.pin("runtime", panel.fingerprint(RUNTIME))
        print("synthetic parity", len(checks), panel.fingerprint(RUNTIME), flush=True)
    else:
        journal.pin("runtime", panel.fingerprint(RUNTIME), required=True)
        runtime = panel.read(RUNTIME)
        if identity != (runtime["identity"] | {"port": port}):
            raise ValueError("Resumed host differs")
        panel.checked(METHODS, runtime["methods"])

    def ready():
        if client.query("/health").get("status") != "ok":
            raise recovery.Paused("Host unavailable before reservation")
        client.timeout()

    def measured(text):
        try:
            return generate(text)
        except signal.InvalidSignal as error:
            category = str(error)
            if category not in SAFE_REASONS:
                category = "other_invalid_signal"
            with journal.db:
                journal.db.execute("INSERT INTO issues VALUES (?, ?)", (len(journal.rows), category))
            raise

    return ready, measured


def run(args):
    _, jobs, roles = prepared()
    with (data.LOCAL / "decode.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if data.PREDICTIONS.exists() or DATABASE.exists() != args.resume:
            raise ValueError("Sealed, missing or unexpected prediction journal")
        if not args.resume:
            if STREAM.exists() or RUNTIME.exists():
                raise ValueError("Unexpected prior predictions or probes")
            DATABASE.touch(mode=0o600, exist_ok=False)
        path = DATABASE.resolve().as_uri() + "?mode=rw"
        with closing(sqlite3.connect(path, uri=True, timeout=0)) as db:
            journal = recovery.Journal(db, "native", jobs, args.resume)
            if not args.resume:
                db.execute("CREATE TABLE issues(n INTEGER PRIMARY KEY, reason TEXT NOT NULL)")
            journal.pin("methods", panel.fingerprint(METHODS), required=args.resume)
            journal.recover()
            if len(journal.rows) < len(jobs):
                budget = data.spec()["decoder"]["budget_s"]
                with journal.lease(args.slot_end, budget) as deadline:
                    ready, generate = connect(journal, args.port, deadline)
                    journal.dispatch(ready, generate)
            journal.pin("runtime", panel.fingerprint(RUNTIME), required=True)
            if journal.rows != journal.restore() or bindings(jobs, roles) != data.locked(METHODS):
                raise ValueError("Drift during decoder session")
            publish(jobs, roles, journal.rows, diagnostic(db))


def main():
    parser = argparse.ArgumentParser()
    stages = parser.add_subparsers(dest="action", required=True)
    stages.add_parser("prepare")
    stages.add_parser("check")
    stages.add_parser("verify")
    active = stages.add_parser("run")
    active.add_argument("--port", type=int, required=True)
    active.add_argument("--slot-end", type=backend.cutoff, required=True)
    active.add_argument("--released", action="store_true", required=True)
    active.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    data.local()
    if args.action == "run":
        run(args)
    elif args.action == "verify":
        print("locked logical predictions", len(verified()[1]))
    else:
        _, jobs, roles = prepared(freeze=args.action == "prepare")
        print("physical", len(jobs), "logical", len(roles), panel.fingerprint(METHODS))


if __name__ == "__main__":
    main()
