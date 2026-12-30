import argparse
import contextlib
import fcntl
import importlib.util
import io as streams
import math
import os
import signal
import stat
import time
import unittest
import zipfile
from pathlib import Path

from scripts.policy_spokenwoz_link import Monitor
from scripts.reasoning_gain_store import Journal

from . import (
    FETCH, FILES, LIMITS, PLAN, PROTOCOL, PUBLIC, WORK, Fault, check, decode, digest, encode, io, load,
    persist, sha, verified,
)
from . import archive, origin, panel, transfer


STAGES = tuple(LIMITS["stages"])
CAP = LIMITS["rss_mib"] * 1024 ** 2
DEPENDENCIES = {
    "scripts/policy_spokenwoz.py", "scripts/policy_spokenwoz_data.py", "scripts/policy_spokenwoz_eval.py",
    "scripts/policy_spokenwoz_reader.py", "scripts/policy_spokenwoz_link.py", "scripts/policy_spokenwoz_link_audit.py",
    "experiments/policy/spokenwoz/plan.json", "experiments/policy/spokenwoz_link/plan.json",
    "scripts/reasoning_gain_store.py", "experiments/encoder_v6/aeq_listen.json", "experiments/encoder_v6/aeq_f64.json",
    *(f"experiments/encoder_v6/aeq_{name}.json" for name in (
        "match_plan", "provenance_plan", "source", "identity_plan", "source_plan", "f64_plan",
    )),
    *(f"{prefix}v6_aeq_{name}.py" for prefix in ("scripts/", "tests/test_") for name in ("match", "pcm", "source", "f64")),
}


class Hold(BaseException):
    pass


class Guard:
    def __init__(self, seconds, sample=None, peak=io.peak, clock=time.monotonic):
        self.sample = sample or Monitor()
        self.peak = peak
        self.clock = clock
        self.started = clock()
        self.stop = self.started + seconds - 0.5
        self.low = self.outs = None
        self.active = False
        self.halt = None
        self()

    def __call__(self, *args):
        if self.active:
            return
        self.active = True
        try:
            if self.halt is not None:
                raise self.halt
            if self.clock() >= self.stop:
                raise Hold("deadline")
            if not 0 < self.peak() <= CAP:
                raise Hold("rss")
            pressure, used, outs = self.sample()
            if pressure != 1:
                raise Hold("pressure")
            if self.low is not None and used > self.low:
                raise Hold("swap_growth")
            if self.outs is not None and self.outs != outs:
                raise Hold("swapouts")
            self.low = used
            self.outs = outs
        except Hold as exc:
            self.halt = exc
            raise
        finally:
            self.active = False

    @contextlib.contextmanager
    def watch(self):
        old = signal.signal(signal.SIGALRM, self)
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.25, 0.25)
            self()
            yield
            self()
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old)


def receipt(stage):
    return PUBLIC / (stage + ".json")


def registration():
    raw = io.committed([receipt("plan"), receipt("sources")])
    lock = raw[str(receipt("sources"))]
    spec = decode(lock)
    check(
        sha(raw[str(receipt("plan"))]) == spec["protocol_sha256"] == PROTOCOL and
        spec["study"] == PLAN["study"] == "P104" and set(spec["files"]) == set(PLAN["sources"]) and
        set(spec["dependencies"]) == DEPENDENCIES, "source_registration",
    )
    io.pin(spec["files"] | spec["dependencies"])
    return sha(lock)


def usage(root):
    seen = set()
    size = 0
    for folder, children, names in os.walk(root, followlinks=False):
        io.local(Path(folder))
        for child in children:
            io.local(Path(folder) / child)
        for name in names:
            item = io.local(Path(folder) / name)
            check(item.is_file(), "workspace_entry")
            info = item.lstat()
            identity = (info.st_dev, info.st_ino)
            if identity not in seen:
                size += info.st_size
                seen.add(identity)
                check(len(seen) <= 4096 and size <= LIMITS["local_bytes"], "workspace_limit")
    return size


@contextlib.contextmanager
def exclusive(root):
    io.local(root).mkdir(mode=0o700, parents=True, exist_ok=True)
    check(io.local(root).stat().st_mode & 0o077 == 0, "private_workspace")
    fd = os.open(io.local(root / ".lock"), os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        metadata = os.fstat(fd)
        check(stat.S_ISREG(metadata.st_mode) and metadata.st_nlink == 1, "lock_path")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Hold("occupied") from None
        usage(root)
        yield
    finally:
        os.close(fd)


def run_journal(root, header):
    return Journal(root / "windows" / header["stage"], digest(header), 1)


def publication(header, journal):
    check(
        journal.state == "complete" and journal.count == 1 and journal.peak <= CAP and
        journal.seconds <= LIMITS["max_seconds"][header["stage"]], "missing_completion",
    )
    return header | {"resources": journal.summary(), "result": journal.read(0)}


def lineage(root, stage, lock):
    previous = {}
    parents = {}
    for current in STAGES:
        header = {
            "study": PLAN["study"], "stage": current, "protocol_sha256": PROTOCOL, "sources_sha256": lock,
            "parents": parents.copy(), "schema": 1,
        }
        if current == stage:
            return header, previous
        path = receipt(current)
        supplied = io.committed([path])[str(path)]
        expected = publication(header, run_journal(root, header))
        check(supplied == encode(expected), "receipt_mismatch")
        if current == "synthetic":
            check(expected["result"]["passed"] is True, "synthetic_required")
        if current == "fetch":
            check(expected["result"]["source_bytes"] == FETCH["source_bytes"], "source_count")
        previous[current] = expected["result"]
        parents[current] = sha(supplied)
    raise Fault("stage")


def synthetic(guard):
    class CheckedResult(unittest.TestResult):
        def startTest(self, test):
            guard()
            super().startTest(test)

    spec = importlib.util.spec_from_file_location("test_policy_p104", "tests/test_policy_p104.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    suite = unittest.defaultTestLoader.loadTestsFromModule(module)
    result = CheckedResult()
    suite.run(result)
    guard()
    check(result.testsRun == 21 and result.wasSuccessful() and not result.skipped, "synthetic_failed")
    return {"passed": True, "tests": result.testsRun, "network": False, "real_data": False}


@contextlib.contextmanager
def source_zip(folder, info, guard):
    with verified(folder / info["name"], info["bytes"], info["sha256"], guard) as stream:
        with zipfile.ZipFile(stream) as z:
            yield z


def release(folder, root, guard):
    rows = []
    for phase, info in enumerate(FILES[:2], start=1):
        with source_zip(folder, info, guard) as z:
            path = root / f"phase{phase}.json"
            if not io.local(path).exists():
                records = archive.Reader(z, phase, guard).rows()
                persist(path, {"source": info["sha256"], "records": records, "digest": digest(records)})
            saved = load(path, 8 << 20)
            check(
                saved["source"] == info["sha256"] and saved["digest"] == digest(saved["records"]),
                "catalog_checkpoint",
            )
            rows.extend(saved["records"])
    return rows


def catalog(folder, root, header, guard):
    rows = release(folder, root, guard)
    binding = digest([header, rows])
    rows = origin.annotate(rows, root, binding, guard)
    guard()
    summary = panel.population(rows)
    seal = persist(root / "roster.json", rows)
    return {"population": summary, "roster_sha256": seal, "answers_opened": False}


def evaluate(folder, root, stored, guard):
    rows = decode(io.checked(root / "roster.json", stored["roster_sha256"], 16 << 20))
    summary = panel.population(rows)
    check(summary == stored["population"], "catalog_mismatch")
    guard()
    with source_zip(folder, FILES[2], guard) as z:
        answers = archive.keys(z, guard)
    return panel.census(rows, answers, summary, guard)


def perform(root, folder, header, previous, guard):
    stage = header["stage"]
    if stage == "synthetic":
        return synthetic(guard)
    if stage == "fetch":
        return transfer.collect(folder, guard)
    if stage == "catalog":
        return catalog(folder, root / "catalog", header, guard)
    if stage == "census":
        return evaluate(folder, root / "catalog", previous["catalog"], guard)
    check(stage == "verify", "stage")
    rebuilt = catalog(folder, root / "verify", header, guard)
    check(rebuilt == previous["catalog"], "catalog_replay")
    recomputed = evaluate(folder, root / "verify", rebuilt, guard)
    check(recomputed == previous["census"], "census_replay")
    return {
        "catalog_replay": True, "key_replay": True, "all_sources_rehashed": True,
        "roster_sha256": rebuilt["roster_sha256"], "join_sha256": recomputed["join_sha256"],
        "support": recomputed["support"],
    }


def execute(stage, seconds, guard):
    lock = registration()
    guard()
    root = WORK / lock
    with exclusive(WORK):
        header, previous = lineage(root, stage, lock)
        journal = run_journal(root, header)
        path = receipt(stage)
        if journal.state != "complete":
            check(journal.state == "partial" and not io.local(path).exists(), "terminal_stage")
            remaining = LIMITS["max_seconds"][stage] - journal.seconds
            check(remaining >= 5, "stage_exhausted")
            seconds = min(seconds, remaining)
            guard.stop = min(guard.stop, guard.started + seconds - 0.5)
            guard()
            journal.begin(seconds)
            try:
                with guard.watch():
                    if not journal.count:
                        payload = perform(root, WORK / "source", header, previous, guard)
                        usage(WORK)
                        guard()
                        journal.put(payload)
                    guard()
            except (Hold, KeyboardInterrupt, TimeoutError, ConnectionError, OSError) as exc:
                charge = min(seconds, math.ceil(time.monotonic() - guard.started))
                journal.close("partial", charge, io.peak())
                cause = exc.args[0] if isinstance(exc, Hold) else "interrupted"
                return 3, {"status": "paused", "reason": cause, "charged_seconds": journal.seconds}
            except BaseException:
                journal.close("failed", seconds, io.peak())
                raise
            journal.close("complete", min(seconds, math.ceil(time.monotonic() - guard.started)), io.peak())
        guard()
        report = publication(header, journal)
        seal = persist(path, report)
        result = {"status": "complete", "receipt_sha256": seal, "charged_seconds": journal.seconds}
        if "support" in report["result"]:
            result["veto"] = report["result"]["support"]["veto"]
        return 0, result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--seconds", type=int, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    os.environ.update(io.ENV)
    try:
        check(5 <= args.seconds <= LIMITS["max_seconds"][args.stage], "window")
        with contextlib.redirect_stdout(streams.StringIO()), contextlib.redirect_stderr(streams.StringIO()):
            code, status = execute(args.stage, args.seconds, Guard(args.seconds))
    except Hold as exc:
        code, status = 3, {"status": "hold", "reason": exc.args[0]}
    except BaseException as exc:
        cause = exc.args[0] if isinstance(exc, Fault) else type(exc).__name__
        code, status = 4, {"status": "blocked", "reason": cause}
    print(encode({"stage": args.stage, **status}).decode("ascii"), flush=True)
    return code
