import argparse
import contextlib
import importlib.util
import io as streams
import math
import os
import time
import unittest
from pathlib import Path, PurePosixPath

from scripts import policy_p104b as prior
from scripts.policy_p104 import (
    FILES, LIMITS, WORK, Fault, archive, check, decode, digest, encode, io, panel, persist, run, sha,
)


PUBLIC = Path("experiments/policy/p104c")
PROTOCOL = "7462d654f3612b1a5492d283002c50638e2c0d58ed825db53c858b13c65d7ceb"
PLAN = decode(io.checked(PUBLIC / "plan.json", PROTOCOL, 16384))
PARENT = PLAN["parent"]
PINS = PARENT["sha256"]
ADMISSION = PLAN["admission"]
EXECUTION = PLAN["execution"]
STAGES = tuple(EXECUTION["stages"])
SECONDS = EXECUTION["max_seconds"]
PRIVATE = Path(EXECUTION["private"])
INVENTORY = prior.WORK / PINS["sources"]


class AnswerView:
    def __init__(self, z, guard):
        guard()
        members = archive.members(z, answers=True)
        fork = ADMISSION["metadata"]
        target = PurePosixPath(fork["target"])
        companion = PurePosixPath("__MACOSX") / target.with_name("._" + target.name)
        check(str(companion) == fork["path"] and str(target) in ADMISSION["data_bytes"], "fork_target")
        expected = ADMISSION["data_bytes"] | {fork["path"]: fork["bytes"]}
        selected = {name: item.file_size for name, item in members.items() if archive.target(name)}
        check(selected == expected and all(members[k].filename == k for k in expected), "answer_inventory")
        resource = members[fork["path"]]
        raw = archive.content(z, resource, fork["bytes"], guard)
        check(raw.startswith(bytes.fromhex(fork["prefix_hex"])) and sha(raw) == fork["sha256"], "fork_identity")
        self.entries = tuple(item for item in z.infolist() if item is not resource)
        check(len(self.entries) + 1 == len(z.infolist()), "fork_count")
        self.archive = z

    def infolist(self):
        return self.entries

    def open(self, item):
        check(item in self.entries, "excluded_member")
        return self.archive.open(item)


def evaluate(folder, root, catalog, guard):
    rows = decode(io.checked(root / "roster.json", catalog["roster_sha256"], 16 << 20))
    summary = panel.population(rows)
    check(encode(summary) == encode(catalog["population"]) and catalog["answers_opened"] is False, "catalog_mismatch")
    guard()
    with run.source_zip(folder, FILES[2], guard) as z:
        answers = archive.keys(AnswerView(z, guard), guard)
    return panel.census(rows, answers, summary, guard)


def replay(folder, root, header, catalog, census, guard):
    rebuilt = run.catalog(folder, root, header, guard)
    check(encode(rebuilt) == encode(catalog), "catalog_replay")
    recomputed = evaluate(folder, root, rebuilt, guard)
    check(encode(recomputed) == encode(census), "census_replay")
    return {
        "catalog_replay": True, "key_replay": True, "all_sources_rehashed": True,
        "roster_sha256": rebuilt["roster_sha256"], "join_sha256": recomputed["join_sha256"],
        "support": recomputed["support"],
    }


def receipt(stage):
    return PUBLIC / f"{stage}.json"


def registration():
    raw = io.committed([receipt("plan"), receipt("sources")])
    lock = raw[str(receipt("sources"))]
    spec = decode(lock)
    check(
        sha(raw[str(receipt("plan"))]) == spec["protocol_sha256"] == PROTOCOL
        and spec["study"] == PLAN["study"] == "P104C" and set(spec["files"]) == set(PLAN["sources"])
        and prior.registration() == PINS["sources"] and prior.PROTOCOL == PINS["plan"]
        and STAGES == ("synthetic", "census", "verify") and str(PUBLIC) == EXECUTION["public"]
        and PRIVATE.parent == WORK and PRIVATE != prior.WORK
        and SECONDS["synthetic"] + 2 == LIMITS["max_seconds"]["synthetic"]
        and SECONDS["census"] + SECONDS["verify"] == LIMITS["max_seconds"]["verify"]
        and FILES[2] == {"name": ADMISSION["archive"], "bytes": ADMISSION["bytes"], "sha256": ADMISSION["sha256"]},
        "source_registration",
    )
    io.pin(spec["files"] | {str(prior.receipt(k)): v for k, v in PINS.items()})
    return sha(lock)


def failed_window(journal, fingerprints):
    check(
        journal.state == "failed" and journal.events == len(fingerprints) == 2 and journal.count == 0
        and not journal.pending and not journal.interruptions, "census_history",
    )
    start, stop = [
        decode(io.checked(journal.root / f"{index:06}.json", fingerprint, 4096))["data"]
        for index, fingerprint in enumerate(fingerprints)
    ]
    check(
        start["type"] == "begin" and stop["type"] == "close" and stop["outcome"] == "failed"
        and start["reserve"] == journal.seconds == stop["seconds"] <= LIMITS["max_seconds"]["census"],
        "census_reservation",
    )
    return journal.summary()


def inherited():
    binding = {"protocol": prior.PROTOCOL, "sources": PINS["sources"], "attempt": digest(prior.failed_attempt())}
    io.checked(prior.WORK / "binding.json", digest(binding), 4096)
    header, previous = prior.lineage(INVENTORY, "census", PINS["sources"])
    journal = run.run_journal(INVENTORY, header)
    failure = failed_window(journal, PARENT["census"]["event_files_sha256"])
    catalog = previous["catalog"]
    check(
        not any(io.local(prior.receipt(stage)).exists() for stage in ("census", "verify"))
        and catalog["roster_sha256"] == PARENT["roster_sha256"] and catalog["answers_opened"] is False
        and previous["fetch"]["charged_bytes"] == 303901441, "inventory_history",
    )
    return catalog, failure


def synthetic(guard):
    first = prior.synthetic(guard)
    spec = importlib.util.spec_from_file_location("test_policy_p104c", "tests/test_policy_p104c.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    suite = unittest.defaultTestLoader.loadTestsFromModule(module)
    result = unittest.TestResult()
    suite.run(result)
    guard()
    check(result.testsRun == 8 and result.wasSuccessful() and not result.skipped, "synthetic_failed")
    return {
        "passed": True, "tests": first["tests"] + result.testsRun, "metadata_tests": result.testsRun,
        "real_data": False, "network": False,
    }


def perform(root, header, catalog, previous, guard):
    if header["stage"] == "synthetic":
        return synthetic(guard)
    folder = INVENTORY / "source"
    if header["stage"] == "census":
        return evaluate(folder, INVENTORY / "catalog", catalog, guard)
    check(header["stage"] == "verify", "stage")
    return replay(folder, root / "verify", header, catalog, previous["census"], guard)


def publication(header, journal):
    report = run.publication(header, journal)
    stage = header["stage"]
    check(journal.seconds <= SECONDS[stage], "stage_budget")
    if stage == "synthetic":
        check(report["result"]["passed"] is True and report["result"]["tests"] == 36, "synthetic_required")
    else:
        support = report["result"]["support"]
        check(support["model_authorized"] is False and support["training_allowed"] is False, "scope")
    return report


def lineage(root, stage, lock, failure):
    parents = {"P104B_catalog": PINS["catalog"], "P104B_failed_census": failure["head"]}
    previous = {}
    for current in STAGES:
        header = {
            "study": PLAN["study"], "schema": 1, "protocol_sha256": PROTOCOL, "sources_sha256": lock,
            "stage": current, "parents": parents.copy(), "failed_census_seconds": failure["seconds"],
        }
        if current == stage:
            return header, previous
        path = receipt(current)
        supplied = io.committed([path])[str(path)]
        expected = publication(header, run.run_journal(root, header))
        check(supplied == encode(expected), "receipt_mismatch")
        parents[current] = sha(supplied)
        previous[current] = expected["result"]
    raise Fault("stage")


def execute(stage, seconds, guard):
    lock = registration()
    guard()
    with run.exclusive(WORK):
        catalog, failure = inherited()
        persist(PRIVATE / "binding.json", {"protocol": PROTOCOL, "sources": lock, "failure": failure})
        root = PRIVATE / lock
        header, previous = lineage(root, stage, lock, failure)
        journal = run.run_journal(root, header)
        path = receipt(stage)
        if journal.state != "complete":
            check(journal.state == "partial" and not io.local(path).exists(), "terminal_stage")
            seconds = min(seconds, SECONDS[stage] - journal.seconds)
            check(seconds >= 5, "stage_exhausted")
            guard.stop = min(guard.stop, guard.started + seconds - 0.5)
            guard()
            journal.begin(seconds)
            try:
                with guard.watch():
                    if not journal.count:
                        payload = perform(root, header, catalog, previous, guard)
                        run.usage(WORK)
                        guard()
                        journal.put(payload)
                    guard()
            except run.Hold as exc:
                journal.close("partial", min(seconds, math.ceil(time.monotonic() - guard.started)), io.peak())
                return 3, {
                    "status": "paused", "reason": exc.args[0], "charged_seconds": journal.seconds,
                    "remaining_seconds": SECONDS[stage] - journal.seconds,
                }
            except BaseException:
                journal.close("failed", seconds, io.peak())
                raise
            journal.close("complete", min(seconds, math.ceil(time.monotonic() - guard.started)), io.peak())
        guard()
        report = publication(header, journal)
        result = {"status": "complete", "receipt_sha256": persist(path, report), "charged_seconds": journal.seconds}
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
        check(5 <= args.seconds <= SECONDS[args.stage], "window")
        with contextlib.redirect_stdout(streams.StringIO()), contextlib.redirect_stderr(streams.StringIO()):
            code, status = execute(args.stage, args.seconds, run.Guard(args.seconds))
    except run.Hold as exc:
        code, status = 3, {"status": "hold", "reason": exc.args[0]}
    except BaseException as exc:
        cause = exc.args[0] if isinstance(exc, Fault) else type(exc).__name__
        code, status = 4, {"status": "blocked", "reason": cause}
    print(encode({"stage": args.stage, **status}).decode("ascii"), flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
