import argparse
import contextlib
import importlib.util
import io as streams
import math
import os
import re
import time
import unittest
from pathlib import Path
from urllib.parse import urlsplit

from scripts import policy_p104 as original
from scripts.policy_p104 import FETCH, FILES, Fault, check, decode, digest, encode, io, load, persist, run, sha, transfer


PUBLIC = Path("experiments/policy/p104b")
PROTOCOL = "83c6f0b2afe89745c0d998a93f61047abe3775b8353f983be312bf72da73eac8"
PLAN = decode(io.checked(PUBLIC / "plan.json", PROTOCOL, 16384))
PARENT = PLAN["parent"]
TRANSPORT = PLAN["transport"]
WORK = Path(PLAN["execution"]["private"])
INHERITED = {"synthetic": PARENT["synthetic_seconds"], "fetch": PARENT["fetch"]["seconds"]}
AVAILABLE = {k: v - INHERITED.get(k, 0) for k, v in original.LIMITS["max_seconds"].items()}


def xet_target(location):
    check(
        location.startswith("https://" + TRANSPORT["host"] + TRANSPORT["prefix"])
        and len(location) <= 32768 and all(32 < ord(c) < 127 for c in location)
        and "#" not in location and "\\" not in location, "unsafe_redirect",
    )
    parts = urlsplit(location)
    segments = parts.path.removeprefix(TRANSPORT["prefix"]).split("/")
    check(
        parts.scheme == "https" and parts.netloc == TRANSPORT["host"]
        and all(s not in (".", "..") and re.fullmatch(r"[a-zA-Z0-9._~-]+", s) for s in segments),
        "unsafe_redirect",
    )
    return parts.path + ("?" + parts.query if parts.query else "")


class Origin:
    def __init__(self, host, target, guard, connect):
        self.target = target
        self.guard = guard
        self.connect = connect
        self.client = connect(host)

    def request(self, method, target, headers):
        check(method == "GET" and target == self.target, "origin_request")
        self.headers = headers.copy()
        self.client.request(method, target, headers=headers)

    def getresponse(self):
        response = self.client.getresponse()
        if response.status != TRANSPORT["status"]:
            return response
        location = response.getheader("Location", "")
        if not location.startswith("https://" + TRANSPORT["host"] + "/"):
            return response
        with response:
            target = xet_target(location)
        self.client.close()
        self.guard()
        self.client = self.connect(TRANSPORT["host"])
        self.client.request("GET", target, headers=self.headers)
        terminal = self.client.getresponse()
        if 300 <= terminal.status < 400:
            terminal.close()
            raise Fault("onward_redirect")
        return terminal

    def close(self):
        self.client.close()


def block(file, start, size, guard, connect=transfer.connect):
    check(file in FILES, "unpinned_file")
    route = FETCH["route"].format(repo=FETCH["repo"], revision=FETCH["revision"], filename=file["name"])
    official, target = transfer.endpoint(route)
    first = True

    def connection(host):
        nonlocal first
        if not first:
            return connect(host)
        first = False
        check(host == official and "https://" + host == TRANSPORT["origin"], "origin_host")
        return Origin(host, target, guard, connect)

    return transfer.block(file, start, size, guard, connection)


def receipt(stage):
    return PUBLIC / f"{stage}.json"


def registration():
    raw = io.committed([receipt("plan"), receipt("sources")])
    lock = raw[str(receipt("sources"))]
    spec = decode(lock)
    budget = PLAN["resources"]
    check(
        sha(raw[str(receipt("plan"))]) == spec["protocol_sha256"] == PROTOCOL
        and spec["study"] == PLAN["study"] == "P104B"
        and set(spec["files"]) == set(PLAN["sources"])
        and tuple(PLAN["execution"]["stages"]) == run.STAGES
        and str(PUBLIC) == PLAN["execution"]["public"] and WORK.parent == original.WORK
        and AVAILABLE["synthetic"] == budget["synthetic_seconds_left"]
        and AVAILABLE["fetch"] == budget["fetch_seconds_left"]
        and FETCH["ceiling_bytes"] == budget["shared_ceiling_bytes"] == budget["bytes_left"] + PARENT["range"]["charged"]
        and original.PROTOCOL == PARENT["plan_sha256"] and run.registration() == PARENT["sources_sha256"],
        "source_registration",
    )
    io.pin(spec["files"])
    return sha(lock)


def failed_attempt():
    lock = PARENT["sources_sha256"]
    header, _ = run.lineage(original.WORK / lock, "fetch", lock)
    journal = run.run_journal(original.WORK / lock, header)
    check(
        header["parents"]["synthetic"] == PARENT["synthetic_sha256"]
        and journal.binding == PARENT["fetch_binding"] and journal.summary() == PARENT["fetch"]
        and not io.local(run.receipt("fetch")).exists(), "parent_history",
    )
    source = io.local(original.WORK / "source")
    ledger = io.local(source / "range")
    first = ledger / "0000.begin"
    check(set(source.iterdir()) == {ledger} and set(ledger.iterdir()) == {first}, "parent_inventory")
    record = transfer.reservation(0, FILES[0], 0, original.PROTOCOL)
    charged = {k: record[k] for k in ("attempt", "offset", "size", "charged")}
    check(encode(load(first)) == encode(record) and (charged | {"sealed": False}) == PARENT["range"], "parent_charge")
    return record


def carry(folder, record):
    prefix = folder / "range" / "0000"
    check(not any(io.local(prefix.with_suffix(s)).exists() for s in (".ok", ".block", ".end")), "inherited_payload")
    persist(prefix.with_suffix(".begin"), record)


def synthetic(guard):
    parent = run.synthetic(guard)
    spec = importlib.util.spec_from_file_location("test_policy_p104b", "tests/test_policy_p104b.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    suite = unittest.defaultTestLoader.loadTestsFromModule(module)
    result = unittest.TestResult()
    suite.run(result)
    guard()
    check(result.testsRun == 7 and result.wasSuccessful() and not result.skipped, "synthetic_failed")
    return parent | {"tests": parent["tests"] + result.testsRun, "amendment_tests": result.testsRun}


def perform(root, header, previous, guard, record):
    stage = header["stage"]
    if stage == "synthetic":
        return synthetic(guard)
    folder = root / "source"
    if stage == "fetch":
        carry(folder, record)
        result = transfer.collect(folder, guard, requester=block)
        return result | {"inherited_bytes": record["charged"], "new_bytes": result["charged_bytes"] - record["charged"]}
    return run.perform(root, folder, header, previous, guard)


def publication(header, journal):
    report = run.publication(header, journal)
    stage = header["stage"]
    check(journal.seconds <= AVAILABLE[stage], "cumulative_limit")
    if stage == "fetch":
        result = report["result"]
        blocks = sum(math.ceil(f["bytes"] / FETCH["request_bytes"]) for f in FILES)
        check(
            result["sources"] == len(FILES) and result["source_bytes"] == FETCH["source_bytes"]
            and result["interrupted"] >= 1 and result["attempts"] == blocks + result["interrupted"]
            and result["inherited_bytes"] == PARENT["range"]["charged"]
            and FETCH["source_bytes"] <= result["new_bytes"] <= PLAN["resources"]["bytes_left"]
            and result["charged_bytes"] == result["inherited_bytes"] + result["new_bytes"],
            "missing_charge",
        )
    report["resources"].update(
        inherited_seconds=INHERITED.get(stage, 0), total_seconds=INHERITED.get(stage, 0) + journal.seconds,
    )
    return report


def lineage(root, stage, lock):
    previous = {}
    parents = {"P104_synthetic": PARENT["synthetic_sha256"], "P104_failed_fetch": PARENT["fetch"]["head"]}
    for current in run.STAGES:
        header = {
            "study": PLAN["study"], "stage": current, "protocol_sha256": PROTOCOL, "sources_sha256": lock,
            "parents": parents.copy(), "schema": 1,
        }
        if current == stage:
            return header, previous
        path = receipt(current)
        supplied = io.committed([path])[str(path)]
        expected = publication(header, run.run_journal(root, header))
        check(supplied == encode(expected), "receipt_mismatch")
        if current == "synthetic":
            check(expected["result"]["passed"] is True, "synthetic_required")
        previous[current] = expected["result"]
        parents[current] = sha(supplied)
    raise Fault("stage")


def execute(stage, seconds, guard):
    lock = registration()
    guard()
    with run.exclusive(original.WORK):
        record = failed_attempt()
        persist(WORK / "binding.json", {"protocol": PROTOCOL, "sources": lock, "attempt": digest(record)})
        root = WORK / lock
        header, previous = lineage(root, stage, lock)
        journal = run.run_journal(root, header)
        path = receipt(stage)
        if journal.state != "complete":
            check(journal.state == "partial" and not io.local(path).exists(), "terminal_stage")
            seconds = min(seconds, AVAILABLE[stage] - journal.seconds)
            check(seconds >= 5, "stage_exhausted")
            guard.stop = min(guard.stop, guard.started + seconds - 0.5)
            guard()
            journal.begin(seconds)
            try:
                with guard.watch():
                    if not journal.count:
                        payload = perform(root, header, previous, guard, record)
                        run.usage(original.WORK)
                        guard()
                        journal.put(payload)
                    guard()
            except (run.Hold, KeyboardInterrupt, TimeoutError, ConnectionError, OSError) as exc:
                journal.close("partial", min(seconds, math.ceil(time.monotonic() - guard.started)), io.peak())
                cause = exc.args[0] if isinstance(exc, run.Hold) else "interrupted"
                return 3, {
                    "status": "paused", "reason": cause, "charged_seconds": journal.seconds + INHERITED.get(stage, 0),
                    "remaining_seconds": AVAILABLE[stage] - journal.seconds,
                }
            except BaseException:
                journal.close("failed", seconds, io.peak())
                raise
            journal.close("complete", min(seconds, math.ceil(time.monotonic() - guard.started)), io.peak())
        guard()
        report = publication(header, journal)
        seal = persist(path, report)
        result = {"status": "complete", "receipt_sha256": seal, "charged_seconds": report["resources"]["total_seconds"]}
        if "support" in report["result"]:
            result["veto"] = report["result"]["support"]["veto"]
        return 0, result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=run.STAGES)
    parser.add_argument("--seconds", type=int, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    os.environ.update(io.ENV)
    try:
        check(5 <= args.seconds <= AVAILABLE[args.stage], "window")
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
