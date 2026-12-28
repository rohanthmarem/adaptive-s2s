from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import json
import os
import re
import resource
import signal
import sqlite3
import stat
import sys
import tempfile
import time
import unittest
import zipfile
from contextlib import closing
from datetime import datetime
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from scripts.reasoning_direct_store import ROOT, digest, file_hash, parse, read, require, save, save_bytes, sha, timestamp
from scripts.reasoning_multicat import audit, training_turns

REGISTRY = ROOT / "experiments/reasoning/multicat"
PROTOCOL = REGISTRY / "protocol.json"
PIN = "6c1487c84f8a3eb7e1892d49ed5dfd2220c2d93f32720df687ac1dc50ae665d1"
RELEASED_SCHEMA = "1bf31309b32cbb5480bdaa0381ef15f67a8c51a9ae4927591b552ff36326861d"
ARCHIVE = "5ea4c8a6cae95acede91ae9ab1097d64e7cdfabfe4e7f965fea2555d8b87b422"
WORK = ROOT / "out/reasoning/multicat"
FILES = (
    "scripts/reasoning_multicat.py",
    "scripts/reasoning_multicat_stage.py",
    "tests/test_reasoning_multicat.py",
    "scripts/reasoning_direct_store.py",
    "scripts/synthesis_focus_slot.py",
    "scripts/guard_spoken_reasoning.py",
    "scripts/synthesis_focus_guard.py",
)


class Stop(BaseException):
    pass


class Monitor:
    def __init__(self, limits):
        from guard_spoken_reasoning import pressure
        from synthesis_focus_guard import swap
        from synthesis_focus_slot import MacMemory

        self.memory, self.level, self.swap = MacMemory(), pressure, swap
        self.memory.available()
        self.outs = self.memory.stats.remaining[3]
        self.low = swap()[0]
        self.limits = limits
        self.stop = datetime.fromisoformat(limits["stop_before_utc"]).timestamp() - 5
        self.log = dict(samples=0, min_free_inactive_gib=1e6, peak_rss_mib=0, max_pressure=0,
                        swap_growth_mib=0, swapouts=0, nice=os.getpriority(os.PRIO_PROCESS, 0))

    def check(self, launch=False):
        self.memory.available()
        level = self.level()
        stats = self.memory.stats
        available = (stats.free + stats.inactive) * resource.getpagesize() / 2**30
        used = self.swap()[0]
        self.low = min(self.low, used)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        log = self.log
        log.update(samples=log["samples"] + 1,
                   min_free_inactive_gib=min(log["min_free_inactive_gib"], available),
                   peak_rss_mib=max(log["peak_rss_mib"], rss),
                   max_pressure=max(log["max_pressure"], level),
                   swap_growth_mib=max(log["swap_growth_mib"], used - self.low),
                   swapouts=stats.remaining[3] - self.outs)
        checks = {
            "time": time.time() < self.stop,
            "priority": log["nice"] >= 10,
            "rss": rss < self.limits["peak_mib_exclusive"],
            "pressure": level == self.limits["pressure"],
            "swap": used <= self.low and log["swapouts"] == 0,
            "available": available >= self.limits["launch_free_inactive_gib" if launch else "live_free_inactive_gib"],
        }
        for reason, ok in checks.items():
            if not ok:
                raise Stop(reason)

    def __enter__(self):
        self.check(launch=True)
        signal.signal(signal.SIGALRM, lambda *_: self.check())
        signal.setitimer(signal.ITIMER_REAL, 0.10, 0.10)
        return self

    def __exit__(self, *err):
        signal.setitimer(signal.ITIMER_REAL, 0)
        if err[0] is None:
            self.check()


def get(url, limit, guard, receipt):
    parts = urlsplit(url)
    require(parts.scheme == "https" and parts.netloc in {"zenodo.org", "dataverse.asu.edu"}, "origin")
    path = parts.path + ("?" + parts.query if parts.query else "")
    conn = http.client.HTTPSConnection(parts.netloc, timeout=7)
    guard.check()
    try:
        conn.request("GET", path, headers={"Accept-Encoding": "identity",
                                          "User-Agent": "Python-http.client (public research feasibility audit)"})
        response = conn.getresponse()
        receipt.update(status=response.status, bytes=0)
        require(response.status == 200 and response.getheader("Content-Encoding", "identity") == "identity", "access")
        require(int(response.getheader("Content-Length", "0")) <= limit, "download_size")
        data = bytearray()
        while len(data) < limit:
            part = response.read(min(65536, limit - len(data)))
            if not part:
                break
            data.extend(part)
            receipt["bytes"] = len(data)
            guard.check()
        require(len(data) < limit or response.isclosed(), "download_limit")
        receipt["sha256"] = sha(data)
        return bytes(data)
    finally:
        conn.close()


def database_bytes(data, source):
    require(len(data) <= source["zip_max_bytes"], "zip_limit")
    require(hashlib.md5(data, usedforsecurity=False).hexdigest() == source["md5"], "zip_checksum")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        members = archive.infolist()
        require(len(members) <= 10, "member_count")
        for info in members:
            path = PurePosixPath(info.filename)
            require(not path.is_absolute() and ".." not in path.parts and "\\" not in info.filename,
                    "unsafe_member")
            require(not info.flag_bits & 1 and not stat.S_ISLNK(info.external_attr >> 16), "unsafe_type")
        matches = [m for m in members if PurePosixPath(m.filename).name == "multicat.db" and not m.is_dir()]
        require(len(matches) == 1, "database_name")
        member = matches[0]
        limit = source["db_max_bytes"]
        require(0 < member.file_size <= limit, "database_size")
        with archive.open(member, "r") as stream:
            payload = stream.read(limit + 1)
        require(len(payload) == member.file_size and payload.startswith(b"SQLite format 3\x00"), "database_format")
        return payload


def source_hashes():
    return {name: file_hash(ROOT / name) for name in FILES}


def schema_digest(db):
    uri = db.resolve().as_uri() + "?mode=ro&immutable=1"
    schema = {}
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        conn.execute("PRAGMA query_only = ON")
        conn.execute("PRAGMA trusted_schema = OFF")
        for database, name, kind, *_ in conn.execute("PRAGMA table_list"):
            if database != "main" or kind != "table" or name.startswith("sqlite_"):
                continue
            require(re.fullmatch("[a-zA-Z0-9_]+", name), "table")
            columns = conn.execute(f'PRAGMA table_info("{name}")')
            schema[name] = [(c[1], c[2], c[3], c[5]) for c in columns]
    return digest(schema)


def checks():
    sys.path.insert(0, str(ROOT / "tests"))
    suite = unittest.defaultTestLoader.loadTestsFromName("test_reasoning_multicat")
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    require(result.testsRun > 0 and result.wasSuccessful() and not result.skipped, "synthetic_checks")
    return result.testsRun


def census(config, guard, report, resume):
    require(WORK.resolve() == WORK, "work_path")
    manifest, source = config["manifest"], config["label_release"]
    budget = manifest["max_bytes"]
    if resume:
        first = read(WORK / "receipt.json")
        require(first == read(REGISTRY / "attempt_01.json") and first["protocol_sha256"] == PIN
                and first["failure"] == "utterance_schema", "prior_attempt")
        require(not (WORK / "resume_started.json").exists(), "already_attempted")
        report.update(previous=digest(first), cached_zip=True)
        save(WORK / "resume_started.json", report)
        archive = (WORK / "multicat.db.zip").read_bytes()
        require(sha(archive) == first["labels"]["sha256"] == ARCHIVE, "cached_archive")
        budget -= 2 * first["manifest"]["bytes"]
    else:
        WORK.mkdir(mode=0o700, exist_ok=False, parents=True)
        save(WORK / "started.json", report)
    report.update(stage="manifest", manifest={}, labels={})
    data = parse(get(manifest["release"], budget, guard, report["manifest"]))
    require(data["status"] == "OK" and data["totalCount"] == len(data["data"]), "partial_metadata")
    guard.check()
    report["stage"] = "archive"
    if resume:
        report["labels"].update(bytes=len(archive), sha256=sha(archive), downloaded_bytes=0)
    else:
        archive = get(source["release"], source["zip_max_bytes"], guard, report["labels"])
    payload = database_bytes(archive, source)
    report["labels"].update(md5=source["md5"], db_bytes=len(payload), db_sha256=sha(payload))
    save_bytes(WORK / "multicat.db.zip", archive)
    save(WORK / "attribution.json", source)
    guard.check()
    report["stage"] = "training"
    train = config["split"]["train_trial_team"]
    with tempfile.TemporaryDirectory(dir=WORK) as folder:
        db = Path(folder) / "train_query.db"
        db.write_bytes(payload)
        db.chmod(0o400)
        report["schema_sha256"] = schema_digest(db)
        require(report["schema_sha256"] == RELEASED_SCHEMA, "released_schema")
        rows, bad, schema = training_turns(db, train, config["pairing"]["punctuation"])
    guard.check()
    report.update(schema=schema, result=audit(rows, train, data["data"], bad, config))
    require(file_hash(PROTOCOL) == PIN and report["code_sha256"] == source_hashes(), "changed_registration")


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("check", "census", "resume"))
    ap.add_argument("--freeze")
    args = ap.parse_args()
    require(file_hash(PROTOCOL) == PIN, "protocol")
    config = read(PROTOCOL)
    guard = Monitor(config["limits"])
    start = time.monotonic()
    report = dict(started=timestamp(), stage="preflight", protocol_sha256=PIN, guard=guard.log, ok=False)
    try:
        with guard:
            report.update(stage="checks", code_sha256=source_hashes())
            report["synthetic_passed"] = checks()
            if args.action in ("census", "resume"):
                require(re.fullmatch(r"[0-9a-f]{40}", args.freeze or ""), "freeze")
                report["freeze"] = args.freeze
                guard.check(launch=True)
                census(config, guard, report, args.action == "resume")
        report.update(stage="released", ok=True)
    except (Exception, Stop) as exc:
        if type(exc) in (ValueError, Stop) and re.fullmatch("[a-z_]{1,54}", str(exc)):
            report["failure"] = str(exc)
        else:
            report["failure"] = type(exc).__name__
        if isinstance(exc, sqlite3.Error):
            report["sqlite_error"] = getattr(exc, "sqlite_errorname", "unknown")
    finally:
        report.update(ended=timestamp(), wall_seconds=round(time.monotonic() - start, 4))
        if args.action in ("census", "resume") and WORK.is_dir():
            save(WORK / ("resume_receipt.json" if args.action == "resume" else "receipt.json"), report)
        print(json.dumps(report, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
