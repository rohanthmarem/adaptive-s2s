from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "experiments/reasoning"
OUT = ROOT / "out/reasoning/direct"
PLAN = REPORTS / "direct_plan.json"
RULES = REPORTS / "direct_execution.json"
LOCK = "021c52164603dc1d68ef05997d67a7cdb0dd5b53271ea37f74d82445fe835c2b"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def timestamp():
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + "\n").encode()


def distinct(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "Duplicate JSON field")
    return obj


def parse(data):
    return json.loads(data, object_pairs_hook=distinct)


def read(path):
    require(path.is_file() and not path.is_symlink(), "Expected a regular study file")
    return parse(path.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(obj):
    return sha(encode(obj))


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rank(namespace, key):
    require(isinstance(key, str) and key and "\0" not in key, "Invalid study identifier")
    return sha(f"direct_v1\0{namespace}\0{key}".encode())


def save_bytes(path, data):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    require(not path.is_symlink(), "Unsafe study path")
    if path.exists():
        require(path.read_bytes() == data, "Conflicting existing record")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent) as temp:
        temp.write(data)
        temp.flush()
        os.fsync(temp.fileno())
        os.link(temp.name, path)


def save(path, obj):
    save_bytes(path, encode(obj))


def protocol():
    require(file_hash(PLAN) == LOCK, "Direct evaluation protocol changed")
    return read(PLAN)


def frozen(*names):
    expected = protocol()["file_sha256"]
    for name in names:
        require(file_hash(ROOT / name) == expected[name], "A frozen dependency changed")


def implementation(*names):
    return {name: file_hash(ROOT / "scripts" / f"reasoning_direct_{name}.py") for name in names}


def committed(path):
    record = subprocess.run(
        ["git", "show", f"HEAD:{path.relative_to(ROOT).as_posix()}"],
        cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True, timeout=5,
    )
    require(record.returncode == 0 and record.stdout == path.read_bytes(), "Commit the aggregate lock first")


def execution():
    committed(PLAN)
    committed(RULES)
    rules = read(RULES)
    require(rules["plan_sha256"] == LOCK and rules["version"] == 1, "Operational protocol drift")
    return rules


@dataclass(frozen=True)
class Study:
    root: Path = OUT
    reports: Path = REPORTS

    def local(self, name):
        return self.root / (name + ".json")

    def public(self, name):
        return self.reports / ("direct_" + name + ".json")

    def seal(self, name, data, summary, parents=()):
        save(self.local(name), data)
        report = {
            "stage": name,
            "protocol_sha256": LOCK,
            "artifact_sha256": digest(data),
            "parents": {k: file_hash(self.public(k)) for k in parents},
            "aggregate": summary,
        }
        save(self.public(name), report)
        return report

    def report(self, name, parents=None):
        record = read(self.public(name))
        require(record["stage"] == name and record["protocol_sha256"] == LOCK, "Mismatched lock")
        if parents is not None:
            require(set(record["parents"]) == set(parents), "Wrong study lineage")
        for parent, check in record["parents"].items():
            require(file_hash(self.public(parent)) == check, "Changed parent receipt")
        require(file_hash(self.local(name)) == record["artifact_sha256"], "Artifact changed since lock")
        return record

    def load(self, name, parents=None):
        self.report(name, parents)
        return read(self.local(name))

    def admit(self, phase):
        require(phase in ("dev", "blind"), "Unknown evaluation phase")
        if phase == "blind":
            committed(self.public("dev_predictions"))
            dev = self.report("dev_predictions", ("dev_plan", "dev_prefix"))
            require(dev["aggregate"]["activation"]["passed"] is True, "Blind stage remains closed")
