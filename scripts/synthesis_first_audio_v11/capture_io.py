from __future__ import annotations

import hashlib
import json
import os
from collections import Counter

from . import guard as primary

ROOT = primary.ROOT
HERE = primary.HERE / "capture"
REGISTRATION = HERE / "registration.json"
OUTPUT = ROOT / "out/synthesis/first_audio_v11"
REQUESTS = OUTPUT / "requests"
INDEX = OUTPUT / "schedule.json"
JOURNAL = OUTPUT / "reservations.jsonl"
ARCHIVE = OUTPUT / "development.json"
SUMMARY = OUTPUT / "sealed.json"
COUNT = 460


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def canonical(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()


def key(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    require(digest(path) == expected, "Changed pinned source " + path.name)


def write_once(path, value):
    raw = canonical(value) + b"\n"
    target = path.with_suffix(path.suffix + ".pending")
    with target.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    target.chmod(0o400)
    os.link(target, path)
    target.unlink()
    return hashlib.sha256(raw).hexdigest()


def log(stream, value):
    stream.write(canonical(value) + b"\n")
    stream.flush()
    os.fsync(stream.fileno())


def registration():
    verify(REGISTRATION, os.environ["SYNTHESIS_V11_CAPTURE"])
    plan = primary.read(REGISTRATION)
    require(primary.seal() == plan["text_registration"], "Changed text screen")
    for name, sha in plan["pins"].items():
        verify(ROOT / name, sha)
    previous = primary.read(primary.HERE / "continuation/test.json")
    require(
        previous["registration"] == plan["text_registration"]
        and previous["failure"] is None
        and previous["status_guard"]["status_exit"] == 0
        and [(row["task"], row["status"]) for row in previous["commands"]] == [("test", 0)],
        "Unsuccessful text gate",
    )
    expected = primary.read(primary.SPEC)["input"]
    inputs = plan["input"]
    require(
        inputs["decoder"] == expected["decoder"] and inputs["split"] == expected["split"] == "validation"
        and inputs["source_columns"] == expected["source_columns"] and inputs["order"] == expected["order_sha256"]
        and inputs["turns"] == expected["turns"] == COUNT and inputs["revision"] == expected["revision"]
        and ROOT / expected["artifact"]["allowed_path"] == ARCHIVE,
        "Changed development specification",
    )
    decoder = inputs["decoder"]
    require(
        inputs["stops"] == decoder["stops"] and inputs["readout"] == decoder["classifier_sha256"]
        and inputs["bridge"]["sha256"] == decoder["table_sha256"]
        and inputs["features"]["sha256"] == decoder["features_sha256"]
        and inputs["prompts"]["sha256"] == decoder["prompt_archive_sha256"]
        and inputs["tokenizer"]["tokenizer.json"] == decoder["tokenizer_sha256"],
        "Inconsistent input identity",
    )
    return plan


def accounting(*, check_files=False):
    pending = 0
    starts = finishes = reserved = served = failed = 0
    keys = []
    complete_lines = True
    if INDEX.is_file():
        schedule = primary.read(INDEX)
        keys = schedule["requests"]
        counts = Counter(schedule["rows"])
        require(
            len(schedule["rows"]) == COUNT and len(counts) == len(keys)
            and list(counts.items()) == [(r["key"], r["count"]) for r in keys],
            "Incomplete or duplicate physical schedule",
        )
    if JOURNAL.is_file():
        with JOURNAL.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    complete_lines = False
                    break
                event = json.loads(line)
                spec = keys[finishes]
                require(event["key"] == spec["key"] and event["index"] == finishes, "Reservation drift")
                if event["stage"] == "start":
                    require(not pending, "Repeated request")
                    pending = spec["count"]
                    reserved += pending
                    starts += 1
                else:
                    require(pending and event["stage"] in ("generated", "failure"), "Unreserved result")
                    if check_files:
                        verify(REQUESTS / f"{finishes:04d}.json", event["sha256"])
                    if event["stage"] == "failure":
                        failed += pending
                    served += pending
                    finishes += 1
                    pending = 0
    return dict(
        logical=COUNT, planned_unique=len(keys) if keys else None, reserved_unique=starts,
        finished_unique=finishes, reserved=reserved, resolved=served, failed=failed,
        unfinished=pending, unstarted=COUNT - reserved, complete_lines=complete_lines,
    )
