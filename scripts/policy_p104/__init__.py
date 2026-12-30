import contextlib
import hashlib
import json
import os
import stat
from pathlib import Path

from scripts import policy_spokenwoz as io
from scripts.reasoning_gain_store import digest, encode, sha


PUBLIC = Path("experiments/policy/p104")
PROTOCOL = "172ad2e6d356490f9667e749d97d044afc5c50f9e893a55a24ee9b13df770de9"
PLAN = io.json_object(io.checked(PUBLIC / "plan.json", PROTOCOL, 32768))
LIMITS = PLAN["execution"]
WORK = Path(LIMITS["private"])
FETCH = PLAN["acquisition"]
FILES = FETCH["files"]
RULES = PLAN["integrity"]


class Fault(ValueError):
    pass


def check(condition, code):
    if not condition:
        raise Fault(code)


def reject(*args):
    raise Fault("invalid_json")


def unique(pairs):
    value = dict(pairs)
    check(len(value) == len(pairs), "duplicate_json_field")
    return value


def decode(raw):
    return json.loads(raw, object_pairs_hook=unique, parse_constant=reject)


def load(path, limit=1 << 20):
    raw = io.read(path, limit)
    obj = decode(raw)
    check(encode(obj) == raw, "noncanonical_record")
    return obj


def persist(path, value):
    data = encode(value)
    if io.local(path).exists():
        io.checked(path, sha(data), len(data))
    else:
        io.publish(path, data)
    return sha(data)


def signature(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@contextlib.contextmanager
def verified(path, n, expected, guard):
    check(io.local(path).is_file(), "missing_source")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as file:
        info = os.fstat(file.fileno())
        check(stat.S_ISREG(info.st_mode) and info.st_size == n > 0, "source_size")
        h = hashlib.sha256()
        while part := file.read(1 << 20):
            guard()
            h.update(part)
        check(h.hexdigest() == expected, "source_digest")
        file.seek(0)
        yield file
        check(signature(info) == signature(path.lstat()) == signature(os.fstat(file.fileno())), "source_changed")
