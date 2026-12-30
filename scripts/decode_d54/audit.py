import hashlib
import json
import os
import stat
import sys
from pathlib import Path

from .proof import assess
from .schema import Metadata, require


ROOT = Path(__file__).resolve().parents[2]
FROZEN = "2e831970a17199c15376b17a5a84e5ae8908edf83cfd0923a57bd4fb6188eebb"
PLANS = Path("experiments/decode/d54")
SOURCES = (
    "scripts/decode_d54/audit.py", "scripts/decode_d54/proof.py", "scripts/decode_d54/schema.py",
    "tests/test_decode_d54.py", "tests/test_decode_d54_schema.py",
)


def signature(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def digest(fd, length):
    result = hashlib.sha256()
    for at in range(0, length, 65536):
        size = min(length - at, 65536)
        block = os.pread(fd, size, at)
        require(len(block) == size, "truncated file")
        result.update(block)
    return result.hexdigest()


def checked(path, pin, maximum, visit):
    require(path.absolute() == path.resolve(strict=True), "symlink")
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= maximum, "file identity")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        require(signature(os.fstat(fd)) == signature(info), "open identity")
        require(digest(fd, info.st_size) == pin, "file binding")
        result = visit(stream)
        require(digest(fd, info.st_size) == pin and signature(os.fstat(fd)) == signature(info)
                and signature(path.lstat()) == signature(info) and path.absolute() == path.resolve(strict=True),
                "changed file binding")
        return result


def registration(implementation):
    require(Path.cwd() == ROOT, "working directory")
    plan = checked(PLANS / "plan.json", FROZEN, 65536, json.load)
    sealed = checked(PLANS / "implementation.json", implementation, 65536, json.load)
    require(sealed["plan_sha256"] == FROZEN and set(sealed["source_sha256"]) == set(SOURCES), "scope")
    for pins in (plan["identity"]["source_sha256"], sealed["source_sha256"]):
        for path, pin in pins.items():
            checked(Path(path), pin, 4 * 2**20, lambda stream: None)
    return plan["identity"]


def inspect(stream):
    parser = Metadata(stream)
    result = assess(parser.parse())
    return result | {"metadata_bytes": 8 * 2**20 - parser.remaining}


def run(implementation):
    identity = registration(implementation)
    graph = Path(identity["graph"])
    pin = identity["graph_sha256"]
    result = checked(graph, pin, identity["limits"]["graph_mib"] * 2**20, inspect)
    require(registration(implementation) == identity, "changed registration")
    return {"study": "D54", "plan_sha256": FROZEN, "implementation_sha256": implementation,
            "graph_sha256": pin, "scope": "static_only", "source_contract": "same_owner_append_until_reset",
            "runtime_execution": False, "speech_access": False, "timings_read": False, **result}


if __name__ == "__main__":
    require(len(sys.argv) == 2 and len(sys.argv[1]) == 64 and
            all(c in "0123456789abcdef" for c in sys.argv[1]), "expected implementation SHA256")
    print(json.dumps(run(sys.argv[1]), sort_keys=True, separators=(",", ":"), allow_nan=False))
