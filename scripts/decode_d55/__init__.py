from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[2]
PLAN = Path("experiments/decode/d55/plan.json")
PROTOCOL = PLAN.with_name("protocol.json")
FROZEN = "6ab26c1d13adc1802abf49d838c753aac4fa70bbd8ec9d2ef5c99bb6e107a7b8"
OUTPUT = Path("out/decode/d55b")
TICK = 1280
RATE = 16000
NS = 10**9
PERIOD = NS * TICK // RATE
STAGES = ("synthetic", "inventory", "block1", "block2", "block3", "block4", "verify")


def require(condition, name):
    if not condition:
        raise ValueError(name)


def encoded(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pin(data):
    return sha(encoded(data))


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, data):
    raw = encoded(data) + b"\n"
    with NamedTemporaryFile(dir=path.parent) as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, path)
    return sha(raw)


def protocol():
    raw = (ROOT / PROTOCOL).read_bytes()
    require(sha(raw) == FROZEN, "protocol")
    return json.loads(raw)


def registration():
    require(Path.cwd() == ROOT and OUTPUT.resolve() == ROOT / OUTPUT, "workspace")
    raw = PLAN.read_bytes()
    require(raw == subprocess.check_output(["git", "show", f"HEAD:{PLAN}"],
                                            stdin=subprocess.DEVNULL, timeout=5), "uncommitted")
    plan = json.loads(raw)
    require(plan["protocol"] == FROZEN and plan["study"] == "D55", "registration")
    for table in (plan["sources"], protocol()["prior"]):
        for name, value in table.items():
            require(Path(name).resolve() == ROOT / name and digest(name) == value, "changed source " + name)
    for pattern in ("tests/test_decode_d55*.py", "scripts/decode_d55/*.py"):
        require({str(p) for p in Path().glob(pattern)} ==
                {p for p in plan["sources"] if Path(p).match(pattern)}, "unregistered source")
    return sha(raw)


from .shadow import Shadow
from .score import score_pair


__all__ = ["Shadow", "score_pair"]
