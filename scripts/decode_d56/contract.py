from __future__ import annotations

import json
import subprocess
from pathlib import Path

from scripts.reasoning_audio_repair.common import ROOT, checkpoint, encoded, require, sha, write_once
from scripts.reasoning_audio_repair.weight_header import unique


PLAN = Path("experiments/decode/d56/plan.json")
PROTOCOL = PLAN.with_name("protocol.json")
NATIVE = PLAN.with_name("native.json")
RESULT = PLAN.with_name("result.json")
PROTOCOL_SHA = "364cf05bc7e85348e3e6b74b3f6b5146452f0bd872fcce919045ead2483f4f7f"
OUTPUT = ROOT / "out/decode/d56"
BUILD = OUTPUT / "build"
SOURCE = Path("scripts/decode_d56/route.cpp")
GUARD = Path("out/encoder_v6/voice_lane30.py")
STAGES = ("synthetic", "build", "fixture", "pace", "export", "verify")
ORDER = ("control", "control", "tiles", "tiles", "control", "tiles", "control", "control", "tiles")
PAIRS = ((1, 2), (4, 3), (6, 5), (7, 8))


def raw(path, cap=4 << 20):
    path = path.absolute()
    require(path.resolve(strict=True) == path and path.is_file() and 0 < path.stat().st_size <= cap, "sealed_file")
    return path.read_bytes()


def committed(path):
    data = raw(path)
    expected = subprocess.check_output(["git", "show", "HEAD:" + str(path)], stdin=subprocess.DEVNULL, timeout=5)
    require(data == expected, "commit_required")
    return data


def read(path):
    value = json.loads(raw(path), object_pairs_hook=unique)
    encoded(value)
    return value


def save(path, value):
    payload = encoded(value) + b"\n"
    require(not path.exists(), "receipt_exists")
    write_once(path, payload)
    return sha(payload)


def protocol():
    data = raw(PROTOCOL)
    require(sha(data) == PROTOCOL_SHA, "changed_protocol")
    return json.loads(data, object_pairs_hook=unique)


def registration():
    require(Path.cwd() == ROOT and OUTPUT.resolve() == OUTPUT, "workspace")
    payload = committed(PLAN)
    plan = json.loads(payload, object_pairs_hook=unique)
    spec = protocol()
    require(plan["study"] == spec["study"] == "D56" and plan["protocol_sha256"] == PROTOCOL_SHA
            and spec["order"] == list(ORDER) and spec["pairs"] == list(map(list, PAIRS))
            and spec["attempts"]["order"] == list(STAGES) and plan["limits"] == spec["limits"],
            "plan_identity")
    names = {str(p) for p in SOURCE.parent.glob("*.py")} | {str(SOURCE), str(GUARD)}
    names.update(str(p) for p in Path("tests").glob("test_decode_d56*.py"))
    require(names <= plan["sources"].keys() and all(plan["sources"][k] == v for k, v in spec["priors"].items()),
            "source_coverage")
    for name, expected in plan["sources"].items():
        path = Path(name)
        require(path.resolve(strict=True) == ROOT / path and checkpoint(path) == expected, "changed_source")
    return sha(payload)
