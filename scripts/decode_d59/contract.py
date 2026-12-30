from __future__ import annotations

from pathlib import Path

from scripts.decode_d56 import contract as prior
from scripts.decode_d56.contract import GUARD, ROOT, committed, raw, read, save
from scripts.reasoning_audio_repair.common import checkpoint, require, sha


PLAN = Path("experiments/decode/d59/plan.json")
PROTOCOL = PLAN.with_name("protocol.json")
RESULT = PLAN.with_name("result.json")
PROTOCOL_SHA = "345993a11efb9cbadf185b6cc3766f9ee1f3b041ffaccd970665127afdf7df4e"
OUTPUT = ROOT / "out/decode/d59"
SOURCE = Path("scripts/decode_d59")
STAGES = ("synthetic", "screen", "pace", "export", "verify")
ORDER = ("control", "control", "tiles", "clause", "clause", "tiles", "control",
         "clause", "control", "tiles", "tiles", "control", "clause")
TRIPLES = ((1, 2, 3), (6, 5, 4), (8, 9, 7), (11, 10, 12))


def protocol():
    require(sha(raw(PROTOCOL)) == PROTOCOL_SHA, "protocol_hash")
    return read(PROTOCOL)


def registration():
    require(Path.cwd() == ROOT and OUTPUT.resolve() == OUTPUT, "workspace")
    payload = committed(PLAN)
    plan, spec = read(PLAN), protocol()
    require(plan["study"] == spec["study"] == "D59" and plan["protocol_sha256"] == PROTOCOL_SHA
            and spec["order"] == list(ORDER) and spec["triples_stock_tiles_clause"] == list(map(list, TRIPLES))
            and plan["limits"] == spec["limits"] and spec["attempts"]["order"] == list(STAGES), "plan_identity")
    names = {str(p) for p in SOURCE.glob("*.py")} | {str(p) for p in Path("tests").glob("test_decode_d59*.py")}
    require(set(plan["sources"]) == names | {str(PROTOCOL)}, "source_coverage")
    for name, digest in (plan["sources"] | spec["prior"]).items():
        path = Path(name)
        require(path.resolve(strict=True) == ROOT / path and checkpoint(path) == digest, "source_drift")
    require(prior.registration() == spec["prior"][str(prior.PLAN)], "d56_registration")
    require(spec["input"]["file"] == prior.protocol()["input"]["file"]
            and spec["frozen_identity"] == prior.protocol()["parity"]
            and spec["guard"] == prior.protocol()["guard"] | {"screen": "scripts/local_gpu.py"},
            "d56_policy")
    return sha(payload)
