from __future__ import annotations

import os
from importlib.util import find_spec
from pathlib import Path

from scripts.decode_d59 import contract as frozen
from scripts.decode_d59.contract import GUARD, ORDER, ROOT, STAGES, TRIPLES, committed, prior, raw, read, save
from scripts.reasoning_audio_repair.common import checkpoint, encoded, require, sha


SOURCE = Path("scripts/decode_d59b")
PLAN = Path("experiments/decode/d59b/plan.json")
PROTOCOL = PLAN.with_name("protocol.json")
PROTOCOL_SHA = "301b9f99b8f173abfc5eec05e78d3d877f37351bbb61ae28b01ef7617e05dd01"
HELD = "224b0f6cb8edd87e36ae558d8285cd82043a0f55eeea38f43eea7782994ca2b2"
OUTPUT = ROOT / "out/decode/d59b"
RESULT = OUTPUT / "export/engine.json"
PUBLIC = PLAN.with_name("result.json")
TEST = Path("tests/test_decode_b59.py")


def protocol():
    return frozen.protocol() | {"study": "D59B"}


def zero_work(proof, plan):
    require(proof["study"] == "D59" and proof["mode"] == "synthetic" and proof["plan"] == plan
            and proof["status"] == "hold" and proof["error"] == "Rejected" and proof["previous"] is None
            and [proof["limit"], proof["deadline"]] == [256, 45] and proof["swap_initial"][1] == 745.4375
            and not {"grant_ns", "granted", "receipt", "return_code", "elapsed"}.intersection(proof)
            and all(type(proof[k]) is int and proof[k] == 0
                    for k in ("samples", "concurrent", "rss", "physical", "combined")), "d59_not_zero_work")


def held_only(root, digest, plan):
    folder = root / "synthetic"
    path = folder / "guard.json"
    require(set(root.iterdir()) == {folder} and set(folder.iterdir()) == {path}
            and sha(raw(path)) == digest and path.stat().st_nlink == 1, "d59_not_held")
    zero_work(read(path), plan)


def registration():
    payload = committed(PLAN)
    plan, spec, base = read(PLAN), read(PROTOCOL), frozen.registration()
    require(sha(raw(PROTOCOL)) == PROTOCOL_SHA == plan["protocol_sha256"]
            and plan["study"] == spec["study"] == "D59B" and spec["terminal_d59"]["sha256"] == HELD
            and spec["baseline"] == {str(frozen.PLAN): base, str(frozen.PROTOCOL): frozen.PROTOCOL_SHA}
            and plan["d59_plan_sha256"] == base and plan["d59_hold_sha256"] == HELD, "identity")
    require(OUTPUT.resolve() == OUTPUT == ROOT / spec["output"] and str(PUBLIC) == spec["aggregate"]
            and not os.path.lexists(frozen.RESULT), "output_identity")
    held_only(frozen.OUTPUT, HELD, base)
    policy = protocol()
    require(all(encoded(spec[k]) == encoded(policy[k]) for k in
                ("input", "guard", "limits", "limits_unit", "attempts", "order", "triples_stock_tiles_clause"))
            and plan["limits"] == policy["limits"] and spec["owner_outer_guard"]["free_swap_mib"] == 810
            and plan["tests"] == 45 + plan["additional_tests"] and plan["additional_tests"] > 0, "policy")
    paths = {*SOURCE.glob("*.py"), TEST, PROTOCOL}
    require(set(plan["sources"]) == {str(p) for p in paths}, "coverage")
    for path in paths:
        require(path.resolve(strict=True) == ROOT / path and checkpoint(path) == plan["sources"][str(path)], "drift")
    for name in spec["reuse"]:
        module = find_spec(f"{__package__}.{name}")
        require(module and Path(module.origin) == ROOT / frozen.SOURCE / (name + ".py"), "engine_shadow")
    return sha(payload)
