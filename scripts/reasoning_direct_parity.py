from __future__ import annotations

import os
import resource
import sys
from collections import Counter

from reasoning_direct_inputs import ARMS, inputs, official_ids, official_runtime, schedule, validate_plan
from reasoning_direct_store import digest, file_hash, frozen, implementation, read, require

CANDIDATE = "97e91ac11ddaf1625d5743e46bb9e1d8c733f1aa4acbe03d87ad7a1568ca64ad"


def checkpoint(name):
    print({"step": name, "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20},
          flush=True)
    require(not {"torch", "mlx", "onnxruntime", "ctranslate2"} & sys.modules.keys(), "Model import")


class AllowText:
    def find_spec(self, fullname, path=None, target=None):
        if fullname in ("torch", "mlx", "onnxruntime", "ctranslate2"):
            print({"blocked_import": fullname}, flush=True)
            raise ModuleNotFoundError(fullname)
        return None


def isolated_parity(study):
    sys.meta_path.insert(0, AllowText())
    frozen("scripts/reasoning_direct.py", "src/inkling_duplex/llm.py")
    path = study.local("dev_candidate")
    require(file_hash(path) == CANDIDATE, "Expected the original development candidates")
    draft = read(path)
    require(draft["asr"] == file_hash(study.public("dev_asr"))
            and draft["code"] == implementation("inputs"), "Stale candidate plan")
    data = inputs(study, "dev")
    rows = draft["requests"]
    validate_plan(rows, data)
    efforts = sorted({arm.effort for arm in ARMS})
    require(efforts == [0.0, 0.9], "Invalid effort set")
    first = os.environ.pop("DIRECT_PARITY_FIRST", None)
    effort = efforts[int(first is not None)]
    checkpoint("before_import")
    runtime, version = official_runtime()
    checkpoint("before_constructor")
    renderer = runtime.Inkling2(effort=effort)
    checkpoint("before_render")
    verified = []
    for row, (clip, view, arm) in zip(rows, schedule(data), strict=True):
        if arm.effort != effort or row["status"] in ("empty", "reserved_marker"):
            continue
        ids = official_ids(runtime, renderer, arm, data[clip, view])
        require(len(ids) == row["length"], "Official input length changed")
        if row["status"] == "ready":
            require(ids == row["ids"], "TML token mismatch")
            verified.append(row["index"])
        else:
            require(len(ids) > 256 or len(ids) < row["prefix"] + 3, "Unexplained exclusion")
    checkpoint("after_render")
    print({"effort": effort, "verified": len(verified)}, flush=True)
    expected = [
        row["index"] for row, (_, _, arm) in zip(rows, schedule(data), strict=True)
        if arm.effort == efforts[0] and row["status"] == "ready"
    ]
    if first is None:
        require(verified == expected, "Incomplete first effort")
        os.environ["DIRECT_PARITY_FIRST"] = digest([CANDIDATE, version, verified])
        os.execv(sys.executable, [sys.executable, "-B", "-S", "-u", *sys.argv])
    require(first == digest([CANDIDATE, version, expected]), "Invalid first effort")
    all_ready = [r["index"] for r in rows if r["status"] == "ready"]
    require(sorted(expected + verified) == all_ready, "Incomplete parity")
    summary = {
        "requests": len(rows), "verified": len(all_ready), "status": Counter(r["status"] for r in rows),
        "renderer": version, "code": implementation("inputs", "guard", "parity"),
        "candidate_sha256": CANDIDATE,
    }
    study.seal("dev_plan", rows, summary, ("dev_asr",))
