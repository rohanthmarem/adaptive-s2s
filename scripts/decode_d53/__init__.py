import json
import subprocess
from pathlib import Path

from scripts import decode_d51, decode_d52
from scripts.decode_d51 import ROOT, digest, read, require


SOURCE = Path("scripts/decode_d53")
PLANS = Path("experiments/decode/d53")
OUTPUT = Path("out/decode/d53")
API = OUTPUT / "build/api"
PROTOCOL = PLANS / "plan.json"
PLAN = PLANS / "implementation.json"
D52 = decode_d52.PLANS / "summary.json"
FROZEN = "a3e6e415403e85045e41d75460c7bb0705d614472b1408877e73f8831e253630"
D52_DIGEST = "ee7e76812b4a7256f7c398bc34e084a775aed30ad16866e2fa23a5c300f1535c"


def decision(summary, *, terminal=False):
    fallback = ("wheel", "staged", "rejected_diagnostic")
    if terminal and summary is None:
        return fallback
    require(not terminal and isinstance(summary, dict) and summary.get("study") == "D52"
            and summary.get("asr_only") is True and summary.get("promotion") is False
            and summary.get("exposed_inputs") == 4, "missing D52 closure")
    checks = summary.get("comparisons", {})
    require(set(checks) == {"wheel", "rebuilt", "parked", "staged"}, "D52 controls")
    allowed = {"identity", "misses", "excess", "paired", "worst", "median_eof", "worst_eof", "turn_cpu", "foreground"}
    failures = set()
    for name, row in checks.items():
        failed = row.get("failed")
        require(isinstance(failed, list) and len(failed) == len(set(failed))
                and set(failed) <= allowed and row.get("identity") is ("identity" not in failed), name)
        failures.update(failed)
    require(summary.get("qualified") is (not failures), "D52 decision")
    if not failures:
        return "parked_staged", "parked_staged", "qualified"
    if failures <= {"misses", "excess", "paired"}:
        return "wheel", "parked_staged", "rejected_diagnostic"
    return fallback


def configuration(matched):
    require(digest(PROTOCOL) == FROZEN, "D53 design")
    design = read(PROTOCOL)
    require(matched in ("staged", "parked_staged"), "frontend branch")
    spec = design["branch"][matched]
    plan = decode_d51.protocol()
    inputs, ordered = design["inputs"], plan["qualification"]["ordered"]
    require(plan["source"] == inputs["source"] and [row["id"] for row in ordered] == inputs["ordered_ids"]
            and [row["stop"] - row["start"] for row in ordered] == inputs["samples"], "D53 development selection")
    arms = spec["order"]
    workers = [[arm, 0, 1] for arm in arms] + [[arm, 2, 3] for arm in reversed(arms)]
    plan["qualification"].update(arms=arms, workers=workers)
    plan["limits"].update(build={"seconds": 90, "mib": 2048}, asr={"seconds": spec["asr_seconds"], "mib": 2560})
    return plan | {"study": "D53", "branch": spec, "design": design}


def mode(plan, arm):
    require(arm in plan["qualification"]["arms"], "unregistered arm")
    target = plan["branch"]["matched"] if arm == "early" else arm
    if plan["branch"]["native_parent"] == "D52":
        return decode_d52.select_mode(target)
    return target, None, 0


def protocol():
    require(digest(D52) == D52_DIGEST, "D52 source")
    reference, matched, status = decision(read(D52))
    plan = configuration(matched)
    return plan | {"reference": reference, "control_status": status}


def registration():
    require(Path.cwd() == ROOT, "working directory")
    tracked = subprocess.check_output(["git", "show", f"HEAD:{PLAN}"], stdin=subprocess.DEVNULL, timeout=5)
    require(tracked == PLAN.read_bytes(), "uncommitted registration")
    lock, plan = json.loads(tracked), protocol()
    require(lock["protocol"] == FROZEN and lock["d52_summary"] == D52_DIGEST
            and lock["predecessor"] == [plan["reference"], plan["branch"]["matched"], plan["control_status"]]
            and lock["branch"] == plan["branch"] and lock["limits"] == plan["limits"], "D53 registration")
    require(read(decode_d51.PLANS / "summary.json")["qualified"] is False, "D51 status")
    expected = {str(item) for item in SOURCE.iterdir() if item.is_file()} | {"tests/test_decode_d53.py"}
    require(set(lock["sources"]) == expected, "implementation file set")
    for sources in (plan["design"]["pins"], lock["sources"], plan["source_sha256"], read(decode_d51.PLAN)["sources"],
                    read(decode_d52.PROTOCOL)["sources"], read(decode_d52.PLAN)["sources"]):
        for name, pin in sources.items():
            if name == str(decode_d51.PANELS):
                require(pin == lock["mixed_manifest_origin_sha256"], "inherited selection hash")
                continue
            require(digest(name) == pin, "changed source " + name)
    return plan


def result(stage):
    from .guard import limits_for, pressure_ok

    folder = OUTPUT / stage
    guard = read(folder / "guard.json")
    require(guard["stage"] == stage and guard["plan"] == digest(PLAN) and guard["status"] == "pass" and
            guard["empty_group"] and guard["return_code"] == 0, "guard rejected " + stage)
    plan = protocol()
    limits = limits_for(stage, plan)
    admission = read(folder / "admission.json")
    require(all(admission[k] == guard[k] for k in ("stage", "plan", "limits", "initial", "swap_initial", "granted"))
            and guard["limits"] == limits and 0 < guard["elapsed"] <= limits["seconds"]
            and 0 <= guard["combined"] <= limits["mib"] * 2**20, "resource envelope")
    if stage in ("build", "asr"):
        require(guard["samples"] > 0 and guard["combined"] > 0, "missing process measurements")
    for probe, admitting in ((admission, True), (guard, False)):
        require(pressure_ok(plan["limits"], limits["mib"], guard["initial"], guard["swap_initial"],
                            probe["after"], probe["swap_after"], admitting), "pressure record")
    path = folder / "receipt.json"
    require(guard["receipt"] == digest(path), "receipt hash " + stage)
    data = read(path)
    require(data["stage"] == stage and data["plan"] == guard["plan"] and data["status"] == "complete",
            "receipt " + stage)
    require(0 < data["peak_self"] + data["peak_child"] <= limits["mib"] * 2**20, "receipt memory")
    return data["data"]
