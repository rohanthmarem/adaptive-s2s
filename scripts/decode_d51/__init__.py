from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path("scripts/decode_d51")
PLANS = Path("experiments/decode/d51")
OUTPUT = Path("out/decode/d51")
PROTOCOL = PLANS / "protocol.json"
PLAN = PLANS / "plan.json"
FROZEN = "228fcd55f4b8dcbcfccc6b94ce5ca536b604aefdfe3c0f63ccb60e80268be1ef"
PANELS = Path("experiments/decode/live_asr/inputs.json")
MOONSHINE = Path("experiments/decode/live_asr/assets.json")
RUNTIME = Path("experiments/encoder_v6/spoken_runtime.json")
WHEEL = Path("out/decode/live_asr_pinned_55b601ea/api")
API = OUTPUT / "build/api"
LIB = "moonshine_voice/libmoonshine.dylib"
SPEED = 16000
TICK = 1280
ARMS = ("wheel", "rebuilt", "staged")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def encode(obj):
    return json.dumps(obj, allow_nan=False, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, obj):
    payload = encode(obj) + b"\n"
    with path.open("xb") as target:
        target.write(payload)
    return sha(payload)


def protocol():
    require(digest(PROTOCOL) == FROZEN, "protocol")
    return read(PROTOCOL)


def validate_manifest(plan, manifest):
    qualification = plan["qualification"]
    cohorts = manifest["panels"]
    pools = {}
    for name in ("development", "confirmation"):
        teams = {}
        for row in sorted(cohorts[name]["rows"], key=lambda x: x["id"]):
            teams.setdefault(row["team"], {}).setdefault(row["kind"], row)
        pools[name] = teams
    development = sorted(
        (choices["long"] for choices in pools["development"].values() if "long" in choices),
        key=lambda row: row["id"],
    )[:4]
    eligible = [choices for _, choices in sorted(pools["confirmation"].items())
                if {"long", "main"} <= choices.keys()]
    reserved = [choices[("long", "main")[i % 2]] for i, choices in enumerate(eligible[:8])]
    for rows, spec, count in ((development, qualification, 4), (reserved, plan["reserved"], 8)):
        require(rows == spec["ordered"] and len(rows) == count, "cohort order")
        lengths = [row["stop"] - row["start"] for row in rows]
        require(sum(lengths) == spec["samples_per_arm"] and
                sum((n - 1) // TICK for n in lengths) == spec["deadline_denominator_per_arm"], "denominator")
        for row, n in zip(rows, lengths, strict=True):
            require(0 <= row["start"] and 4 * SPEED <= n <= 10 * SPEED and
                    row["kind"] == ("long" if n >= 6 * SPEED else "main"), "input bounds")
    for key in ("id", "team", "meeting", "pcm"):
        require(len({row[key] for row in development + reserved}) == 12, "cohort collision")
    return qualification


def registration():
    require(Path.cwd() == ROOT, "working directory")
    plan = protocol()
    tracked = subprocess.check_output(["git", "show", f"HEAD:{PLAN}"], stdin=subprocess.DEVNULL, timeout=5)
    require(tracked == PLAN.read_bytes(), "uncommitted registration")
    lock = json.loads(tracked)
    require(lock["protocol"] == FROZEN, "registration")
    for paths in (lock["sources"], plan["source_sha256"]):
        for name, pin in paths.items():
            require(digest(name) == pin, "changed source " + name)
    validate_manifest(plan, read(PANELS))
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
