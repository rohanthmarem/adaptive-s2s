import json
import subprocess
from pathlib import Path

from scripts import decode_d51
from scripts.decode_d51 import ROOT, digest, read, require

SOURCE = Path("scripts/decode_d52")
PLANS = Path("experiments/decode/d52")
OUTPUT = Path("out/decode/d52")
PROTOCOL = PLANS / "protocol.json"
PLAN = PLANS / "plan.json"
FROZEN = "4f86d944dc251e16baed50c38a322c9a7d4b555e0faca36208a7bebc3547771c"
API = OUTPUT / "build/api"
MODES = {
    "wheel": ("wheel", None, 0),
    "rebuilt": ("rebuilt", "stock", 1),
    "staged": ("staged", "stock", 1),
    "parked_staged": ("staged", "park", 2),
    "parked": ("rebuilt", "park", 2),
}
ARMS = tuple(MODES)


def select_mode(arm):
    require(arm in MODES, "unexpected frontend treatment")
    return MODES[arm]


def protocol():
    require(digest(PROTOCOL) == FROZEN, "D52 protocol")
    plan = read(PROTOCOL)
    predecessor = plan["predecessor"]
    require(decode_d51.FROZEN == predecessor["protocol"] and digest(decode_d51.PLAN) == predecessor["plan"],
            "D51 predecessor")
    original = decode_d51.protocol()
    workers = [[arm, 0, 1] for arm in ARMS] + [[arm, 2, 3] for arm in reversed(ARMS)]
    require(plan["qualification"] == original["qualification"] | {"arms": list(ARMS), "workers": workers}
            and plan["gate"] == original["gate"]
            and plan["limits"] == original["limits"] | {"asr": {"seconds": 210, "mib": 2560}},
            "D51 controls")
    require(plan["native"]["arms"] == {arm: [mode, env == "park"] for arm, (mode, env, _) in MODES.items()}
            and all(plan["native"][key] == original["native"][key] for key in ("revision", "ort")),
            "native routing")
    require(all(original["source"][k] == v for k, v in plan["source"].items()), "development exposure")
    return plan | {"source": original["source"], "native": original["native"] | plan["native"]}


def registration():
    require(Path.cwd() == ROOT, "working directory")
    plan = protocol()
    tracked = subprocess.check_output(["git", "show", f"HEAD:{PLAN}"], stdin=subprocess.DEVNULL, timeout=5)
    require(tracked == PLAN.read_bytes(), "uncommitted registration")
    lock = json.loads(tracked)
    require(lock["protocol"] == FROZEN, "registration")
    for sources in (lock["sources"], plan["sources"], read(decode_d51.PLAN)["sources"],
                    decode_d51.protocol()["source_sha256"]):
        for name, pin in sources.items():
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
