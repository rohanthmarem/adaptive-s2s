from __future__ import annotations

import os
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import decode_live_asr_panel as panel
import decode_live_asr_study as first
from spoken_reasoning import digest, sha

from ..cpu import design as pilot
from . import native, weights

ROOT = native.ROOT
SPEC = native.SPEC
DESIGN = SPEC["design"]
GUARD = SPEC["guard"]
SCREEN = SPEC["screen"]
SEAL = ROOT / "implementation.json"
RESULT = ROOT / "development.json"
FROZEN = ROOT / "sources.json"
HOME = Path("out/decode/isolated_asr_home_55b601ea")


def cases():
    return [(i, arm) for i, order in enumerate(DESIGN["order"]) for arm in order]


def batch(block, arm):
    return ROOT / "batches" / f"{block}_{arm}.json"


def slot():
    start = datetime.fromisoformat(os.environ[first.PREFIX + "FROM"])
    end = first.slot_end()
    if start < datetime.fromisoformat(GUARD["earliest"]) or start.tzinfo != UTC or end.tzinfo != UTC:
        raise SystemExit("Expected a separately cleared UTC slot")
    return start, end


def home():
    if (
        Path.home() != HOME.resolve(strict=True)
        or panel.assets.API.resolve(strict=True) != native.WHEEL.resolve(strict=True)
        or (Path(os.environ["HF_HOME"]) / "hub").resolve(strict=True)
        != (HOME / ".cache/huggingface/hub").resolve(strict=True)
    ):
        raise SystemExit("Expected isolated, pinned ASR home")


def check_hashes(paths, base=Path()):
    for filename, expected in paths.items():
        if digest(base / filename) != expected:
            raise ValueError("Changed dependency " + filename)


def sources():
    files = panel.read(FROZEN)
    check_hashes(files)
    check_hashes(SPEC["references"], ROOT.parent)
    check_hashes(panel.read(pilot.SEAL)["dependencies"])
    check_hashes(panel.read(panel.SEAL))
    gamma = panel.read(pilot.gamma.SEAL)
    check_hashes({p: h for p, h in gamma["files"].items() if p.startswith(("scripts/", "src/"))})
    if any(version(name) != pin for name, pin in gamma["versions"].items()):
        raise ValueError("Changed ASR environment")
    prior = panel.read(pilot.SEAL)
    if prior["runtime"] != panel.read(panel.assets.PINS) or pilot.BASE != DESIGN["worker"]:
        raise ValueError("Unexpected streaming reference")
    if any(GUARD[k] != v for k, v in pilot.policy.LIMITS.items() if k != "available_gib"):
        raise ValueError("Unexpected underlying resource limits")
    if GUARD["available_gib"] < pilot.policy.LIMITS["available_gib"]:
        raise ValueError("Insufficient headroom")
    return digest(FROZEN)


def check_panel():
    panel.assets.verify()
    graphs = SPEC["graph_inventory"]
    if weights.inventory(panel.assets.MODEL, graphs) != graphs["files"]:
        raise ValueError("Changed graph matrix inventory")
    registered = panel.read(pilot.gamma.exposure.OUT)["paths"]
    check_hashes({p: h for p, h in registered.items() if p.startswith("out/encoder_v6/")})
    targets = pilot.rows(0) + pilot.rows(1)
    sizes = [r["stop"] - r["start"] for r in targets]
    if (
        len(targets) != len({r["id"] for r in targets})
        or len(targets) != DESIGN["clips"]
        or len({r["team"] for r in targets}) != DESIGN["teams"]
        or sum(sizes) != DESIGN["samples"]
        or sum((n + 511) // 512 for n in sizes) != DESIGN["frames"]
        or sum(r["kind"] == "brief" for r in targets) != DESIGN["brief"]
        or panel.SR != DESIGN["rate"]
        or panel.PAD != DESIGN["tail_pad_samples"]
        or any(sha(panel.pcm(r)) != r["pcm"] for r in targets)
    ):
        raise ValueError("Changed development panel")


def registration():
    start, end = slot()
    home()
    stamp = sources()
    check_panel()
    return {
        "sources": stamp,
        "slot": [start.isoformat(), end.isoformat()],
        "build": native.verify_build(),
        "build_guard": panel.read(native.OUT / "build-run.json"),
        "protocol": digest(ROOT / "protocol.json"),
    }
