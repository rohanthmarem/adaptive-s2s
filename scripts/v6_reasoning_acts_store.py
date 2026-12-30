from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from scripts.v6_reasoning_acts_inputs import digest
from scripts.v6_reasoning_acts_panel import PLAN, PLAN_SHA, protocol
from scripts.v6_reasoning_acts_text import sha


PROJECT = PLAN.parents[2]
PRIVATE = PROJECT / "out/encoder_v6"
ROOT = PRIVATE / "reasoning_acts"
STAGES = ("text", "fit", "predict", "score", "replay")
CLEAN = PLAN.with_name("acts_clean_plan.json")
CLEAN_SHA = "3ea589a43b3e43a6c62063962b895a854296d79a1bc8cf2db135d312c7cb362a"
VETO = PLAN.with_name("acts_veto.json")
VETO_SHA = "f104f6068ea556eb78b85b6c3f987d183187075ac117cb47d3da0ed78303b306"


def peak_bytes():
    used = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return used if sys.platform == "darwin" else used * 1024


def committed(path):
    relative = path.relative_to(PROJECT).as_posix()
    previous = subprocess.check_output(["git", "show", f"HEAD:{relative}"], cwd=PROJECT)
    if path.is_symlink() or previous != path.read_bytes():
        raise ValueError(f"Commit the exact {relative} before continuing")
    return sha(path)


def scope():
    if committed(CLEAN) != CLEAN_SHA or committed(VETO) != VETO_SHA:
        raise ValueError("Original veto or P54C registration changed")
    spec = json.loads(CLEAN.read_bytes())
    prior = json.loads(VETO.read_bytes())
    if (
        prior["study"] != "P54" or prior["status"] != "vetoed" or prior["scored"] is not False
        or prior["binding"] != spec["inherited"] or spec["inherited"]["spec"] != PLAN_SHA
        or spec["study"] != "P54C" or spec["status"] != "exploratory" or spec["promotion"] is not False
    ):
        raise ValueError("Expected inherited P54C controls and an unscored P54 veto")
    return {
        "study": spec["study"], "status": spec["status"], "promotion": False, "deployment": False,
        "P54_veto": VETO_SHA, "P54C_plan": CLEAN_SHA, "original_importer": spec["inherited"]["source"],
        "minimum_coverage": spec["grading"]["minimum_coverage_for_interpretation_each_split"],
    }


def sources(*, public=False):
    protocol()
    paths = [PLAN, CLEAN, VETO, PROJECT / "scripts/v6_reasoning_acts_text.py", PROJECT / "scripts/v6_reasoning_acts_panel.py"]
    if not public:
        paths += [
            PROJECT / "src/inkling_duplex/reasoning_acts.py",
            PROJECT / "scripts/v6_acts_audio.py", PROJECT / "scripts/v6_reasoning_acts.py",
            *[PROJECT / f"scripts/v6_reasoning_acts_{name}.py" for name in ("fit", "inputs", "score", "replay", "store")],
        ]
    return {path.relative_to(PROJECT).as_posix(): committed(path) for path in paths}


def local(path):
    absolute = Path(path).absolute()
    if not absolute.is_relative_to(PRIVATE) or absolute.resolve() != absolute:
        raise ValueError("Expected a private P54 artifact under out/encoder_v6")
    return absolute


def file_for(stage):
    if stage not in STAGES:
        raise ValueError("Unknown stage")
    return PLAN.with_name(f"acts_{stage}.json")


def sealed(stage):
    path = file_for(stage)
    value = committed(path)
    report = json.loads(path.read_bytes())
    if (
        any(report.get(k) != v for k, v in scope().items())
        or report.get("stage") != stage or sha(path) != value
    ):
        raise ValueError("Wrong stage or altered aggregate")
    return value, report


def unused(root, stage):
    registered = file_for(stage)
    path = local(root / registered.name)
    if registered.exists() or registered.is_symlink() or path.exists():
        raise FileExistsError("Stage already completed or registered")
    return path


def _atomic(path, write):
    path = local(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".partial.") as stream:
        write(stream)
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, path)


def publish(root, stage, report):
    path = unused(root, stage)
    payload = {**report, **scope(), "stage": stage, "peak_rss_bytes": peak_bytes()}
    raw = (json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    _atomic(path, lambda stream: stream.write(raw))
    print(stage, path.name, sha(path), flush=True)
    return payload


def save(path, state, binding, metrics):
    if "receipt" in state or any(
        type(x) is not np.ndarray or x.dtype.kind not in "iufb" or not np.isfinite(x).all()
        for x in state.values()
    ):
        raise ValueError("Expected finite numeric tensors")
    entry = {"binding": binding, "metrics": metrics, "arrays": digest(state)}
    receipt = json.dumps(entry, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    _atomic(path, lambda f: np.savez(f, receipt=np.frombuffer(receipt, np.uint8), **state))


def load(path, binding, expected=None):
    path = local(path)
    first = sha(path)
    if expected is not None and first != expected:
        raise ValueError("Local artifact differs from its registered hash")
    with np.load(path, allow_pickle=False) as archive:
        if len(archive.files) != len(set(archive.files)) or "receipt" not in archive.files:
            raise ValueError("Duplicate or missing archive entry")
        raw = archive["receipt"]
        if raw.dtype != np.uint8 or raw.ndim != 1 or not 0 < raw.size < 65536:
            raise ValueError("Damaged embedded receipt")
        entry = json.loads(raw.tobytes())
        state = {k: archive[k] for k in archive.files if k != "receipt"}
    if entry["binding"] != binding or digest(state) != entry["arrays"] or sha(path) != first:
        raise ValueError("Input or saved-state change")
    return state, {"sha": first, **entry["metrics"]}
