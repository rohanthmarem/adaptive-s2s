import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from adaptive_s2s.delivery_model import BANDS
from adaptive_s2s.tick_packets import read_by
from scripts import v6_continuous_score as base
from scripts.v6_cache import digest
from scripts.v6_continuous_data import sessions, verify
from scripts.v6_continuous_train import (
    LAG,
    fingerprint,
    probabilities,
    team_ap,
    tracks,
    validation_score,
)
from scripts.v6_packet_methods import PLAN, PLAN_PATH, Signal, candidate, gate_passed

ROOT = Path("out/encoder_v6/packets")
GATE = PLAN_PATH.with_name("packet_gate.json")
DEVELOPMENT = PLAN_PATH.with_name("packet_dev.json")
SEALED = PLAN_PATH.with_name("packet_predictions.json")
RESULT = PLAN_PATH.with_name("packet_test.json")
DEADLINE = PLAN["chunk"]["primary_extra_ticks"]
HEADS = [x + "_" + PLAN["head"] for x in PLAN["backbones"]]


def committed(path):
    content = path.read_bytes()
    locked = subprocess.check_output(
        ["git", "show", "HEAD:" + path.as_posix()], stdin=subprocess.DEVNULL, timeout=20
    )
    if content != locked:
        raise ValueError(f"Uncommitted packet artifact {path}")
    return json.loads(content)


def identity():
    return {
        str(path): digest(path)
        for path in [
            PLAN_PATH,
            base.LOCK,
            Path("src/adaptive_s2s/tick_packets.py"),
            Path("scripts/v6_packet_methods.py"),
            Path("scripts/v6_packet_gate.py"),
            Path("scripts/v6_continuous_score.py"),
        ]
    }


def sources():
    verify()
    records = committed(base.LOCK)
    if (
        committed(PLAN_PATH) != PLAN
        or PLAN_PATH.with_name(PLAN["source"]) != base.LOCK
        or records["evaluation"] != digest(Path(base.__file__))
        or LAG != 2
        or BANDS != 32
    ):
        raise ValueError("Changed dense evaluation or timing")
    base.validate_freeze(records["arms"])
    return {k: records["arms"][k] for k in HEADS}


def signal(info, hidden, head):
    path = Path(info["folder"]) / "causal" / (info["meeting"] + ".npy")
    x = np.load(path, mmap_mode="r", allow_pickle=False)
    if x.shape != (4 * len(hidden), 42):
        raise ValueError("Causal feature clock changed")
    energy = x[:, BANDS].astype(np.float32).reshape(-1, 4).mean(1)
    return Signal(info["meeting"], hidden, energy, probabilities(head, hidden))


def development(record, split):
    if split not in ("train", "validation"):
        raise ValueError("Packet development only accepts train and validation")
    model = record["arm"].split("_")[0]
    rows = tracks(split, model)
    if fingerprint(rows) != record["train" if split == "train" else "dev"]:
        raise ValueError(f"Changed training data for {model} {split}")
    return rows


def inputs(head, rows, split):
    for info, track in zip(sessions(split), rows, strict=True):
        if info["meeting"] != track.recording or info["team"] != track.team:
            raise ValueError("Input data reordered")
        yield signal(info, track.hidden, head)


def summarize(scored):
    table = team_ap(scored)
    return {"by_team": table, "macro": validation_score(table)}


def metrics(head, rows, signals, method, *, threshold=None, router=None):
    scored = []
    for track, data in zip(rows, signals, strict=True):
        if track.recording != data.name:
            raise ValueError("Mismatched recording and labels")
        packets = candidate(data, method, threshold=threshold, router=router)
        decoded = probabilities(head, packets.decode())
        p = read_by(packets, decoded, DEADLINE)[LAG:]
        scored.append((track.team, track.target[:-LAG], p))
    return summarize(scored)


def pilot(record):
    rows = development(record, "validation")
    head = base.restore(record)
    validation = list(inputs(head, rows, "validation"))
    results = {
        method: metrics(head, rows, validation, method)
        for method in ("dense", "uniform4", "lagged")
    }
    if results["dense"]["by_team"] != record["by_team"]:
        raise ValueError("Dense packet reconstruction changed the original scores")
    status = gate_passed(results["uniform4"], results["lagged"])
    return {"scores": results, "allow_fit": status, "dev": record["dev"]}


def verification():
    locked = committed(GATE)
    if locked["files"] != identity() or sorted(locked["arms"]) != sorted(HEADS):
        raise ValueError("Invalid packet pilot lock")
    for row in locked["arms"].values():
        scores = row["scores"]
        if gate_passed(scores["uniform4"], scores["lagged"]) != row["allow_fit"]:
            raise ValueError("Inconsistent training gate")
    return locked["arms"]


def run():
    reports = {}
    for arm, record in sources().items():
        reports[arm] = pilot(record)
        print(arm, {m: s["macro"] for m, s in reports[arm]["scores"].items()}, reports[arm]["allow_fit"], flush=True)
    base.write_once(GATE, {"files": identity(), "arms": reports})


if __name__ == "__main__":
    torch.set_num_threads(1)
    run()
