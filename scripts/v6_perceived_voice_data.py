from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts import v6_deep_voice_data as old
from scripts import v6_rav_ratings_data as ratings
from scripts import v6_transfer_data as features
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed

PLAN = old.SPEC.with_name("perceived_voice_plan.json")
PLAN_SHA = "2c3c99a3b98bdc27ce366d095c2c4fda50d960b982c90605c9cead62906c19b8"
INPUTS = PLAN.with_name("perceived_voice_inputs.json")
ROOT = old.ROOT.with_name("perceived_voice")
ORDERS = ROOT / "orders.npz"
SOURCES = (
    "scripts/v6_perceived_voice_data.py",
    "scripts/v6_perceived_voice_gpu.py",
    "src/adaptive_s2s/perceived_voice.py",
    "scripts/run_v6_perceived_voice.py",
    "tests/test_v6_perceived_voice_data.py",
    "tests/test_v6_perceived_voice_gpu.py",
    "tests/test_perceived_voice.py",
    "tests/test_run_v6_perceived_voice.py",
)


def protocol():
    plan = committed(PLAN)
    if sha(PLAN) != PLAN_SHA or any(sha(Path(k)) != v for k, v in plan["pins"].items()):
        raise ValueError("Changed perceptual training protocol")
    return plan


def source_hashes():
    return {s: sha(Path(s)) for s in SOURCES}


def derangement(rows, ix, seed):
    groups, _, _, _ = old.group_rows(rows, ix)
    rng = np.random.default_rng(seed)
    result = np.full(len(ix), -1, np.int64)
    for group in groups:
        members = sorted(i for run in group.values() for i in run)
        order = rng.permutation(members)
        result[order] = np.roll(order, -1)
    indices = np.arange(len(ix))
    if not np.array_equal(np.sort(result), indices) or (result == indices).any():
        raise ValueError("Incomplete or self-matched control")
    return result


def training_votes(rows, ix, bank, key):
    original = old.bank.indices(rows, "development")
    ids = bank["ids"].tolist()
    old.bank.audio.align_english(rows, ids, bank["ticks"], bank["train"])
    if (
        ix != old.bank.indices(rows, "training")
        or not np.array_equal(
            bank["classes"], [old.CORPORA[rows[i]["corpus"]] for i in original]
        )
        or not np.array_equal(bank["y"], [rows[i]["label_idx"] for i in original])
        or set(key)
        != {rows[i]["id"] for i in original if rows[i]["corpus"] == "ravdess"}
    ):
        raise ValueError("Unexpected listener identity, acted label or split")
    if bank["votes"].shape != (len(ids), 8):
        raise ValueError("Unrecognized listener inventory")
    train = np.flatnonzero(bank["train"])
    histograms = np.zeros((len(ix), 8), np.float64)
    unobserved = 0
    for j, (index, t) in enumerate(zip(ix, train, strict=True)):
        row = rows[index]
        if ids[t] != row["id"]:
            raise ValueError("Training votes are out of order")
        width = old.CORPORA[row["corpus"]]
        values = bank["votes"][t] if width == 6 else key[ids[t]]
        if values is None and width == 8:
            values = np.full(8, 1 / 8)
            unobserved += 1
        votes = np.asarray(values, np.float64)
        if (
            votes.shape != (8,)
            or not np.isfinite(votes).all()
            or (votes < 0).any()
            or votes[width:].any()
            or not np.isclose(votes.sum(), 1)
        ):
            raise ValueError("Missing, unnormalized or invisible response")
        histograms[j] = votes / votes.sum()
    return histograms.astype(np.float32), unobserved


def payload(rows, ix, bank, key, epochs, pair_seed, scramble_seed):
    votes, unobserved = training_votes(rows, ix, bank, key)
    packet, statistics = old.schedule(rows, ix, epochs, pair_seed)
    packet.update(votes=votes, scramble=derangement(rows, ix, scramble_seed))
    return packet, statistics | {"unobserved": unobserved}


def build(verify):
    p = protocol()
    cfg = p["data"]
    pins = source_hashes()
    if not verify and INPUTS.exists():
        raise ValueError("Refusing to replace the public training manifest")
    required = committed(old.INPUTS)
    packs = committed(old.bank.INPUTS)
    rows, ix, ticks = old.bank.selection()
    prefix = old.prior.frozen()
    if (
        digest(features.DEV) != committed(features.PLAN)["pins"][str(features.DEV)]
        or required["prefix"] != digest(prefix)
        or required["orders"] != digest(old.ORDERS)
        or digest(old.bank.META) != packs["split"]
        or int(ticks.sum()) * 4 != cfg["frames"]
        or any(digest(old.bank.BASE / k) != v for k, v in packs["packs"].items())
    ):
        raise ValueError("Changed speech frames, parameters or voting source")
    ratings.verified()
    key = json.loads(ratings.DEVELOPMENT.read_bytes())
    with np.load(features.DEV, allow_pickle=False) as source:
        bank = {
            k: source[k] for k in ("ids", "y", "ticks", "classes", "votes", "train")
        }
    packet, cohort = payload(
        rows, ix, bank, key, p["training"]["epochs"], cfg["seed"], cfg["null"]["seed"]
    )
    if not 0 <= cohort["unobserved"] <= cfg["counts"][1] or cohort != required[
        "cohort"
    ] | {"unobserved": cohort["unobserved"]}:
        raise ValueError("Unrecognized clip coverage")
    with np.load(old.ORDERS, allow_pickle=False) as source:
        if set(source.files) != {"order", "widths", "labels"} or any(
            not np.array_equal(packet[k], source[k]) for k in source.files
        ):
            raise ValueError("Training pair order changed")
    receipt = {
        "plan": sha(PLAN),
        "pins": pins,
        "prefix": required["prefix"],
        "orders": old.persist(ORDERS, packet, verify),
        "frames": cfg["frames"],
        "epochs": p["training"]["epochs"],
        "cohort": cohort,
    }
    if verify:
        if receipt != committed(INPUTS):
            raise ValueError("Changed training manifest")
    else:
        write_once(INPUTS, receipt)
    print("verified" if verify else "prepared", cohort, digest(INPUTS), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", action="store_true")
    build(cli.parse_args().verify)
