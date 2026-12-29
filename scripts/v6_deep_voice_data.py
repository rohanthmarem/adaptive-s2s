from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts import run_v6_gated as prior
from scripts import v6_gated_features as bank
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed

ROOT = bank.proof.ROOT.parent / "deep_voice"
SPEC = bank.proof.SPEC.with_name("deep_voice_plan.json")
INPUTS = SPEC.with_name("deep_voice_inputs.json")
ORDERS = ROOT / "orders.npz"
SOURCE = Path("scripts/v6_deep_voice_data.py")
CORPORA = {"cremad": 6, "ravdess": 8}


def protocol():
    p = committed(SPEC)
    if (
        p["study"] != "causal_speech_rank"
        or p["base"] != bank.guard()["base"]
        or p["context"]["taps"] != [8, 16, 20, 24]
        or p["training"]["arms"] != ["pair", "acted", "aligned"]
        or any(sha(Path(k)) != v for k, v in p["pins"].items())
    ):
        raise ValueError("Changed speech adaptation protocol")
    return p


def group_rows(rows, indices):
    groups = defaultdict(lambda: defaultdict(list))
    labels = []
    widths = []
    speakers = {}
    seen = set()
    for i, k in enumerate(indices):
        if type(k) is not int or not 0 <= k < len(rows):
            raise ValueError("Invalid training row index")
        row = rows[k]
        corpus = row["corpus"]
        actor = (corpus, row["speaker"])
        text = row["sentence_code"]
        y = row["label_idx"]
        f = row["fold"]
        key = row["id"]
        if (
            corpus not in CORPORA
            or not actor[1]
            or text is None
            or text == ""
            or key in seen
            or type(f) is not int
            or not 0 <= f < 4
            or speakers.setdefault(actor, f) != f
            or type(y) is not int
            or not 0 <= y < CORPORA[corpus]
        ):
            raise ValueError("Invalid membership or public acted label")
        groups[actor, text][y].append(i)
        labels.append(y)
        widths.append(CORPORA[corpus])
        seen.add(key)
    if not labels or len(labels) % 2:
        raise ValueError("Expected an even number of training clips")
    return (
        list(groups.values()),
        np.array(labels, np.int64),
        np.array(widths, np.int64),
        len(speakers),
    )


def pair_epoch(groups, rng):
    pairs = []
    single = []
    for by_label in groups:
        indices = [k for y in rng.permutation(list(by_label)) for k in rng.permutation(by_label[y])]
        half = len(indices) // 2
        if not half or max(map(len, by_label.values())) > half:
            raise ValueError("Cannot pair all clips while changing class")
        if len(indices) % 2:
            single.append(indices.pop(rng.integers(len(indices))))
        pairs.extend(zip(indices[:half], indices[half:], strict=True))
    if len(single) != 2:
        raise ValueError("Require exactly two unmatched clips")
    return np.asarray([*pairs, single], np.int64)


def schedule(rows, indices, epochs, seed):
    groups, labels, widths, speakers = group_rows(rows, indices)
    rng = np.random.default_rng(seed)
    order = np.stack([pair_epoch(groups, rng) for _ in range(epochs)])
    a, b = order[:, :-1, 0], order[:, :-1, 1]
    if (
        (labels[a] == labels[b]).any()
        or (widths[a] != widths[b]).any()
        or not (np.sort(order.reshape(epochs, -1), axis=1) == np.arange(len(labels))).all()
    ):
        raise ValueError("Invalid speech pairing")
    stats = {
        "n": len(labels),
        "speakers": speakers,
        "groups": len(groups),
        "pairs": order.shape[1] - 1,
        "singletons": 2,
        "counts": [int((widths == d).sum()) for d in CORPORA.values()],
    }
    return {"labels": labels, "widths": widths, "order": order}, stats


def persist(path, values, verify):
    if verify != path.exists():
        raise ValueError("Missing input or refusing to replace prior file")
    if not verify:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            np.savez(f, **values)
    with np.load(path, allow_pickle=False) as z:
        if sorted(z.files) != sorted(values) or any(
            z[k].dtype != v.dtype or not np.array_equal(z[k], v) for k, v in values.items()
        ):
            raise ValueError("Unrecognized or changed schedule")
    return digest(path)


def build(verify):
    plan = protocol()
    cfg = plan["data"]
    prefix = prior.frozen()
    prior_receipt = committed(bank.INPUTS)
    rows, indices, ticks = bank.selection()
    if int(4 * ticks.sum()) != cfg["frames"] or prior_receipt["split"] != digest(bank.META):
        raise ValueError("Changed training inputs")
    values, stats = schedule(rows, indices, plan["training"]["epochs"], cfg["seed"])
    if any(cfg[k] != v for k, v in stats.items()):
        raise ValueError("Unexpected training population")
    hashes = {path.as_posix(): sha(path) for path in [SPEC, bank.INPUTS, prior.FIT, SOURCE]}
    if any(digest(bank.BASE / k) != v for k, v in prior_receipt["packs"].items()):
        raise ValueError("Changed frame pack")
    if not verify and INPUTS.exists():
        raise ValueError("Already sealed")
    receipt = {
        "cohort": stats,
        "frames": cfg["frames"],
        "pins": hashes,
        "prefix": digest(prefix),
        "orders": persist(ORDERS, values, verify),
        "epochs": len(values["order"]),
    }
    if verify:
        if committed(INPUTS) != receipt:
            raise ValueError("Changed training manifest")
    else:
        write_once(INPUTS, receipt)
    print("Verified" if verify else "Sealed", stats, digest(INPUTS), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    build(parser.parse_args().verify)
