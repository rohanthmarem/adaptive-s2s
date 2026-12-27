import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts import v6_transition_features as ft
from scripts import v6_zed as zed
from scripts.v6_cache import digest

SEEDS = [21, 29, 53]
OUT = ft.ROOT / "runs"
LOCK = zed.DESIGN.with_name("zed_selected.json")
SOURCES = [
    ft.data.RECIPE,
    Path("scripts/v6_transition_study.py"),
    Path("scripts/v6_transition_features.py"),
    Path("scripts/v6_transition_head.py"),
    Path("src/adaptive_s2s/transition_head.py"),
    Path("src/adaptive_s2s/affect_runtime.py"),
]


def rotate(probabilities):
    return [np.roll(p, len(p) // 2, axis=0) for p in probabilities]


def constant(lengths, label):
    return [np.repeat(np.eye(4)[[label]], n, axis=0) for n in lengths]


def global_class(ref):
    return int(np.sum([np.asarray(y).sum(0) for y in ref], axis=0).argmax())


def save_json(path, report):
    encoded = json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text() != encoded:
            raise ValueError(f"Refusing to change {path}")
        return
    temp = path.with_suffix(".partial")
    temp.write_text(encoded)
    temp.replace(path)


def configuration():
    return {p.as_posix(): digest(p) for p in SOURCES}


def describe(items, ref, probs):
    from scripts.v6_transition_head import balance

    scores = [
        zed.observation(np.asarray(y, dtype=np.float64), p)
        for y, p in zip(ref, probs, strict=True)
    ]
    return {
        "actor_EDER": balance(items, [s["EDER"] for s in scores]),
        "actor_late": balance(items, [s["late"] for s in scores]),
        "recordings": len(items),
        "ticks": sum(map(len, ref)),
    }


def panel_digest(items, labels):
    h = hashlib.sha256(json.dumps(items, sort_keys=True).encode())
    for a in labels:
        h.update(np.asarray(a, dtype="<f8").tobytes())
    return h.hexdigest()


def fit_arm(arm):
    import torch

    from scripts import v6_transition_head as heads

    torch.set_num_threads(1)
    spec = ft.data.recipe()
    inputs = configuration()
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / f"{arm}.pt"
    summary = OUT / f"{arm}.json"
    if summary.exists():
        result = json.loads(summary.read_bytes())
        if result["sources"] != inputs or digest(path) != result["head_sha256"]:
            raise ValueError("Old transition run")
        return result
    train, dev = ft.data.panel("train"), ft.data.panel("validation")
    if {r["speaker"] for r in train} & {r["speaker"] for r in dev}:
        raise ValueError("Shared speakers")
    training = heads.read(arm, "train", train)
    majority = global_class(training.y)
    signature = panel_digest(train, training.y)
    trained = []
    for seed in SEEDS:
        candidate = heads.fit(training, seed)
        trained.append(candidate)
        print(
            arm,
            seed,
            round(candidate["loss"][0], 4),
            round(candidate["loss"][-1], 4),
            flush=True,
        )
    del training
    development = heads.read(arm, "validation", dev)
    pred = heads.probabilities(trained, development.x)
    result = describe(dev, development.y, pred)
    if arm in spec["selection"]:
        encoder, _ = ft.load_encoder(arm, spec)
        cfg = encoder.model.cfg
        cost = cfg.layers * cfg.width
    else:
        cost = 0
    payload = {
        "arm": arm,
        "sources": inputs,
        "trained": trained,
        "majority": majority,
        "train": signature,
    }
    temp = path.with_suffix(".partial")
    torch.save(payload, temp)
    temp.replace(path)
    result.update(
        head_sha256=digest(path),
        cost=cost,
        seed=SEEDS,
        sources=inputs,
        train=signature,
        majority=majority,
        panel_digest=panel_digest(dev, development.y),
        overall=zed.aggregate(
            [
                zed.observation(y.numpy(), p)
                for y, p in zip(development.y, pred, strict=True)
            ]
        ),
    )
    save_json(summary, result)
    print(arm, "dev", result["actor_EDER"], flush=True)
    return result


def choose(results):
    if set(results) != set(ft.ARMS):
        raise ValueError("Missing arms")
    for key in ("ticks", "recordings", "panel_digest"):
        if len({r[key] for r in results.values()}) != 1:
            raise ValueError("Unmatched validation inputs")
    if any(
        r["seed"] != SEEDS or not 0 <= r["actor_EDER"] <= 1 for r in results.values()
    ):
        raise ValueError("Bad training run")
    eligible = ft.data.recipe()["selection"]
    return min(
        eligible, key=lambda a: (results[a]["actor_EDER"], results[a]["cost"], a)
    )


def verify():
    inputs = configuration()
    reports = {a: json.loads((OUT / f"{a}.json").read_bytes()) for a in ft.ARMS}
    winner = choose(reports)
    signatures = set()
    for arm, r in reports.items():
        if r["sources"] != inputs or r["head_sha256"] != digest(OUT / f"{arm}.pt"):
            raise ValueError(f"Mismatched transition arm {arm}")
        signatures.add((r["train"], r["majority"]))
    if len(signatures) != 1:
        raise ValueError("Inconsistent transition targets")
    return {
        "study": inputs,
        "selected": winner,
        "selection": ft.data.recipe()["criteria"],
        "ensemble": SEEDS,
        "window": ft.LOCAL,
        "priors_from": "train",
        "training_label": reports[winner]["majority"],
        "test_access": "after_commit",
        "development": reports,
    }


def load(arm, seal):
    import torch

    path = OUT / f"{arm}.pt"
    if digest(path) != seal["development"][arm]["head_sha256"]:
        raise ValueError("Unrecognized head")
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if (
        bundle["sources"] != seal["study"]
        or bundle["arm"] != arm
        or bundle["majority"] != seal["training_label"]
        or [h["seed"] for h in bundle["trained"]] != SEEDS
    ):
        raise ValueError("Invalid readout")
    return bundle["trained"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["fit", "freeze"])
    parser.add_argument("arms", nargs="*")
    args = parser.parse_args()
    if args.action == "fit":
        for arm in args.arms or ft.ARMS:
            if arm not in ft.ARMS:
                raise ValueError("Unknown encoder")
            fit_arm(arm)
    elif args.arms:
        parser.error("No per-arm overrides during selection")
    else:
        final = verify()
        save_json(LOCK, final)
        print(final["selected"])
