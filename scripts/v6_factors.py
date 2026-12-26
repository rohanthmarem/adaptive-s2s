import argparse
import json
from pathlib import Path

import numpy as np
from v6_capacity import BASE, PARTS, REPORTS, digest, hit_rates, paired

PROTOCOL = REPORTS / "factor_protocol.json"
SPEC = json.loads(PROTOCOL.read_text())


def contrasts(rows, scores, parts=PARTS):
    if set(scores) != {(6, .6), (3, .6), (6, 1.), (3, 1.)}:
        raise ValueError("Expected both depths crossed with both listener weights")
    old, depth, listener, both = [scores[k] for k in ((6, .6), (3, .6), (6, 1.), (3, 1.))]
    tests = {
        "depth": ((old + listener) / 2, (depth + both) / 2),
        "listener": ((old + depth) / 2, (listener + both) / 2),
        "interaction": (depth - old, both - listener),
        "both": (old, both),
    }
    return {key: paired(rows, a, b, BASE["paper_style"]["seed"], parts) for key, (a, b) in tests.items()}


def majority(rows, logits):
    if logits.shape != (len(SPEC["seeds"]), len(rows), 8) or not np.isfinite(logits).all():
        raise ValueError("Incomplete listener predictions")
    mask = np.array([r["corpus"] == "cremad" and max(r["soft_target"]) > .5 for r in rows])
    kept = [row for row, ok in zip(rows, mask, strict=True) if ok]
    targets = np.array([np.argmax(row["soft_target"]) for row in kept])
    return kept, (logits[:, mask].argmax(-1) == targets).mean(0)


def training_config(work, name, arm, seed):
    history = json.loads((work / arm / (name + ".json")).read_text())
    settings = history["training"]
    expected = SPEC["training"][arm]
    if (history["seed"] != seed or settings["name"] != arm or settings["frozen_layers"] != expected["frozen"]
            or settings["listener_weight"] != expected["listener"] or history["code_sha"] != expected["code_sha"]
            or settings["source_sha"] != expected["code_sha"]["train_v6.py"]
            or settings.get("contrast_weight", 0.) != SPEC["contrast_weight"]
            or any(history[k] != SPEC[k] for k in ("data_sha", "init_sha", "rehearsal_sha"))):
        raise ValueError("Mismatched training run")
    ignored = {"name", "frozen_layers", "listener_weight", "job", "contrast_weight", "source_sha"}
    return history["best_epoch"], {k: v for k, v in settings.items() if k not in ignored}


def run(work):
    rows = [r for r in json.loads(Path(BASE["split_source"]).read_text())
            if r["fold"] in BASE["speaker_disjoint"]["development"]]
    actor, votes, logged = {}, {}, {}
    recipes = []
    listener_rows = []
    source = digest(work / SPEC["source"] / "pretrained.pt")
    if source != SPEC["init_sha"] or SPEC["seeds"] != BASE["selection"]["seeds"]:
        raise ValueError("Pretraining or seeds moved")
    for arm, recipe in SPEC["training"].items():
        path = work / (arm + "_dev")
        key = recipe["frozen"], recipe["listener"]
        report = json.loads((path / "validation.json").read_text())
        names = [f"{arm}_{seed}" for seed in SPEC["seeds"]]
        if report["split"] != "validation" or sorted(report["runs"]) != names:
            raise ValueError("Expected the same development split and training seeds")
        direct, calibrated, hashes = [], [], {}
        for name, seed in zip(names, SPEC["seeds"], strict=True):
            epoch, params = training_config(work, name, arm, seed)
            recipes.append((params, report["base_sha"]))
            record = report["runs"][name]
            hashes[name] = digest(path / (name + ".pt"))
            if hashes[name] != record["sha"] or record["best_epoch"] != epoch:
                raise ValueError("Changed model or selection")
            with np.load(path / (name + "_validation.npz")) as f:
                if not np.array_equal(f["ids"], [r["id"] for r in rows]):
                    raise ValueError("Development IDs changed")
                direct.append(f["actor"])
                calibrated.append(f["calibrated"])
        actor[key] = hit_rates(rows, np.stack(direct))
        listener_rows, votes[key] = majority(rows, np.stack(calibrated))
        by_corpus = {part: float(actor[key][[r["corpus"] == part for r in rows]].mean()) for part in PARTS}
        logged[arm] = {"hashes": hashes, **by_corpus, "acted": float(np.mean(list(by_corpus.values()))),
                       "listener": float(votes[key].mean())}
    if any(recipe != recipes[0] for recipe in recipes):
        raise ValueError("Uncontrolled change across cells or seeds")
    return {"protocol": digest(PROTOCOL), "split": "validation", "runs": logged,
            "actor": contrasts(rows, actor), "listener": contrasts(listener_rows, votes, ("cremad",))}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--work", type=Path, default=Path("out/encoder_v6"))
    cli.add_argument("--out", type=Path, default=REPORTS / "factors.json")
    args = cli.parse_args()
    report = run(args.work)
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    for table in ("actor", "listener"):
        for key, estimates in report[table].items():
            print(table, key, estimates["mean"]["delta"], estimates["mean"]["paired95"])
