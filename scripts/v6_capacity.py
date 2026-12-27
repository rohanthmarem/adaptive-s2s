import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

REPORTS = Path("experiments/encoder_v6")
DESIGN = REPORTS / "scale_protocol.json"
SPEC = json.loads(DESIGN.read_text())
EXTENSION = REPORTS / "scale_followup.json"
EXTRA = json.loads(EXTENSION.read_text())
BASE = json.loads((REPORTS / "protocol.json").read_text())
SEEDS = SPEC["development"]["seeds"]
PARTS = ("cremad", "ravdess")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def match(a, b):
    def fixed(log):
        config = {k: v for k, v in log["config"].items() if k not in {"layers", "width"}}
        common = {k: v for k, v in log.items() if k not in {"config", "loss", "elapsed", "codebooks"}}
        return common, config, len(log["loss"]), sorted(log["codebooks"])

    if fixed(a) != fixed(b):
        raise ValueError("Different pretraining recipe")
    return True


def finetune_settings(training):
    return {k: v for k, v in training.items() if k not in {"width", "layers", "frozen_layers", "job", "name"}}


def hit_rates(rows, logits):
    if logits.shape != (len(SEEDS), len(rows), 8) or not np.isfinite(logits).all():
        raise ValueError("Missing or invalid logits")
    mask = np.array([6 if row["corpus"] == "cremad" else 8 for row in rows])
    labels = np.array([row["label_idx"] for row in rows])
    predicted = np.where(np.arange(8) < mask[:, None], logits, -np.inf).argmax(-1)
    return (predicted == labels).mean(0)


def paired(rows, x, y, seed, parts=PARTS):
    rng = np.random.default_rng(seed)
    report = {}
    samples = []
    for corpus in parts:
        indices = [j for j, row in enumerate(rows) if row["corpus"] == corpus]
        actors = [rows[j]["speaker"] for j in indices]
        ids, group, sizes = np.unique(actors, return_inverse=True, return_counts=True)
        if len(ids) < 2:
            raise ValueError("Need multiple independent speakers")
        left, right = x[indices], y[indices]
        totals = np.bincount(group, weights=right - left)
        draws = rng.integers(len(ids), size=(BASE["uncertainty"]["draws"], len(ids)))
        change = totals[draws].sum(1) / sizes[draws].sum(1)
        samples.append(change)
        report[corpus] = {"n": len(indices), "speakers": len(ids), "reference": float(left.mean()),
                              "candidate": float(right.mean()), "delta": float((right - left).mean()),
                              "paired95": np.quantile(change, [.025, .975]).tolist()}
    report["mean"] = {key: sum(report[k][key] for k in parts) / len(parts)
                      for key in ("reference", "candidate", "delta")}
    report["mean"]["paired95"] = np.quantile(np.mean(samples, axis=0), [.025, .975]).tolist()
    return report


def load_arm(work, family, source, frozen, rows):
    pre = work / source
    pretrain = json.loads((pre / "pretraining.json").read_text())
    original = digest(pre / "pretrained.pt")
    if pretrain["index_sha"] != SPEC["index_sha"] or pretrain["windows"] != SPEC["windows"]:
        raise ValueError("Different training windows")
    expected = (320, 9) if source == SPEC["reference"] else (384, 12)
    if (pretrain["config"]["width"], pretrain["config"]["layers"]) != expected:
        raise ValueError("Wrong model size")
    folder = work / (family + "_dev") if source == SPEC["reference"] else work / "capacity" / family
    settings, stats, hits = tuned(work, family, folder, frozen, rows, expected, original)
    return pretrain, settings, {**stats, "pretraining_seconds": pretrain["elapsed"]}, hits


def tuned(work, family, folder, frozen, rows, expected, original):
    evals = json.loads((folder / "validation.json").read_text())
    names = [family + "_" + str(seed) for seed in SEEDS]
    if evals["split"] != "validation" or sorted(evals["runs"]) != names:
        raise ValueError("Incomplete development seeds")
    predictions, hashes, settings = [], {}, []
    for seed, name in zip(SEEDS, names, strict=True):
        item = json.loads((work / family / f"{name}.json").read_text())
        train = item["training"]
        rec = evals["runs"][name]
        hashes[name] = digest(folder / f"{name}.pt")
        if (item["seed"] != seed or item["init_sha"] != original or item["config"]["pool_width"] != SPEC["development"]["pool_width"]
                or train["frozen_layers"] != frozen or (train["width"], train["layers"]) != expected
                or rec["sha"] != hashes[name] or rec["best_epoch"] != item["best_epoch"]):
            raise ValueError("Unmatched training or validation artifact")
        settings.append({"recipe": finetune_settings(train), **{k: item[k] for k in
                         ("data_sha", "code_sha", "rehearsal_sha", "timeline_sha", "cue_index_sha", "n_train", "n_development")}})
        with np.load(folder / f"{name}_validation.npz", allow_pickle=False) as file:
            if not np.array_equal(file["ids"], [r["id"] for r in rows]):
                raise ValueError("Expected the same development order")
            predictions.append(file["actor"])
    if any(s != settings[0] for s in settings):
        raise ValueError("Settings changed between runs")
    scores = hit_rates(rows, np.stack(predictions))
    stats = {"params": rec["parameters"], "frozen": frozen, "initial": original, "hashes": hashes,
                 "fingerprint": evals["base_sha"]}
    return settings[0], stats, scores


def design(extended, extension=EXTRA):
    if extended and extension["scale_protocol"] != digest(DESIGN):
        raise ValueError("Changed capacity protocol")
    depth = (extension if extended else SPEC)["development"]
    return depth["arms"], depth["frozen_layers"], depth.get("listener_weight", .6)


def run(work, extended=False):
    data = json.loads(Path(BASE["split_source"]).read_text())
    rows = [r for r in data if r["fold"] in BASE["speaker_disjoint"]["development"]]
    arms, depth, weight = design(extended)
    models = [SPEC["reference"], SPEC["candidate"]]
    p, q = [load_arm(work, arm, model, fixed, rows)
            for arm, model, fixed in zip(arms, models, depth, strict=True)]
    match(p[0], q[0])
    if p[1]["recipe"]["listener_weight"] != weight:
        raise ValueError("Undeclared listener loss")
    if p[1] != q[1] or p[2]["fingerprint"] != q[2]["fingerprint"]:
        raise ValueError("Fine-tuning differs beyond capacity and freeze depth")
    if not p[2]["params"] <= SPEC["sizing"]["max_deploy_parameters"] < q[2]["params"]:
        raise ValueError("Expected a budgeted model and one experimental model")
    results = paired(rows, p[3], q[3], BASE["paper_style"]["seed"])
    return {"protocol": digest(DESIGN), "extension": digest(EXTENSION) if extended else None,
            "listener_weight": weight, "split": "validation", "seeds": SEEDS, "aggregation": "mean_seed_correctness",
                "resampling": "paired_speakers_within_corpus", "scores": results, "arms": {arms[0]: p[2], arms[1]: q[2]}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, default=Path("out/encoder_v6"))
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = run(args.work, args.extended)
    output = args.out or REPORTS / ("capacity_medium.json" if args.extended else "capacity.json")
    output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(report["scores"])
