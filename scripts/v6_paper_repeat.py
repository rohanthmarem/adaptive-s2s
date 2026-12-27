import argparse
import json
from functools import cache
from pathlib import Path

import numpy as np
import torch
from e2v_features import WEIGHTS, digest
from v6_data import WORK
from v6_paper import run
from v6_paper_lineage import DEPTH, DISTILL, proof
from v6_paper_pairs import contrasts
from v6_paper_track import REFERENCE, paired, validate

PROTOCOL = Path("experiments/encoder_v6/repeat_protocol.json")
SPEC = json.loads(PROTOCOL.read_text())
EXTENSION = PROTOCOL.with_name("scale_followup.json")
EXTRA = json.loads(EXTENSION.read_text())
CONTINUATION = json.loads(DISTILL.read_text())
GROWTH = json.loads(DEPTH.read_text())
PAIRS = contrasts(EXTRA, CONTINUATION, GROWTH)
MATCHED = {child for child, _ in PAIRS.values()}
ROOT = WORK / "paper"
SEEDS = [SPEC["first_observed"], *SPEC["additional_fold_seeds"]]


def aggregate(hits, actors):
    if hits.ndim != 3 or hits.shape[1] != len(actors) or not len(hits):
        raise ValueError("Expected seeds, clips and models")
    return paired(hits.mean(axis=0), actors)


def folder(seed):
    return ROOT if seed == SEEDS[0] else ROOT / "repeats" / str(seed)


@cache
def verified_identity(directory):
    return proof(directory, json.loads((directory / "pretraining.json").read_bytes()))


def read(name, mode, seed):
    path = folder(seed) / f"{name}{'_speaker' if mode == 'speaker' else ''}_{SPEC['epochs']}.json"
    if not path.exists() or not path.with_suffix(".npz").exists():
        return None
    result = validate(path, name, mode, fold_seed=seed)
    run_name = name.removesuffix("_pretrained")
    continuation = run_name in GROWTH["variants"] or run_name in CONTINUATION["continuation"]["runs"]
    if continuation and result[0]["fingerprint"] != verified_identity(WORK / run_name):
        raise ValueError("Unmatched continuation fingerprint")
    return result


def repeat(model, *, resume_folds=False):
    encoder = None if model == REFERENCE else WORK / model.removesuffix("_pretrained") / "pretrained.pt"
    expected = digest(encoder) if encoder else WEIGHTS
    for seed in SEEDS:
        for mode in SPEC["splits"]:
            cached = read(model, mode, seed)
            if cached is None:
                print(model, mode, seed, flush=True)
                args = argparse.Namespace(encoder=encoder, out=ROOT, device="cpu", extract_only=False,
                                          by_speaker=mode == "speaker", epochs=SPEC["epochs"],
                                          resume_folds=resume_folds)
                run(args, fold_seed=seed, destination=folder(seed))
                cached = read(model, mode, seed)
            if cached[0]["fingerprint"] != expected:
                raise ValueError("Encoder changed")


def paired_parents(names, hits, actors):
    if digest(PROTOCOL) != EXTRA["repeat_protocol"]:
        raise ValueError("Changed repeat protocol")
    if hits.shape != (len(SEEDS), len(actors), len(names)):
        raise ValueError("Incomplete repeated folds")
    comparisons = {}
    for key, (child, parent) in PAIRS.items():
        if child not in names:
            continue
        if parent not in names:
            raise ValueError(f"Expected matched control {parent}")
        matched = hits[:, :, [names.index(parent), names.index(child)]]
        estimates = {key: aggregate(matched[start:], actors)[1] for key, start in (("all", 0), ("additional", 1))}
        comparisons[key] = {"reference": parent, **estimates}
    return comparisons


def summarize(names, mode):
    scores = {name: [] for name in names}
    hits, hashes = [], {}
    expected = None
    for seed in SEEDS:
        values = []
        for name in names:
            cached = read(name, mode, seed)
            if cached is None:
                raise FileNotFoundError(f"Missing {name} {mode} at seed {seed}")
            result, actors, labels, predictions = cached
            protocol = tuple(result[k] for k in ("clip_hash", "head", "optimizer", "device", "epochs", "head_seed"))
            if expected is None:
                expected, target = protocol, labels
            if protocol != expected or not np.array_equal(labels, target):
                raise ValueError("Mismatched task or readout")
            if hashes.setdefault(name, result["fingerprint"]) != result["fingerprint"]:
                raise ValueError("Changed model during repeats")
            scores[name].append(result["mean"])
            values.append(predictions == labels)
        hits.append(np.stack(values, axis=1))
    report = {"clip_hash": expected[0], "clips": len(target), "actors": len(np.unique(actors)),
              "head": expected[1], "models": {}}
    for name, item in scores.items():
        report["models"][name] = {"fingerprint": hashes[name], "by_fold_seed": dict(zip(SEEDS, item, strict=True))}
    matrix = np.stack(hits)
    if set(names) & MATCHED:
        report["matched"] = paired_parents(names, matrix, actors)
    for key, start in (("all", 0), ("additional", 1)):
        estimates = aggregate(matrix[start:], actors)
        for name, ci in zip(names, estimates, strict=True):
            avg = {k: float(np.mean([x[k] for x in scores[name][start:]])) for k in ("WA", "UA", "WF1")}
            report["models"][name][key] = {**avg, **ci}
            print(mode, key, name, round(avg["WA"], 4), np.round(ci["delta_reference_ci95"], 4))
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("names", nargs="+", choices=[REFERENCE, *SPEC["candidates"], *sorted(MATCHED)])
    cli.add_argument("--out", type=Path)
    cli.add_argument("--resume-folds", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.out:
        if args.names[0] != REFERENCE or len(args.names) < 2 or len(set(args.names)) != len(args.names):
            raise ValueError("Expected reference and distinct candidates")
        report = {"protocol": digest(PROTOCOL), **{k: summarize(args.names, k) for k in SPEC["splits"]}}
        if MATCHED & set(args.names):
            report["extension"] = digest(EXTENSION)
            models = {name.removesuffix("_pretrained") for name in args.names}
            if models.intersection(GROWTH["variants"]):
                report["depth"] = digest(DEPTH)
            if models.intersection(CONTINUATION["continuation"]["runs"]):
                report["distillation"] = digest(DISTILL)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    else:
        for name in args.names:
            repeat(name, resume_folds=args.resume_folds)
