from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from benchmark_policy_planner import decisions, ranking
from policy_ami import DATA, DEST, block_templates, disjoint, read_rows
from policy_check_data import digest, frame_range
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from train_policy_planner import ARTIFACT as ORIGINAL
from train_policy_planner import fit, fit_voice, operating_point

from inkling_duplex.policy import ReplyTurn
from inkling_duplex.policy_check import ContourScore
from inkling_duplex.policy_planner import (
    LinearScore,
    ReplyPlanner,
    planner_guard,
    text_features,
    voice_features,
)
from inkling_duplex.policy_qualification import (
    QualificationPlanner,
    qualification_voice,
    qualification_words,
)

ARTIFACT = Path("experiments/policy/qualification.json")
BROAD_FPR = 0.05
NOVEL_FPR = 0.075


def ami_clips(rows, root):
    current = None
    for row in rows:
        if current != row["meeting"]:
            current = row["meeting"]
            frames = np.load(root / "causal" / f"{current}.npy", mmap_mode="r")
            source = (root / "turns" / f"{current}.jsonl").read_text().splitlines()
            turns = {r["da_id"]: r["words"] for r in map(json.loads, source)}
        timed = turns[row["key"]]
        if " ".join(" ".join(w[0] for w in timed).split()) != row["text"]:
            raise ValueError("AMI transcript and frame boundaries disagree")
        first, last = frame_range(timed[0][1], timed[-1][2])
        if timed[0][1] < 0 or timed[-1][2] < timed[0][1]:
            raise ValueError("Invalid AMI speech times")
        if first >= last or last > len(frames):
            yield frames[:0], frames[:0]
            continue
        yield frames[first:last], frames[max(0, first - 100) : first]


def text_scores(features, labels, train, held):
    samples = [features[i] for i in train]
    heads = [fit(samples, labels[train] == label, 5) for label in ("UNC", "PART")]
    scores = np.array([[head(features[i]) for i in held] for head in heads])
    return heads, np.logaddexp(*scores)


def residual_model(samples, y, offset, penalty=20, clip=1.5):
    names = sorted(set().union(*(row.keys() for row in samples)))
    x = np.array([[r.get(name, np.nan) for name in names] for r in samples])
    means, scales = np.nanmean(x, axis=0), np.nanstd(x, axis=0)
    scales[scales == 0] = 1
    design = np.nan_to_num((x - means) / scales).clip(-clip, clip)

    def objective(weights):
        logits = design @ weights[:-1] + weights[-1] + offset
        loss = np.logaddexp(0, logits).sum() - y @ logits + penalty * (weights[:-1] @ weights[:-1]) / 2
        errors = expit(logits) - y
        partials = design.T @ errors + penalty * weights[:-1]
        return loss, np.r_[partials, errors.sum()]

    result = minimize(objective, np.zeros(len(names) + 1), method="L-BFGS-B", jac=True, tol=1e-9)
    if not result.success:
        raise ValueError(result.message)

    def keyed(values):
        return dict(zip(names, values.round(9).tolist(), strict=True))

    return ContourScore(LinearScore(0.0, keyed(result.x[:-1])), keyed(means), keyed(scales), clip)


def cutoff(y, z, active, novel):
    return max(
        operating_point(y[m], z[m], rate) for m, rate in [(active, BROAD_FPR), (active & novel, NOVEL_FPR)]
    )


def train(rows, clips, original):
    if not rows or any(r["split"] != "train" for r in rows):
        raise ValueError("Fit only AMI training examples")
    old = json.loads(original.read_text())["selection"]
    labels = np.array([r["annotation"] for r in rows])
    y = np.array([r["target"] for r in rows])
    words = [qualification_words(r["text"]) for r in rows]
    audio = [
        qualification_voice(r["text"], body, before=before, evidence=r["span"]["evidence"])
        for r, (body, before) in zip(rows, clips, strict=True)
    ]
    previous_words = [text_features(r["text"]) for r in rows]
    previous_voice = [voice_features(r["text"], r["cue"]) for r in rows]
    valid = np.array([bool(v) for v in audio])
    groups = np.array([r["team"] for r in rows])
    active = np.array([planner_guard(ReplyTurn.parse(r["text"]), ()) is None for r in rows])
    novel = np.zeros(len(y), dtype=bool)
    bare, lexical, fused = [np.full(len(y), np.nan) for _ in range(3)]
    for tr, va in GroupKFold(5).split(rows, groups=groups):
        training, held = [rows[i] for i in tr], [rows[i] for i in va]
        disjoint(training, held)
        unseen = {r["key"] for r in block_templates(training, held)}
        novel[va] = [r["key"] in unseen for r in held]
        previous = fit([previous_words[i] for i in tr], y[tr], old["penalty"])
        voice = fit_voice(previous_voice, y, tr)
        bare[va] = [
            previous(previous_words[i])
            + (old["audio_strength"] * voice(previous_voice[i]) if previous_voice[i] else 0)
            for i in va
        ]
        _, lexical[va] = text_scores(words, labels, tr, va)
        offset = np.full(len(y), np.nan)
        for inner, test in GroupKFold(4).split(tr, groups=groups[tr]):
            _, offset[tr[test]] = text_scores(words, labels, tr[inner], tr[test])
        good = tr[valid[tr]]
        correction = residual_model([audio[i] for i in good], y[good], offset[good])
        fused[va] = lexical[va] + [correction(correction.means | audio[i]) if audio[i] else 0.0 for i in va]
    methods = {"recalibrated": bare, "text": lexical, "fused": fused}
    if not all(np.isfinite(z).all() for z in methods.values()):
        raise ValueError("Missing cross-fitted estimates")
    thresholds = {k: cutoff(y, z, active, novel) for k, z in methods.items()}
    chosen = max(thresholds["text"], thresholds["fused"])
    heads, _ = text_scores(words, labels, np.arange(len(rows)), [])
    correction = residual_model([v for v in audio if v], y[valid], lexical[valid])
    model = QualificationPlanner(*heads, correction, chosen)
    report = {
        "n": len(rows),
        "usable_audio": int(valid.sum()),
        "outer_speaker_groups": len(set(groups)),
        "broad_fpr_budget": BROAD_FPR,
        "novel_fpr_budget": NOVEL_FPR,
        "cutoffs": thresholds,
        "old_model_sha256": digest(original),
        "oof": {
            subset: {
                "n": int(m.sum()),
                "positive": int(y[m].sum()),
                **{
                    method: ranking(y[m], z[m])
                    | decisions(y[m], z[m] >= (thresholds[method] if method == "recalibrated" else chosen))
                    for method, z in methods.items()
                },
            }
            for subset, m in (("eligible", active), ("novel", active & novel))
        },
    }
    return model, report


def export_reference(source, selection, destination):
    if source.resolve() == destination.resolve() or digest(source) != selection["old_model_sha256"]:
        raise ValueError("The original checkpoint must remain unchanged")
    ref = ReplyPlanner.from_file(source)
    candidate = replace(ref, threshold=selection["cutoffs"]["recalibrated"])
    output = asdict(candidate) | {
        "original_sha256": selection["old_model_sha256"],
        "train_sha256": selection["train_sha256"],
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_suffix(".tmp")
    temp.write_text(json.dumps(output, sort_keys=True, allow_nan=False, indent=2) + "\n")
    if ReplyPlanner.from_file(temp) != candidate:
        raise ValueError("Recalibrated reference did not round-trip")
    temp.replace(destination)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ami", type=Path, default=DATA)
    parser.add_argument("--data", type=Path, default=DEST)
    parser.add_argument("--original", type=Path, default=ORIGINAL)
    parser.add_argument("--out", type=Path, default=ARTIFACT)
    parser.add_argument("--export-recalibrated", type=Path)
    args = parser.parse_args()
    if args.out.resolve() == args.original.resolve():
        parser.error("Select a distinct qualification checkpoint")
    if args.export_recalibrated and args.export_recalibrated.resolve() in (
        args.out.resolve(),
        args.original.resolve(),
    ):
        parser.error("Select a distinct recalibration checkpoint")
    rows = read_rows(args.data, "train")
    stamp = digest(args.data / "ami_train.jsonl")
    if stamp != json.loads(args.original.read_text())["selection"]["train_sha256"]:
        raise ValueError("Training set differs from the original policy")
    with threadpool_limits(limits=1):
        model, selection = train(rows, ami_clips(rows, args.ami), args.original)
    selection["train_sha256"] = stamp
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(".tmp")
    temp.write_text(
        json.dumps(asdict(model) | {"selection": selection}, sort_keys=True, allow_nan=False, indent=2) + "\n"
    )
    if QualificationPlanner.from_file(temp) != model:
        raise ValueError("Weight serialization failed")
    temp.replace(args.out)
    if args.export_recalibrated:
        export_reference(args.original, selection, args.export_recalibrated)
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    main()
