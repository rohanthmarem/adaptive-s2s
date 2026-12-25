import argparse
import collections
import copy
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import log_softmax

from train_causal_v4 import (
    AFFECT_LABELS,
    emit_causal_cues_for_indices,
    load_causal_student,
)


def agreed(row):
    return row["modal_human_label"] == row["label"] and row["human_agree_acted"] >= 0.5


def fit_scores(rows, fold=4):
    good = [r for r in rows if r["evidence"] == "good" and r["affect_probs"]]
    if not good or fold not in range(5) or any(r["fold"] != fold for r in good):
        raise ValueError(f"Calibration needs fold {fold} only")
    x = np.log(
        np.maximum(1e-5, [[r["affect_probs"][k] for k in AFFECT_LABELS] for r in good])
    )
    y = np.array([AFFECT_LABELS.index(r["label"]) for r in good])

    def objective(p):
        lp = log_softmax(x * p[0] + p[1:], axis=1)
        return -lp[np.arange(len(y)), y].mean() + 0.001 * (p[1:] ** 2).sum()

    size = len(AFFECT_LABELS)
    fit = minimize(
        objective, [1.0] + [0.0] * size, bounds=[(0.25, 5)] + [(-5.0, 5.0)] * size
    )
    if not fit.success:
        raise ValueError(fit.message)
    return float(1 / fit.x[0]), tuple(map(float, fit.x[1:]))


def summarize(rows):
    labels = sorted({r["label"] for r in rows})
    counts = collections.Counter(r["label"] for r in rows)
    hits = collections.Counter(r["label"] for r in rows if r["label"] == r["pred_tone"])
    speakers = collections.defaultdict(list)
    for row in rows:
        speakers[row["speaker"]].append(int(row["label"] == row["pred_tone"]))
    return dict(
        n=len(rows),
        correct=sum(hits.values()),
        balanced_accuracy=np.mean([hits[k] / counts[k] for k in labels]),
        by_label={k: [hits[k], counts[k]] for k in labels},
        abstain=sum(not r["pred_tone"] for r in rows),
        speaker_hits={k: [sum(v), len(v)] for k, v in speakers.items()},
    )


def evaluate(path, rows, fold):
    model, q, sha = load_causal_student(path)
    dev = [r for r in rows if r["fold"] == fold and agreed(r)]
    test = [r for r in rows if r["fold"] == -1 and agreed(r)]
    if {r["speaker"] for r in dev} & {r["speaker"] for r in test}:
        raise ValueError("Test speaker in calibration")

    def infer(group, settings):
        return emit_causal_cues_for_indices(
            model, settings, group, list(range(len(group))), "runtime"
        )

    raw = copy.deepcopy(q)
    raw.affect_temperature = 1.0
    raw.affect_logit_bias = ()
    fitted = copy.deepcopy(q)
    fitted.affect_temperature, fitted.affect_logit_bias = fit_scores(
        infer(dev, raw), fold
    )
    result = dict(
        sha=sha,
        validation_fold=fold,
        temperature=fitted.affect_temperature,
        bias=fitted.affect_logit_bias,
    )
    for name, settings in [("default", q), ("fitted", fitted)]:
        direct = copy.deepcopy(settings)
        direct.affect_min_prob = direct.affect_top2_margin = direct.affect_margin = 0.0
        for mode, cfg in [(name, settings), (name + "_argmax", direct)]:
            pred = infer(test, cfg)
            result[mode] = {
                k: summarize([r for r in pred if r["corpus"] == k])
                for k in ("cremad", "ravdess")
            }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--meta",
        type=Path,
        default=Path("out/causal_prosody_v4/cache/affect_meta.json"),
    )
    parser.add_argument("--validation-fold", type=int, choices=range(5))
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    fold = (
        4
        if state.get("version") == "causal_prosody_v4"
        else state.get("validation_fold")
    )
    if fold is None:
        if args.validation_fold is None:
            parser.error(
                "Specify the validation fold used to train this legacy checkpoint"
            )
        fold = args.validation_fold
    elif args.validation_fold is not None and fold != args.validation_fold:
        parser.error("Validation fold differs from checkpoint")
    torch.set_num_threads(1)
    result = evaluate(args.checkpoint, json.loads(args.meta.read_text()), fold)
    args.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
