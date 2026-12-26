from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from benchmark_policy_check import eligible
from calibrate_policy_check import CALIBRATION
from policy_check_ami import frame_path, observations
from policy_check_data import DATA, DEST, digest, read_split
from policy_check_hidden import CACHE, ENCODERS, FrozenCache, cpu, segments
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from train_policy_check import ARTIFACT, fit_voice, train
from train_policy_planner import fit, scores_at

from inkling_duplex.policy_check import CheckPlanner, check_words

SCENE = CACHE / "ami/baseline.json"
FROZEN_SCENE = Path("experiments/policy/check_scene.json")
PENALTIES = (30, 300, 3000)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def training(domain):
    if domain == "sbc":
        rows, inputs = read_split(DEST, "train")
        source, frames = ARTIFACT, DATA / "causal"
    elif domain == "ami":
        rows, inputs = observations("scene_train")
        if {r["split"] for r in rows} != {"scene_train"}:
            raise ValueError("Only scenario training speakers can supply AMI punctuation labels")
        rows = [r | {"split": "train"} for r in rows]
        source = FROZEN_SCENE if FROZEN_SCENE.exists() else SCENE
        frames = frame_path("scene_train")
        if not source.exists():
            planner, details = train(rows)
            details["train_sha256"] = inputs["sha256"]
            write(source, asdict(planner) | {"selection": details})
    else:
        raise ValueError("Unknown domain")
    selection = json.loads(source.read_text())["selection"]
    if {r["split"] for r in rows} != {"train"} or inputs["sha256"] != selection["train_sha256"]:
        raise ValueError("Projection training split differs from the baseline")
    return rows, source, frames, selection


def folds(rows, selection):
    if not rows or any(r["split"] != "train" for r in rows):
        raise ValueError("Only training examples may be cross-fitted")
    groups = np.asarray([r["team"] for r in rows])
    words = [check_words(r["text"]) for r in rows]
    y = np.asarray([r["target"] for r in rows])
    usable = np.asarray([bool(r["voice"]) for r in rows])
    seen = np.zeros(len(rows), bool)
    for held in selection["held_groups"]:
        mask = np.isin(groups, held)
        if not np.any(mask) or np.any(mask & seen):
            raise ValueError("Overlapping held speaker groups")
        seen |= mask
        train_idx, test_idx = np.flatnonzero(~mask), np.flatnonzero(mask)
        text = fit([words[i] for i in train_idx], y[train_idx], selection["text_penalty"])
        voiced = train_idx[usable[train_idx]]
        model = fit_voice([rows[i]["voice"] for i in voiced], y[voiced], selection["voice_trial"])
        lexical = np.asarray([text(w) for w in words])
        pitch = np.asarray([model(r["voice"]) for r in rows])
        yield train_idx, test_idx, lexical, pitch
    if not np.all(seen):
        raise ValueError("Incomplete cross-fitting")


def solve(x, target, offset, penalty):
    x = x.astype(np.float64)
    center, scale = x.mean(0), x.std(0)
    scale[scale == 0] = 1
    x -= center
    x /= scale

    def objective(theta):
        w, bias = theta[:-1], theta[-1]
        z = x @ w + bias + offset
        residual = expit(z) - target
        loss = np.logaddexp(0, (1 - 2 * target) * z).sum() + 0.5 * penalty * (w @ w)
        return loss, np.r_[residual @ x + penalty * w, residual.sum()]

    result = minimize(
        objective, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B", options={"maxiter": 500}
    )
    if not result.success:
        raise ValueError(result.message)
    direction = result.x[:-1] / scale
    return direction, float(result.x[-1] - center @ direction)


def fit_head(x, y, indices, words, pitch, usable, kind, penalty):
    if kind == "prior":
        offset = logit(y[indices].mean())
    elif kind == "words":
        offset = words[indices]
    elif kind == "residual":
        indices = indices[usable[indices]]
        offset = words[indices] + pitch[indices]
    else:
        raise ValueError("Unknown acoustic residual target")
    return solve(x[indices], y[indices], offset, penalty)


def last_steps(cache, rows, path):
    x = np.empty((len(rows), cache.info["width"]), np.float32)
    i = 0
    for _, blocks in segments(rows, path):
        for h in cache.steps(blocks):
            if len(h) < 2:
                raise ValueError("Training endpoint has fewer than two ticks")
            x[i] = h[-1]
            i += 1
    if i != len(rows):
        raise ValueError("Missing final steps")
    return x


def match_false(y, words, delta, usable, threshold, limit):
    negative = y == 0
    n_fixed = int(np.sum(negative & ~usable & (words >= threshold)))
    allowed = limit - n_fixed
    if allowed < 0:
        raise ValueError("The lexical fallback alone exceeds this budget")
    scores = words + delta
    negatives = np.sort(scores[usable & negative])[::-1]
    if len(negatives) > allowed and negatives[allowed] >= threshold:
        offset = float(threshold - negatives[allowed] - 1e-8)
    else:
        offset = 0.0
    return scores_at(y, scores + offset * usable, threshold) | {"offset": offset}


def search(rows, selection, planner, splits, x, lower_limit):
    y = np.asarray([r["target"] for r in rows])
    usable = np.asarray([bool(r["voice"]) for r in rows])
    active = np.asarray([eligible(r) for r in rows])
    threshold = planner.threshold
    words, pitch = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
    predictions = {
        (kind, p): np.full(len(rows), np.nan) for kind in ("prior", "words", "residual") for p in PENALTIES
    }
    for tr, val, text, audio in splits:
        words[val], pitch[val] = text[val], audio[val]
        for (kind, p), scores in predictions.items():
            w, b = fit_head(x, y, tr, text, planner.strength * audio, usable, kind, p)
            scores[val] = x[val] @ w + b

    def stats(delta):
        if not np.isfinite(words + delta).all():
            raise ValueError("Incomplete speaker-held predictions")
        return scores_at(y[active], (words + delta)[active], threshold)

    reference = stats(planner.strength * pitch)
    if reference["average_precision"] != selection["common_threshold_oof"]["fused"]["average_precision"]:
        raise ValueError("Original out-of-fold baseline changed")
    budget = max(stats(0)["false_hints"], reference["false_hints"])
    summary = {"text": stats(0), "contour": reference, "max_false_hints": budget}
    limit = stats(0)["false_hints"] if lower_limit is None else lower_limit

    def conservative(delta, mask):
        return match_false(y[active], words[active], delta[active], mask[active], threshold, limit)

    lower = {"limit": limit, "contour": conservative(planner.strength * pitch, usable)}
    summary["lower_budget"] = lower
    full_words = np.array([planner.score(r["text"]) for r in rows])
    full_pitch = np.array([planner.strength * planner.voice(r["voice"]) for r in rows])
    heads = {}
    for branch in ("standalone", "combined"):
        candidates = []
        for (kind, p), scores in predictions.items():
            if branch == "standalone" and kind == "residual":
                continue
            for scale in (0.125, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5):
                for mix in (0.0,) if branch == "standalone" else (0.5, 0.75, 0.9, 1.0):
                    contour_weight = mix * planner.strength
                    delta = scale * scores + contour_weight * pitch
                    if branch == "combined":
                        delta = delta * usable
                    result = stats(delta)
                    if result["false_hints"] <= budget:
                        candidates.append(
                            result | {"kind": kind, "l2": p, "scale": scale, "contour_weight": contour_weight}
                        )
        if not candidates:
            raise ValueError("No projection satisfies the original training intervention budget")
        best = max(candidates, key=lambda item: item["average_precision"])
        summary[branch] = best
        mask = usable if branch == "combined" else np.ones_like(usable)
        hidden = predictions[best["kind"], best["l2"]]
        delta = best["scale"] * hidden + best["contour_weight"] * pitch
        lower[branch] = conservative(mask * delta, mask)
        direction, bias = fit_head(
            x, y, np.arange(len(y)), full_words, full_pitch, usable, best["kind"], best["l2"]
        )
        heads[branch] = {
            "bias": bias * best["scale"],
            "direction": np.round(direction * best["scale"], 10).tolist(),
            "contour_weight": best["contour_weight"],
        }
    return heads, summary


def fit_models(domain, caches):
    rows, source, path, selection = training(domain)
    limit = None
    if domain == "sbc":
        prior = json.loads(CALIBRATION.read_text())
        if prior["source_sha256"] != digest(source):
            raise ValueError("Incompatible SBC intervention budget")
        limit = prior["all_eligible_oof"]["balanced"]["false_hints"]
    planner = CheckPlanner.from_file(source)
    parts = list(folds(rows, selection))
    for name, cache in caches:
        x = last_steps(cache, rows, path)
        heads, scores = search(rows, selection, planner, parts, x, limit)
        result = heads | {
            "baseline_sha256": digest(source),
            "encoder_sha256": cache.info["encoder_sha256"],
            "train_sha256": selection["train_sha256"],
            "oof": scores,
        }
        yield name, result


def build(domain, encoders):
    for name, result in fit_models(domain, ((name, FrozenCache(name)) for name in encoders)):
        write(CACHE / domain / f"{name}.json", result)
        print(domain, name, result["oof"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("domain", choices=("sbc", "ami"))
    parser.add_argument("models", nargs="+", choices=ENCODERS)
    args = parser.parse_args()
    cpu()
    with threadpool_limits(limits=1):
        build(args.domain, args.models)
