from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from benchmark_policy_check import eligible
from policy_check_data import DATA, DEST, digest
from policy_check_hidden import (
    CACHE,
    ENCODERS,
    ROOT,
    FrozenCache,
    checked_blocks,
    cpu,
    segments,
)
from policy_check_projection import fit_models, training, write
from threadpoolctl import threadpool_limits

from adaptive_s2s.affect_runtime import AffectRuntime
from inkling_duplex.policy_check_hidden import HiddenCheckPlanner


def backbone(model):
    return {
        k: v.numpy()
        for k, v in model.state_dict().items()
        if not k.startswith(("pool.", "head.", "listener."))
    }


def checkpoint_cache(checkpoint, candidates, cache=CACHE):
    current = FrozenCache(checkpoint, cache=cache)
    if current.cache.is_dir():
        return current
    weights = backbone(current.model)
    for path in candidates:
        if not path.is_file():
            continue
        prior = cache / "steps" / digest(path)
        if not prior.is_dir():
            continue
        model = AffectRuntime.load(path).model
        if model.cfg == current.model.cfg:
            other = backbone(model)
            if other.keys() == weights.keys() and all(
                np.array_equal(other[k], w) for k, w in weights.items()
            ):
                current.cache = prior
                break
    return current


def match_weights(weights, raw):
    quantized = {}
    for key, value in raw.items():
        if key.endswith("_quantized") and value.ndim == 2:
            stem = key.removesuffix("_quantized")
            scale, zero = raw[stem + "_scale"], raw[stem + "_zero_point"]
            if scale.shape != (value.shape[1],) or not np.all(np.isfinite(scale) & (scale > 0)):
                raise ValueError("Invalid per-channel scale")
            quantized[key] = (((value.astype(np.float32) - zero) * scale).T, scale[:, None])
    errors = []
    for key, weight in weights.items():
        if "model." + key in raw:
            if not np.array_equal(raw["model." + key], weight):
                raise ValueError(f"Graph mismatch at {key}")
        elif weight.ndim == 2:
            choices = [
                (float(np.max(np.abs(rounded - weight) / scale)), name)
                for name, (rounded, scale) in quantized.items()
                if rounded.shape == weight.shape
            ]
            error, name = min(choices, default=(float("inf"), None))
            if not error <= 0.5001:
                raise ValueError(f"Quantized graph mismatch at {key}")
            del quantized[name]
            errors.append(error)
        elif not any(np.array_equal(value, weight) for value in raw.values()):
            raise ValueError(f"Graph mismatch at {key}")
    if quantized:
        raise ValueError("Graph has unmatched quantized weights")
    return {
        "exact": len(weights) - len(errors),
        "int8": len(errors),
        "max_rounding_steps": max(errors, default=0),
    }


def graph_match(source, graph):
    import onnx

    raw = {i.name: onnx.numpy_helper.to_array(i) for i in onnx.load(graph).graph.initializer}
    return match_weights(backbone(source), raw)


def compare(planner, pairs):
    cosine = []
    counts = {
        k: {"torch_hints": 0, "onnx_hints": 0, "changed": 0, "max_score_error": 0.0}
        for k in ("standalone", "combined")
    }
    for row, block, gold, ticks in pairs:
        if ticks.shape != gold.shape or not np.isfinite(ticks).all():
            raise ValueError("Invalid streaming ONNX output")
        a, b = gold[-1].astype(float), ticks[-1].astype(float)
        cosine.append(float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))))
        quality = row.get("evidence", "good") if row.get("active", True) else "weak"
        for branch, frames in (("standalone", None), ("combined", block)):
            ref = planner.plan(row["text"], gold, frames=frames, evidence=quality)
            actual = planner.plan(row["text"], ticks, frames=frames, evidence=quality)
            stats = counts[branch]
            stats["torch_hints"] += int(ref.action == "answer_check")
            stats["onnx_hints"] += int(actual.action == "answer_check")
            stats["changed"] += int(actual != ref)
            if quality == "good":
                shift = planner.acoustic_delta(gold, frames) - planner.acoustic_delta(ticks, frames)
                stats["max_score_error"] = max(stats["max_score_error"], abs(shift))
            elif actual != planner.base.plan(row["text"], mode="text"):
                raise ValueError("Weak evidence changed the text plan")
    if not cosine or not np.isfinite(cosine).all() or min(cosine) <= 0:
        raise ValueError("Invalid streaming representation")
    return counts | {"n": len(cosine), "mean_cosine": float(np.mean(cosine)), "min_cosine": min(cosine)}


@torch.inference_mode()
def replay(planner, cache, compact, rows, path):
    if not rows or any(r["split"] != "train" for r in rows):
        raise ValueError("Use only training units for export checks")
    keys = [r["key"] for r in rows if eligible(r)]
    selected = set(sorted(keys, key=lambda k: hashlib.sha256(k.encode()).digest())[:256])

    def pairs():
        for group, blocks in segments(rows, path):
            if not any(r["key"] in selected for r in group):
                continue
            reference = cache.steps(blocks)
            for row, block, gold in zip(group, blocks, reference, strict=True):
                if row["key"] in selected:
                    x = torch.from_numpy(checked_blocks([block])[0].copy())[None]
                    yield row, block, gold, compact.encode(x)[0][0].numpy()

    report = compare(planner, pairs())
    if report["n"] != len(selected):
        raise ValueError("Incomplete training replay")
    return report


def prepare(domain):
    if domain == "sbc" and not (DEST / "train.jsonl").is_file():
        from policy_check_data import collect

        collect(DATA, DEST, "train")
    if domain == "ami" and not (CACHE / "scene_train.jsonl").is_file():
        from policy_check_ami import collect

        collect("scene_train")


def bind(checkpoint, bundle, domain, out):
    graph = bundle / "ticks.onnx" if bundle.is_dir() else bundle
    if not checkpoint.is_file() or graph.name != "ticks.onnx" or not graph.is_file():
        raise ValueError("Expected a frozen PyTorch checkpoint and an exported ticks.onnx bundle")
    if out.suffix != ".json" or out.resolve() == checkpoint.resolve():
        raise ValueError("Write the projection to a separate JSON file")
    sha = digest(graph)
    candidates = [ROOT / source for source in ENCODERS.values() if source]
    cache = checkpoint_cache(checkpoint, candidates)
    weights = graph_match(cache.model, graph)
    compact = AffectRuntime.load(graph.parent).model
    if compact.cfg != cache.model.cfg:
        raise ValueError("Source checkpoint and runtime configuration differ")
    prepare(domain)
    _, projection = next(fit_models(domain, [(checkpoint.name, cache)]))
    projection["graph_sha256"] = sha
    rows, baseline, path, _ = training(domain)
    planner = HiddenCheckPlanner.from_bound(projection, encoder=graph, baseline=baseline)
    check = replay(planner, cache, compact, rows, path)
    if digest(checkpoint) != projection["encoder_sha256"] or digest(graph) != sha:
        raise ValueError("Encoder or bundle changed during training")
    report = {"domain": domain, "weights": weights, "train_replay": check}
    write(out, projection | {"binding": report})
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--domain", choices=("sbc", "ami"), default="sbc")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cpu()
    with threadpool_limits(limits=1):
        bind(args.checkpoint, args.bundle, args.domain, args.out)
