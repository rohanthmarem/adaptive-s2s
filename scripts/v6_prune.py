import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
from scripts.v6_cache import digest
from scripts.v6_selection import sample_windows

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "out/encoder_v6"
PROTOCOL = ROOT / "experiments/encoder_v6/pruning_protocol.json"
PLAN = json.loads(PROTOCOL.read_bytes())


def windows(x, search, check, seed):
    if (search < 1 or check < 1 or len(x) != search + check or x.dtype != np.int8
            or x.ndim != 4 or x.shape[2:] != (4, 42)):
        raise ValueError("Invalid training window split")
    order = np.random.default_rng(seed).permutation(len(x))
    batch = torch.from_numpy(x[order]).float().flatten(1, 2) / 31.75
    return batch[:search], batch[search:]


def validate(keep, depth):
    if not keep or sorted(set(keep)) != list(keep) or min(keep) < 0 or max(keep) >= depth:
        raise ValueError("Expected distinct encoder blocks in original order")


@torch.inference_mode()
def route(model, frames, keep, batch):
    validate(keep, len(model.layers))
    layers = model.layers
    try:
        model.layers = torch.nn.ModuleList(layers[i] for i in keep)
        return torch.cat([model.encode(x)[0] for x in frames.split(batch)])
    finally:
        model.layers = layers


def agreement(target, reduced):
    if reduced.shape != target.shape or target.size(1) < 2:
        raise ValueError("Paired windows with at least two ticks required")
    dims = (0, 1)
    centered = F.cosine_similarity(target - target.mean(dims), reduced - reduced.mean(dims), dim=-1)
    change = F.cosine_similarity(target.diff(dim=1), reduced.diff(dim=1), dim=-1)
    result = {"centered_cosine": float(centered.mean()), "tick_delta_cosine": float(change.mean())}
    result["score"] = sum(result[k] * weight for k, weight in PLAN["metric"].items())
    if not np.isfinite(result["score"]):
        raise ValueError("Invalid path")
    return result


def greedy(model, x, size, batch):
    depth = len(model.layers)
    if not 1 <= size < depth:
        raise ValueError("Expected a reduction in depth")
    keep = list(range(depth))
    target = route(model, x, keep, batch)
    steps = []
    while len(keep) > size:
        candidates = []
        for i in keep:
            blocks = [k for k in keep if k != i]
            candidates.append({"removed": i, **agreement(target, route(model, x, blocks, batch))})
        best = max(candidates, key=lambda row: row["score"])
        keep.remove(best["removed"])
        steps.append({**best, "candidates": candidates})
        print("kept", keep, round(best["score"], 5), flush=True)
    return keep, steps


def audit(model, x, paths, batch):
    target = route(model, x, range(len(model.layers)), batch)
    return {key: agreement(target, route(model, x, keep, batch)) for key, keep in paths.items()}


def export(parent, keep, fingerprint, path):
    validate(keep, parent["config"]["layers"])
    if path.exists():
        raise ValueError("Refusing duplicate export")
    weights = {}
    for key, value in parent["weights"].items():
        if key.startswith("layers."):
            _, idx, suffix = key.split(".", 2)
            if int(idx) not in keep:
                continue
            key = f"layers.{keep.index(int(idx))}.{suffix}"
        weights[key] = value
    config = parent["config"] | {"layers": len(keep)}
    result = {**parent, "config": config, "weights": weights,
              "pruning": {"blocks": keep, "parent": fingerprint, "plan": digest(PROTOCOL)}}
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".tmp")
    torch.save(result, temp)
    temp.replace(path)


@torch.inference_mode()
def run(batch):
    torch.set_num_threads(1)
    plan = PLAN
    index = BASE / "extended/shards/ssl.json"
    source = BASE / plan["parent"] / "pretrained.pt"
    if digest(index) != plan["index_sha"] or digest(source) != plan["parent_sha"]:
        raise ValueError("Wrong base encoder or speech manifest")
    count = plan["search"] + plan["audit"]
    sample = np.concatenate([x for x, in sample_windows(index, count, ("x",))])
    search, check = windows(sample, plan["search"], plan["audit"], plan["seed"])
    parent = torch.load(source, map_location="cpu", weights_only=True)
    cfg = EncoderConfig(**parent["config"])
    depth, size = cfg.layers, plan["layers"]
    if (cfg.width != plan["width"] or depth != plan["initial_layers"]
            or parent["pretraining"]["index_sha"] != plan["index_sha"]):
        raise ValueError("Invalid teacher architecture or training provenance")
    model = StreamingAffect(cfg).eval()
    model.load_state_dict(parent["weights"])
    kept, steps = greedy(model, search, size, batch)
    paths = {"prefix": list(range(size)), "greedy": kept,
             "even": np.rint(np.linspace(0, depth - 1, size)).astype(int).tolist()}
    report = {"protocol": digest(PROTOCOL), "source": digest(Path(__file__)), "routes": paths,
              "trajectory": steps, "audit": audit(model, check, paths, batch), "exports": {}}
    for tag, mode in plan["paths"].items():
        path = BASE / tag / "pretrained.pt"
        if not path.exists():
            export(parent, paths[mode], plan["parent_sha"], path)
        state = torch.load(path, map_location="cpu", weights_only=True)
        expected = {"blocks": paths[mode], "parent": plan["parent_sha"], "plan": digest(PROTOCOL)}
        if state["pruning"] != expected or state["config"] != parent["config"] | {"layers": size}:
            raise ValueError("Mismatched export")
        result = StreamingAffect(EncoderConfig(**state["config"])).eval()
        result.load_state_dict(state["weights"])
        x = check[:batch]
        a, cache = result.encode(x[:, :32])
        b, _ = result.encode(x[:, 32:], cache)
        reference = route(model, x, paths[mode], batch)
        torch.testing.assert_close(result.encode(x)[0], reference)
        err = float((torch.cat((a, b), 1) - reference).abs().max())
        if not err <= 1e-4:
            raise ValueError("Noncausal export")
        report["exports"][tag] = {"sha": digest(path), "stream_error": err,
                                 "parameters": sum(p.numel() for p in result.parameters())}
        del result, state
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.batch)
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(report["audit"], report["exports"], flush=True)
