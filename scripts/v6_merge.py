import argparse
import hashlib
import json
from pathlib import Path

import torch

PROTOCOL = Path("experiments/encoder_v6/merge_protocol.json")
SPEC = json.loads(PROTOCOL.read_text())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def interpolate(pretrained, source, members, fraction):
    if not members or not 0 <= fraction <= 1 or len({m["seed"] for m in members}) != len(members):
        raise ValueError("Expected an interpolation fraction and distinct training seeds")
    reference = pretrained["weights"]
    for m in members:
        standard = {"pool_width": 0}
        if (standard | m["config"] != standard | pretrained["config"] or m["init_sha"] != source
                or m["data_sha"] != members[0]["data_sha"] or m["weights"].keys() != reference.keys()
                or m["model"].rsplit("_", 1)[0] != members[0]["model"].rsplit("_", 1)[0]):
            raise ValueError("Incompatible training runs")
        if {"calibration", "perceptual", "rank_fusion", "conversation", "podcast", "stem"} & m.keys():
            raise ValueError("Mix plain, uncalibrated affect models only")
    result = {}
    for key, base in reference.items():
        weights = [m["weights"][key] for m in members]
        if any(w.shape != base.shape for w in weights):
            raise ValueError(f"Incompatible tensor for {key}")
        tuned = torch.stack(weights).float().mean(0)
        if key.startswith(("pool.", "head.", "listener.")):
            value = tuned
        else:
            value = torch.lerp(base.float(), tuned, fraction)
        result[key] = value.to(weights[0].dtype)
        if not result[key].isfinite().all():
            raise ValueError(f"Non-finite tensor for {key}")
    return result


def build(args):
    torch.set_num_threads(1)
    source = digest(args.pretrained)
    pretrained = torch.load(args.pretrained, weights_only=True, map_location="cpu")
    models = [torch.load(p, weights_only=True, map_location="cpu") for p in args.members]
    if sorted(m["seed"] for m in models) != SPEC["seeds"]:
        raise ValueError("Use every predeclared seed exactly once")
    hashes = {m["seed"]: digest(p) for p, m in zip(args.members, models, strict=True)}
    args.out.mkdir(exist_ok=False, parents=True)
    family = models[0]["model"].rsplit("_", 1)[0]
    outputs = {}
    for percent in SPEC["tuned_percent"]:
        selections = [models]
        if percent != 100:
            selections.extend([m] for m in models)
        for group in selections:
            seeds = sorted(m["seed"] for m in group)
            single = len(group) == 1
            name = f"interp{percent}_{family}_" + (str(seeds[0]) if single else "mean")
            weights = interpolate(pretrained, source, group, percent / 100)
            path = args.out / f"{name}.pt"
            meta = {"model": name, "seed": seeds[0] if single else None, "epoch": group[0]["epoch"] if single else None,
                    "config": group[0]["config"], "init_sha": source, "data_sha": group[0]["data_sha"],
                    "members": {str(s): hashes[s] for s in seeds}, "tuned_percent": percent}
            torch.save(meta | {"weights": weights}, path)
            outputs[name] = meta | {"sha": digest(path)}
    (args.out / "sources.json").write_text(json.dumps({"protocol": digest(PROTOCOL), "outputs": outputs}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pretrained", type=Path)
    parser.add_argument("members", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    build(parser.parse_args())
