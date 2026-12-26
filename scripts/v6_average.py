import argparse
import json
from pathlib import Path

import torch
from train_v6 import digest
from v6_data import WORK
from v6_reference import PROTOCOL


def average(name, members):
    if len(members) < 2 or len({m["model"] for m in members}) != len(members):
        raise ValueError("Use two or more different model families")
    first = members[0]
    shared = ("init_sha", "config", "seed")
    if not first["init_sha"] or any(m[k] != first[k] for k in shared for m in members):
        raise ValueError("Use a single pretraining checkpoint, configuration and fine-tuning seed")
    if any(k in m for k in ("podcast", "rank_fusion", "stem", "parents") for m in members):
        raise ValueError("Only combine original supervised encoders before packaging or specialized transfer")
    states = [m["weights"] for m in members]
    if any(s.keys() != states[0].keys() for s in states):
        raise ValueError("Incompatible model components")
    weights = {}
    for key, value in states[0].items():
        parts = [s[key] for s in states]
        if key in ("center", "scale") and any(not torch.equal(value, p) for p in parts):
            raise ValueError("Input normalization must match")
        result = torch.stack(parts).float().mean(0).to(value.dtype)
        if not result.isfinite().all():
            raise ValueError(f"Invalid weights for {key}")
        weights[key] = result
    return {k: first[k] for k in shared} | dict(model=f"{name}_{first['seed']}", weights=weights, epoch=None,
                                               parents=[m["model"] for m in members])


def run(work, name, families):
    if any(Path(k).name != k or not k.isidentifier() for k in [name, *families]) or name in families:
        raise ValueError("Choose distinct family names")
    folder = work / name
    folder.mkdir(exist_ok=True)
    for seed in PROTOCOL["selection"]["seeds"]:
        paths = [work / family / f"{family}_{seed}.pt" for family in families]
        members = [torch.load(path, map_location="cpu", weights_only=True) for path in paths]
        if any(m["seed"] != seed or m["model"] != path.stem for m, path in zip(members, paths, strict=True)):
            raise ValueError("Model provenance does not match the requested experiment")
        checkpoint = average(name, members)
        checkpoint["sources"] = {p.stem: digest(p) for p in paths}
        target = folder / f"{name}_{seed}.pt"
        torch.save(checkpoint, target)
        meta = {k: v for k, v in checkpoint.items() if k != "weights"}
        meta.update(parent_epochs=[m["epoch"] for m in members], sha256=digest(target))
        target.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
        print(target, meta["parents"], meta["sha256"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, default=WORK)
    p.add_argument("--name", required=True)
    p.add_argument("families", nargs="+")
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.work, args.name, args.families)
