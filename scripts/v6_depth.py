import json
from dataclasses import asdict
from pathlib import Path

import pretrain_v6
import torch
import train_v6
import v6_nv_model

from adaptive_s2s import streaming_affect


@torch.no_grad()
def configure(model, variant, clips):
    model.eval()
    original = model.encode(clips)[0]
    optimized = v6_nv_model.select_blocks(model, **variant)
    error = float((model.encode(clips)[0] - original).abs().max())
    if not error < 1e-5:
        raise ValueError("Initial state changed")
    for layer in optimized:
        model.layers[layer].train()
    model.norm.requires_grad_(True).train()
    model.pool.requires_grad_(True).train()
    return {"initial_error": error, "layers": len(model.layers), "optimized": list(optimized),
            "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "parameters": sum(p.numel() for p in model.parameters())}


def run(args, path):
    design = json.loads(path.read_bytes())
    if (not args.pretrain_only or not args.init or args.name not in design["variants"]
            or any(getattr(args, name) != value for name, value in design["training"].items())):
        raise ValueError("Unexpected growth recipe")
    if train_v6.digest(args.index) != design["index_sha"] or train_v6.digest(args.init) != design["parent_sha"]:
        raise ValueError("Unexpected SSL training data or model")
    variant = design["variants"][args.name]
    stamp = {"design": train_v6.digest(path), "name": args.name,
             "files": {f.name: train_v6.digest(f) for f in map(Path, [
                 __file__, pretrain_v6.__file__, train_v6.__file__, v6_nv_model.__file__, streaming_affect.__file__,
             ])}}

    def prepare(model, inputs):
        parent = torch.load(args.init, map_location="cpu", weights_only=True)
        if ("training" in parent or parent["config"] != asdict(model.cfg)
                or parent["pretraining"]["index_sha"] != design["index_sha"]):
            raise ValueError("Unexpected parent metadata")
        stamp.update(configure(model, variant, inputs))
        print("depth", stamp["layers"], "trainable", stamp["trainable"], "max error",
              stamp["initial_error"], flush=True)

    pretrain_v6.pretrain(args, prepare=prepare)
    (args.out / "depth.json").write_text(json.dumps(stamp, indent=2, allow_nan=False) + "\n")
    train_v6.finish(args)


if __name__ == "__main__":
    run(train_v6.parse(pretraining=True), Path("depth_ssl_protocol.json"))
