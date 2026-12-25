import argparse
import json
from pathlib import Path

RENAMES = {".self_attn.in_projs.0": ".self_attn.in_proj_weight", ".self_attn.out_projs.0": ".self_attn.out_proj.weight"}


def base_key(module):
    for old, new in RENAMES.items():
        if module.endswith(old):
            return module[: -len(old)] + new
    return module + ".weight"


def adapter_pairs(keys):
    modules = sorted({k.rsplit(".lora_", 1)[0] for k in keys if ".lora_" in k})
    missing = [m for m in modules if f"{m}.lora_A.weight" not in keys or f"{m}.lora_B.weight" not in keys]
    if missing:
        raise ValueError(f"adapter is missing A or B for {missing[:5]}")
    return {m: base_key(m) for m in modules}


def merge(base, adapter, scaling):
    import torch

    pairs = adapter_pairs(set(adapter))
    unknown = [b for b in pairs.values() if b not in base]
    if unknown:
        raise ValueError(f"adapter modules with no base weight: {unknown[:5]}")
    merged = dict(base)
    for module, key in pairs.items():
        down, up = adapter[f"{module}.lora_A.weight"].float(), adapter[f"{module}.lora_B.weight"].float()
        delta = scaling * (up @ down)
        if delta.shape != base[key].shape:
            raise ValueError(f"{key}: delta {tuple(delta.shape)} vs base {tuple(base[key].shape)}")
        merged[key] = (base[key].float() + delta).to(base[key].dtype)
    return merged, pairs


def main():
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file, save_file

    parser = argparse.ArgumentParser()
    parser.add_argument("adapter", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--scaling", type=float, default=2.0)
    parser.add_argument("--base", default=None)
    args = parser.parse_args()
    base = load_file(args.base or hf_hub_download("nvidia/personaplex-7b-v1", "model.safetensors"))
    merged, pairs = merge(base, load_file(args.adapter), args.scaling)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(merged, args.out)
    report = {"adapter": str(args.adapter), "scaling": args.scaling, "merged_modules": len(pairs), "base_tensors": len(base)}
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
