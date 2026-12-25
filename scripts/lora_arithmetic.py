import argparse
from pathlib import Path

import mlx.core as mx

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out/adaptive"


def combine(first, second, weight_second):
    merged = {}
    for key in first:
        if key.endswith("lora_a"):
            merged[key] = mx.concatenate([first[key], second[key]], axis=1)
        elif key.endswith("lora_b"):
            merged[key] = mx.concatenate([first[key], weight_second * second[key]], axis=0)
    return merged


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", default="tone-lora")
    parser.add_argument("--second", default="scrambled-lora")
    parser.add_argument("--weight", type=float, default=-1.0)
    parser.add_argument("--name", default="tone-minus-scrambled")
    args = parser.parse_args()
    first = mx.load(str(OUT / args.first / "adapters.safetensors"))
    second = mx.load(str(OUT / args.second / "adapters.safetensors"))
    if set(first) != set(second):
        raise ValueError("adapters have different keys")
    (OUT / args.name).mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(OUT / args.name / "adapters.safetensors"), combine(first, second, args.weight))
    print(OUT / args.name, "rank", first[next(k for k in first if k.endswith("lora_a"))].shape[1] * 2)


if __name__ == "__main__":
    main()
