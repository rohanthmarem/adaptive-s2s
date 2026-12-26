from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmark_policy_check_hidden import BASELINES, inputs
from policy_check_bind import checkpoint_cache, compare
from policy_check_data import digest
from policy_check_hidden import ENCODERS, ROOT, FrozenCache, cpu
from policy_check_projection import write
from threadpoolctl import threadpool_limits

from inkling_duplex.policy_check_hidden import HiddenCheckPlanner


def benchmark(sidecar, checkpoint, bundle):
    data = json.loads(sidecar.read_text())
    domain = data["binding"]["domain"]
    split = {"sbc": "whisper", "ami": "scene_test"}[domain]
    baseline = BASELINES[domain]
    if bundle.name == "ticks.onnx":
        bundle = bundle.parent
    planner = HiddenCheckPlanner.from_bound(data, encoder=bundle, baseline=baseline)
    direct = checkpoint_cache(checkpoint, [ROOT / p for p in ENCODERS.values() if p])
    graph = FrozenCache(bundle)
    if (
        direct.info["encoder_sha256"] != data["encoder_sha256"]
        or graph.info["encoder_sha256"] != data["graph_sha256"]
    ):
        raise ValueError("Projection is bound to a different checkpoint or graph")
    rows, source, inputs_sha = inputs(split)

    def pairs():
        for records, blocks in source():
            yield from zip(records, blocks, direct.steps(blocks), graph.steps(blocks), strict=True)

    parity = compare(planner, pairs())
    if parity["n"] != len(rows):
        raise ValueError("Incomplete held replay")
    return {
        "domain": domain,
        "split": split,
        "inputs_sha256": inputs_sha,
        "projection_sha256": digest(sidecar),
        "baseline_sha256": data["baseline_sha256"],
        "train_sha256": data["train_sha256"],
        "encoder_sha256": data["encoder_sha256"],
        "graph_sha256": data["graph_sha256"],
        "weights": data["binding"]["weights"],
        "train_replay": data["binding"]["train_replay"],
        "held_replay": parity,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sidecar", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out and (args.out.suffix != ".json" or args.out.resolve() == args.sidecar.resolve()):
        parser.error("Write replay results to a separate JSON file")
    cpu()
    with threadpool_limits(limits=1):
        result = benchmark(args.sidecar, args.checkpoint, args.bundle)
        if args.out:
            write(args.out, result)
        print(json.dumps(result, indent=2))
