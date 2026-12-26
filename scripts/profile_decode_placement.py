import argparse
import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from itertools import product
from math import ceil
from pathlib import Path

from decode_gguf import HEADERS, local_weights
from inkling_decode import ARTIFACTS, RELEASE

MIB = 1 << 20
EXPERTS = 128
EXPERTS_USED = 8
CORE = range(6, 18)
PASSES = 3
BLOCKS = range(24)
BUDGET_MIB = 5888
MIN_SLOTS = 8 * EXPERTS_USED
Q4_BUDGET_MIB = 5399
Q4_MIN_SLOTS = 3 * EXPERTS_USED
MANIFEST = Path(__file__).resolve().parents[1] / "experiments/decode/placement.json"
PRIOR_RUNS = {
    "q4_cache": "cache4",
    "q4_loop2": "loop2",
    "q4_loop4": "loop4",
    "q4_loop6": "loop6",
    "q4_loop8": "loop8",
    "q2_loop8": "q2loop8",
    "q2_loop12": "q2mix",
}


@dataclass(frozen=True)
class Layout:
    blocks: tuple[int, ...]
    types: tuple[int, ...]
    bytes_per_expert: tuple[int, ...]

    @property
    def size(self):
        return sum(self.bytes_per_expert) * EXPERTS

    def bank_bytes(self, slots):
        return sum(((slots + 1) * width + 31) // 32 * 32 for width in self.bytes_per_expert)


def layouts(tensors):
    groups = defaultdict(list)
    for block in BLOCKS:
        entries = [
            tensors[name]
            for part in ("gate_up", "down")
            for kind in ("weight", "scale")
            if (name := f"blk.{block}.ffn_{part}_exps.{kind}") in tensors
        ]
        if sum(len(t.shape) == 3 for t in entries) != 2 or any(t.shape[-1] != EXPERTS for t in entries):
            raise ValueError(f"Unexpected Inkling expert layout in block {block}")
        groups[tuple((t.shape, t.ggml_type, t.size) for t in entries)].append(block)
    return [
        Layout(tuple(blocks), tuple(t for _, t, _ in group), tuple(n // EXPERTS for _, _, n in group))
        for group, blocks in groups.items()
    ]


def placement(groups, pinned, cache_mib):
    pinned = set(pinned)
    host = [(g, set(g.blocks) - pinned) for g in groups if not pinned.issuperset(g.blocks)]
    host_bytes = sum(g.size * len(ids) for g, ids in host)
    visited = sum(g.size * sum(PASSES if i in CORE else 1 for i in ids) for g, ids in host)
    pinned_bytes = sum(g.size * len(g.blocks) for g in groups) - host_bytes
    allocated, slots = 0, []
    for group, ids in host:
        budget = cache_mib * MIB * group.size * len(ids) // host_bytes
        count = min(len(ids) * EXPERTS, budget // sum(group.bytes_per_expert) - 1)
        while count >= EXPERTS_USED and group.bank_bytes(count) > budget:
            count -= 1
        if count < EXPERTS_USED:
            raise ValueError("Cache cannot hold the eight selected experts for every layout")
        slots.append(count)
        allocated += group.bank_bytes(count)
    return {
        "host_expert_layers": sorted(set(BLOCKS) - pinned),
        "host_expert_mib": host_bytes / MIB,
        "host_mib_counting_revisits": visited / MIB,
        "pinned_expert_mib": pinned_bytes / MIB,
        "cache_mib": cache_mib,
        "cache_slots": slots,
        "cache_allocated_mib": allocated / MIB,
        "expert_allocation_mib": (pinned_bytes + allocated) / MIB,
    }


def verify_server(log, expected):
    checks = {
        "inkling2_loop.loop.count u32": "3",
        "inkling2_loop.loop.start u32": "6",
        "inkling2_loop.loop.end u32": "18",
        "inkling2_loop.loop.varying bool": "false",
        "n_layer": "48",
        "n_expert": "128",
        "n_expert_used": "8",
    }
    for key, value in checks.items():
        if not re.search(rf"\b{re.escape(key)}\s*=\s*{value}\s*$", log, re.MULTILINE):
            raise ValueError(f"Missing or unexpected {key}")
    if "loaded 288 tensors from lora file" not in log or "direct I/O on (LLAMA_MOE_CACHE_DIRECT_IO)" not in log:
        raise ValueError("Missing adapter or direct I/O")
    match = re.search(r"MTL0 MoE cache size =\s*([\d.]+) MiB for ([\d.]+) MiB of host experts", log)
    if not match or "MoE cache budget is too small" in log:
        raise ValueError("Missing or insufficient expert cache")
    observed = dict(zip(("cache_allocated_mib", "host_expert_mib"), map(float, match.groups()), strict=True))
    for key, actual in observed.items():
        if abs(actual - expected[key]) > 0.0051:
            raise ValueError(f"{key} mismatch, expected {expected[key]}, got {actual}")
    return observed


def minimize_host_visits(groups, budget_mib, min_slots):
    if not EXPERTS_USED <= min_slots <= EXPERTS:
        raise ValueError("Infeasible cache floor")
    options = []
    for group in groups:
        order = sorted(group.blocks, key=lambda i: i not in CORE)
        options.append(
            [
                (
                    group.size * n,
                    group.size * sum(PASSES if i in CORE else 1 for i in order[:n]),
                    order[:n],
                    group.size * (len(order) - n),
                    group.bank_bytes(min_slots),
                )
                for n in range(len(order) + 1)
            ]
        )
    best, best_saved = None, -1
    total = sum(g.size * len(g.blocks) for g in groups)
    for choice in product(*options):
        used = sum(row[0] for row in choice)
        cache = (budget_mib * MIB - used) // MIB
        if cache <= 0 or used == total:
            continue
        saved = sum(row[1] for row in choice)
        if saved <= best_saved:
            continue
        if any(n and cache * MIB * n < floor * (total - used) for _, _, _, n, floor in choice):
            continue
        best_saved = saved
        best = placement(groups, [i for row in choice for i in row[2]], cache)
    if best is None:
        raise ValueError("No placement fits the expert budget and slot floor")
    return best


def inspect_weights(verify_runs=False):
    _, q2, q4, targets = local_weights()
    compact = layouts(q2)
    baseline = layouts(q4)
    changed = [name for name in targets if q2[name].ggml_type != q4[name].ggml_type]
    core = [name for name in targets if int(name.split(".")[1]) in CORE]
    loop_bytes = sum(g.size * len(set(g.blocks).intersection(CORE)) for g in compact)
    report = {
        "release": RELEASE,
        "sources": [
            "https://thinkingmachines.ai/news/inkling-2-mini/",
            f"https://github.com/ggml-org/llama.cpp/blob/{RELEASE}/src/models/inkling2-loop.cpp",
            f"https://github.com/ggml-org/llama.cpp/blob/{RELEASE}/src/models/inkling2.cpp",
            f"https://github.com/ggml-org/llama.cpp/blob/{RELEASE}/src/llama-moe-cache.cpp",
        ],
        "header_only": {name: asdict(spec) for name, spec in HEADERS.items()},
        "schedule": {
            "physical_blocks": len(BLOCKS),
            "repeated_blocks": list(CORE),
            "passes": PASSES,
            "varying": False,
            "logical_blocks": len(BLOCKS) + (PASSES - 1) * len(CORE),
            "experts": EXPERTS,
            "selected_per_token": EXPERTS_USED,
        },
        "attention_lora": {
            "alpha": 32,
            "rank": 8,
            "targets": len(targets),
            "core_targets": len(core),
            "q4_q8_0_targets": sum(q4[k].ggml_type == 8 for k in targets),
            "q2_changed_types": len(changed),
            "q2_core_changed_types": len(set(changed).intersection(core)),
            "q2_target_mib": sum(q2[k].size for k in targets) / MIB,
            "q4_target_mib": sum(q4[k].size for k in targets) / MIB,
            "q2_extra_mib_for_q4_projections": sum(q4[k].size - q2[k].size for k in targets) / MIB,
        },
        "q2_layouts": [asdict(group) for group in compact],
        "q4_layouts": [asdict(group) for group in baseline],
        "q2_expert_budget_mib": BUDGET_MIB,
        "q2_minimum_cache_slots_per_layout": MIN_SLOTS,
        "q4_expert_budget_mib": Q4_BUDGET_MIB,
        "q4_minimum_cache_slots_per_layout": Q4_MIN_SLOTS,
        "predicted_allocations": {
            "q4_cache": placement(baseline, (), 4096),
            "q4_loop2": placement(baseline, range(6, 8), 512),
            "q4_loop4": placement(baseline, range(6, 10), 1024),
            "q4_loop6": placement(baseline, range(6, 12), 1536),
            "q4_loop8": placement(baseline, range(6, 14), 1024),
            "q4_equal_budget_optimized": minimize_host_visits(baseline, Q4_BUDGET_MIB, Q4_MIN_SLOTS),
            "q2_loop8": placement(compact, range(6, 14), 512),
            "q2_loop12": placement(compact, CORE, 768),
            "q2_equal_budget_loop": placement(compact, CORE, BUDGET_MIB - ceil(loop_bytes / MIB)),
            "q2_equal_budget_optimized": minimize_host_visits(compact, BUDGET_MIB, MIN_SLOTS),
        },
    }
    if verify_runs:
        report["observed_allocations"] = {
            run: verify_server((ARTIFACTS / folder / "server.log").read_text(), report["predicted_allocations"][run])
            for run, folder in PRIOR_RUNS.items()
        }
    return report


def main():
    parser = argparse.ArgumentParser(
        description="Inspect only the pinned GGUF headers and model b13718 cache allocation."
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--verify-runs", action="store_true", help="Check allocations against archived local server logs."
    )
    args = parser.parse_args()
    report = json.dumps(inspect_weights(args.verify_runs), indent=2) + "\n"
    if args.out:
        args.out.write_text(report)
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
