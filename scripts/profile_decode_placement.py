import argparse
import csv
import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import product
from math import ceil
from pathlib import Path
from statistics import median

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
    if "loaded 288 tensors from lora file" not in log:
        raise ValueError("Missing adapter")
    if not expected["host_expert_layers"]:
        mapped = sum(map(float, re.findall(r"MTL0_Mapped model buffer size =\s*([\d.]+) MiB", log)))
        if (
            "offloaded 49/49 layers to GPU" not in log
            or "MoE cache size =" in log
            or abs(mapped - expected["metal_mapped_mib"]) > 0.02
        ):
            raise ValueError("Expected the complete Q2 expert set on Metal")
        return {"cache_allocated_mib": 0, "host_expert_mib": 0, "metal_mapped_mib": round(mapped, 2)}
    if "direct I/O on (LLAMA_MOE_CACHE_DIRECT_IO)" not in log:
        raise ValueError("Missing direct I/O")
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


def archive_pairs():
    from profile_decode_prefill import matching_pass, prompt_passes

    def read_run(run):
        directory = ARTIFACTS / PRIOR_RUNS[run]
        completed = {}
        with (directory / "rows.jsonl").open() as entries, (directory / "server.log").open() as log:
            timings = prompt_passes(log)
            for row in map(json.loads, entries):
                if "predicted_n" not in row["server"]:
                    if (run, row["id"]) != ("q2_loop12", "ev_hinv09"):
                        raise ValueError(f"Unexpected cancellation in {run}")
                    continue
                task = matching_pass(row, timings)
                key = row["suite"], row["id"], row.get("iteration", 0)
                if key in completed or task["last_n"] != 4 or task["passes"] != 2:
                    raise ValueError(f"Expected one two-pass replay for {key}")
                completed[key] = (row, task)
        return completed

    for reference, candidate in (("q4_loop4", "q4_loop8"), ("q2_loop8", "q2_loop12")):
        before, after = read_run(reference), read_run(candidate)
        if not after.keys() <= before.keys():
            raise ValueError("Unmatched completed prompts")
        for key, (right, stage) in after.items():
            left, prior = before[key]
            if (prior["cache_n"], prior["prompt_n"]) != (stage["cache_n"], stage["prompt_n"]):
                raise ValueError(f"Lengths changed for {key}")
            sample = {
                "reference": reference,
                "candidate": candidate,
                "suite": key[0],
                "id": key[1],
                "iteration": key[2],
                "cache_n": prior["cache_n"],
                "prompt_n": prior["prompt_n"],
            }
            for label, row in (("before", left), ("after", right)):
                sample[f"{label}_reply_sha256"] = sha256(row["text"].encode()).hexdigest()
                for metric in ("first_token_s", "first_phrase_s", "total_s"):
                    sample[f"{label}_{metric}"] = round(row[metric], 6)
            yield sample


def summarize_archive(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["reference"], row["candidate"], row["suite"]].append(row)
    return [
        {
            "reference": before,
            "candidate": after,
            "suite": suite,
            "pairs": len(samples),
            "distinct_ids": len({r["id"] for r in samples}),
            "exact_replies": sum(r["before_reply_sha256"] == r["after_reply_sha256"] for r in samples),
            "median_paired_reduction_s": {
                metric: round(median(float(r[f"before_{metric}"]) - float(r[f"after_{metric}"]) for r in samples), 6)
                for metric in ("first_token_s", "first_phrase_s", "total_s")
            },
        }
        for (before, after, suite), samples in groups.items()
    ]


def inspect_weights(verify_runs=False):
    _, q2, q4, targets = local_weights()
    compact = layouts(q2)
    baseline = layouts(q4)
    changed = [name for name in targets if q2[name].ggml_type != q4[name].ggml_type]
    core = [name for name in targets if int(name.split(".")[1]) in CORE]
    experts = {name for name in q2 if name.endswith("_exps.weight")}
    routers = {f"blk.{i}.ffn_gate_inp.weight" for i in BLOCKS}
    differences = {k for k in q2 if q2[k].ggml_type != q4[k].ggml_type}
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
        "tensor_descriptors": {
            "matched_shapes": len(q2),
            "different_types": len(differences),
            "expert_matrices": len(experts),
            "different_expert_types": len(differences & experts),
            "routers_fp32_in_both": sum(q2[k].ggml_type == q4[k].ggml_type == 0 for k in routers),
            "other_changes_outside_experts_and_lora": sorted(differences - experts - targets),
            "tensor_contents_compared": False,
            "routing_decisions_compared": False,
        },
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
            "q2_resident": {
                **placement(compact, BLOCKS, 0),
                "metal_mapped_mib": sum(t.size for k, t in q2.items() if k != "token_embd.weight") / MIB,
            },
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
    parser.add_argument("--archive-pairs", type=Path, help="Export matched pre-append replays from the archived logs.")
    parser.add_argument(
        "--verify-runs", action="store_true", help="Check allocations against archived local server logs."
    )
    args = parser.parse_args()
    data = inspect_weights(args.verify_runs or bool(args.archive_pairs))
    if args.archive_pairs:
        rows = list(archive_pairs())
        with args.archive_pairs.open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        data["archived_checkpoint_replays"] = {
            "sha256": sha256(args.archive_pairs.read_bytes()).hexdigest(),
            "equal_budget": False,
            "append_prefill": False,
            "prompt_hashes_available": False,
            "results": summarize_archive(rows),
        }
    report = json.dumps(data, indent=2) + "\n"
    if args.out:
        args.out.write_text(report)
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
