import argparse
import json
import re
from collections import Counter
from pathlib import Path

from benchmark_decode import benchmark_command, run_benchmark
from benchmark_decode_placement import arm_options, frozen_inputs, read_rows
from decode_controls import control_rows, ordered_replies, save_cases
from inkling_decode import Q2, RELEASE
from profile_decode_placement import BLOCKS, EXPERTS, EXPERTS_USED, MANIFEST, Layout, placement, verify_server
from profile_decode_prefill import matching_pass, prompt_passes
from report_decode_runs import digest, distribution, read_json

LIMIT = 32


def slot_plans(threshold="last"):
    manifest = read_json(MANIFEST)
    groups = [Layout(**group) for group in manifest["q2_layouts"]]
    source = manifest["predicted_allocations"]["q2_equal_budget_optimized"]
    pinned = set(BLOCKS) - set(source["host_expert_layers"])
    before = source
    slots = {"first": max, "last": min}[threshold]
    for mib in range(source["cache_mib"] + 1, int(source["host_expert_mib"]) + 2):
        after = placement(groups, pinned, mib)
        if slots(before["cache_slots"]) < EXPERTS <= slots(after["cache_slots"]):
            return {"below": before, "at": after}
        before = after
    raise ValueError("No cache size fits one complete expert layer per layout")


def checked_rows(cases, rows):
    ordered_replies(cases, rows)
    result = {}
    for row in rows:
        stats = row["server"]
        if stats["cache_n"] != row["prefix_tokens"] or stats["predicted_n"] > 56:
            raise ValueError(f"Incomplete retained prompt or unexpected token budget for {row['id']}")
        result[row["id"]] = {
            "prompt_sha256": row["prompt_sha256"],
            "cache_n": stats["cache_n"],
            "prompt_n": stats["prompt_n"],
            "reply_sha256": digest(row["text"]),
            "first_phrase_s": round(row["first_phrase_s"], 6),
        }
    return result


def select(source, subset):
    summary = read_json(source / "summary.json")
    if summary["comparison"] != "q2-residency" or set(summary["cache"].values()) != {"append"}:
        raise ValueError("Expected a full streamed versus resident Q2 append comparison")
    cases, _ = frozen_inputs(source / "controls.json")
    results = {}
    for arm, name in (("loop", "streamed"), ("optimized", "resident")):
        folders = [source / stage for stage in summary["allocations"] if stage.startswith(f"controls-{arm}")]
        results[name] = checked_rows(cases, control_rows(folders))
    ordered = sorted(results["resident"], key=lambda k: (results["resident"][k]["prompt_n"], k))
    n_short = sum(results["resident"][key]["prompt_n"] <= LIMIT for key in ordered)
    if not n_short or n_short * 2 > len(ordered):
        raise ValueError("No two balanced strata around the batch threshold")
    keys = ordered if subset == "all" else ordered[: 2 * n_short]
    return [case for case in cases if case.example_id in keys], results


def validate_run(options, cases, plan):
    folder = options.out
    settings = read_json(folder / "settings.json")
    if (
        settings["command"] != benchmark_command(options, append_prefill=True)
        or settings["lora_scale"] != 1
        or settings["temperature"] != 0
        or settings["max_tokens"] != 56
    ):
        raise ValueError("Decode settings changed")
    log = (folder / "server.log").read_text()
    observation = verify_server(log, plan)
    slots = [int(n) for n in re.findall(r"layers, \w+:\s+(\d+) slots", log)]
    if slots != plan["cache_slots"]:
        raise ValueError(f"Unexpected cache layout {slots}")
    passes = prompt_passes(log.splitlines())
    rows = read_rows(folder / "rows.jsonl")
    for row in rows:
        if matching_pass(row, passes)["passes"] != 1:
            raise ValueError(f"Multiple prompt passes for {row['id']}")
    memory = read_json(folder / "memory.json")
    observation.update(
        cache_slots=slots,
        min_free_pct=min(row["free_pct"] for row in memory),
        max_pressure=max(row["pressure"] for row in memory),
        max_swap_growth_mib=max(row["swap_mib"] for row in memory) - memory[0]["swap_mib"],
        first_phrase_s=distribution([row["first_phrase_s"] for row in rows]),
    )
    return checked_rows(cases, rows), observation


def compare(cases, results):
    rows, totals = [], {}
    for case in cases:
        key = case.example_id
        replies = {name: run[key]["reply_sha256"] for name, run in results.items()}
        row = {"id": key, "replies": replies}
        for field in ("prompt_sha256", "prompt_n", "cache_n"):
            values = {run[key][field] for run in results.values()}
            if len(values) != 1:
                raise ValueError(f"{field} mismatch for {key}")
            row[field] = values.pop()
        rows.append(row)
    for lo, hi, group in (
        (0, (EXPERTS - 1) // EXPERTS_USED, "up_to_15"),
        ((EXPERTS - 1) // EXPERTS_USED, LIMIT, "16_to_32"),
        (LIMIT, 1024, "over_32"),
    ):
        sample = [r["replies"] for r in rows if lo < r["prompt_n"] <= hi]
        totals[group] = {
            "n": len(sample),
            "exact": {
                f"{a}_vs_{b}": sum(r[a] == r[b] for r in sample)
                for i, a in enumerate(results)
                for b in list(results)[i + 1 :]
            },
        }
    return rows, totals


def main():
    parser = argparse.ArgumentParser(description="Vary only the Q2 cache budget across the 128-slot threshold.")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18827)
    parser.add_argument("--subset", choices=("boundary", "all"), default="boundary")
    parser.add_argument("--threshold", choices=("first", "last"), default="last")
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    cases, results = select(args.source, args.subset)
    plans = slot_plans(args.threshold)
    if args.inspect:
        counts = Counter(results["resident"][c.example_id]["prompt_n"] for c in cases)
        print(json.dumps({"plans": plans, "suffix_counts": counts}, indent=2))
        return
    controls = args.out / "controls.json"
    if not args.audit:
        args.out.mkdir(parents=True, exist_ok=False)
        save_cases(cases, controls)
    report = {
        "source": f"https://github.com/ggml-org/llama.cpp/blob/{RELEASE}/src/llama-moe-cache.cpp#L2303",
        "subset": args.subset,
        "plans": plans,
        "runs": {},
    }
    for name, plan in plans.items():
        options = arm_options(args.out / name, plan, Q2, args.port, controls=controls)
        if not args.audit:
            run_benchmark(options)
        results[name], report["runs"][name] = validate_run(options, cases, plan)
    report["rows"], report["comparisons"] = compare(cases, results)
    if args.audit:
        if read_json(args.out / "summary.json") != report:
            raise ValueError("Diagnostic results changed")
    else:
        (args.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["comparisons"]))


if __name__ == "__main__":
    main()
