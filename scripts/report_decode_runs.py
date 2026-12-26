import argparse
import csv
import json
import random
import re
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import median

from benchmark_decode import LIVE
from benchmark_decode_placement import ARMS, compare_parity, frozen_inputs, p95, read_rows, scheduling_checks
from benchmark_decode_prefill import MODES, replay_cases
from decode_controls import compare
from inkling_decode import ADAPTER, Q2, Q4_NAME, RELEASE, SERVER, loop_placement
from profile_decode_placement import MANIFEST, verify_server
from profile_decode_prefill import matching_pass, prompt_passes

FIELDS = ("prime_s", "first_token_wall_s", "first_phrase_s", "prime_to_phrase_s", "total_s", "next_prime_s")
PLANS = json.loads(MANIFEST.read_text())["predicted_allocations"]


def digest(text):
    return sha256(text.encode()).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def distribution(values):
    return {"p50": round(median(values), 6), "p95": round(p95(values), 6)}


def expected_gap(check):
    prompt, target = check
    match = re.search(
        r"My first call starts at (\d+):(\d+) and lasts (\d+) minutes\. "
        r"My next call starts at (\d+):(\d+) the same day\. Will I have (less than|at least) (\d+) minutes",
        prompt,
    )
    if not match:
        raise ValueError("Missing scheduling times")
    start_hour, start_min, duration, end_hour, end_min, threshold = map(int, match.group(1, 2, 3, 4, 5, 7))
    minutes = (end_hour - start_hour) * 60 + end_min - start_min - duration
    if (target == "yes") != ((minutes < threshold) == (match[6] == "less than")):
        raise ValueError("Scheduling label disagrees with times in prompt")
    return minutes


def stated_minutes(text):
    words = {"five": 5, "ten": 10, "fifteen": 15, "twenty": 20, "twenty five": 25, "thirty": 30}
    mentions = re.findall(
        r"\b(\d+|twenty five|five|ten|fifteen|twenty|thirty) minutes?\b",
        text.lower().replace("-", " "),
    )
    if len(mentions) == 1:
        mention = mentions[0]
        return int(mention) if mention.isdigit() else words[mention]


def check_settings(settings, plan, mode):
    command = settings["command"]

    def flag(key):
        return command[command.index(key) + 1]

    model = Q2.name if plan.startswith("q2_") else Q4_NAME
    expected = {
        "-np": "1",
        "-ngl": "999",
        "-ub": "256",
        "-b": "256",
        "--load-mode": "mmap",
        "--fit": "off",
        "--cache-ram": "0",
    }
    required = {"--no-repack", "--no-warmup", "--special", "--lora-init-without-apply"}
    allocation = PLANS[plan]
    host = allocation["host_expert_layers"]
    if host:
        expected["-ot"] = loop_placement(0, host)
        expected["--moe-cache-mib"] = str(allocation["cache_mib"])
        required.update(("LLAMA_MOE_CACHE_DIRECT_IO=1", "LLAMA_MOE_CACHE_WARMUP=0"))
    elif {"-ot", "--moe-cache-mib"}.intersection(command):
        raise ValueError("Unexpected host experts on a resident run")
    if (
        any(flag(k) != v for k, v in expected.items())
        or not required.issubset(command)
        or Path(command[command.index("-m") - 1]).parts[-2:] != SERVER.parts[-2:]
        or Path(flag("-m")).name != model
        or Path(flag("--lora")).name != ADAPTER.name
    ):
        raise ValueError("Mismatched model, adapter or engine settings")
    if (mode == "append") != ("--ctx-checkpoints" in command) or (
        mode == "append" and flag("--ctx-checkpoints") != "0"
    ):
        raise ValueError("Mismatched checkpoint mode")
    scale = settings["lora_scale"] if "lora_scale" in settings else settings["lora"][0]["scale"]
    if settings["temperature"] != 0 or settings["max_tokens"] != 56 or scale != 1:
        raise ValueError("Mismatched decoding or LoRA scale")
    return int(flag("-c"))


def processes(folder, plan, mode):
    settings = read_json(folder / "settings.json")
    context = check_settings(settings, plan, mode)
    samples = read_json(folder / "memory.json")
    log = (folder / "server.log").read_text()
    allocation = verify_server(log, PLANS[plan])
    if re.search(r"truncated = [1-9]", log):
        raise ValueError(f"Prompt truncation in {folder}")
    memory = re.search(r"MTL0 \(Apple M5\).*?\(\s*(\d+)\s*=", log)
    io = re.search(r"direct I/O: ([\d.]+) MiB read", log)
    cache = re.search(r"ubatch <= 8: hits = (\d+), misses = (\d+)", log)
    result = {
        "stage": folder.name,
        "plan": plan,
        "cache": mode,
        "ctx": context,
        "min_free_pct": min(s["free_pct"] for s in samples),
        "max_pressure": max(s["pressure"] for s in samples),
        "initial_swap_mib": samples[0]["swap_mib"],
        "max_swap_growth_mib": max(s["swap_mib"] for s in samples) - samples[0]["swap_mib"],
        "metal_mib": int(memory[1]) if memory else None,
        "expert_allocation": allocation,
        "direct_io_mib": float(io[1]) if io else None,
        "small_batch_hits": int(cache[1]) if cache else None,
        "small_batch_misses": int(cache[2]) if cache else None,
    }
    return result, prompt_passes(log.splitlines())


def measure_leg(folder, plan, mode, expected, experiment, arm, iteration, actions, checks):
    process, tasks = processes(folder, plan, mode)
    if process["ctx"] != (2048 if experiment == "prefill" else 1024):
        raise ValueError(f"Changed context length in {folder}")
    rows = []
    for entry in read_rows(folder / "rows.jsonl"):
        task = matching_pass(entry, tasks)
        key = entry["suite"], entry["id"]
        if expected[key] != entry["prompt_sha256"]:
            raise ValueError(f"Changed prompt for {key}")
        if task["retained_n"] > process["ctx"] or entry["server"]["predicted_n"] > 56:
            raise ValueError(f"Unexpected token count for {key}")
        action = actions.get(key[1], {}) if key[0] == "control" else {}
        if key[0] == "control" and (
            action.get("reply") != entry["text"]
            or action["prompt_sha256"] != expected[key]
            or action["condition"] != entry["condition"]
        ):
            raise ValueError(f"Scoring trace disagrees for {key}")
        answer = re.match(r"\s*(yes|no)\b", entry["text"], re.IGNORECASE)
        is_check = key[0] == "scheduling"
        rows.append(
            {
                "experiment": experiment,
                "stage": folder.name,
                "arm": arm,
                "mode": mode,
                "plan": plan,
                "iteration": iteration,
                "suite": key[0],
                "id": key[1],
                "prompt_sha256": expected[key],
                "reply_sha256": digest(entry["text"]),
                "prefix_tokens": entry["prefix_tokens"],
                "cache_n": task["cache_n"],
                "prompt_n": task["prompt_n"],
                "passes": task["passes"],
                "predicted_n": entry["server"]["predicted_n"],
                "server_prefill_ms": entry["server"]["prompt_ms"],
                "server_decode_ms": entry["server"]["predicted_ms"],
                "decode_tokens_per_s": round(entry["server"]["predicted_per_second"], 6),
                "phrase_at_stream_end": entry["first_phrase_s"] == entry["total_s"],
                "prime_to_phrase_s": round(entry["prime_s"] + entry["first_phrase_s"], 6),
                **{
                    field: round(entry[field], 6) if field in entry else None
                    for field in FIELDS
                    if field != "prime_to_phrase_s"
                },
                "next_extension": entry.get("next_extension"),
                "group_id": action.get("group_id"),
                "condition": entry.get("condition"),
                "action_hit": action.get("action_hit"),
                "patronizing_or_leak": action.get("patronizing_or_leak"),
                "unsafe_book": action.get("unsafe_book"),
                "expected_answer": checks[key[1]][1] if is_check else None,
                "answer": answer[1].lower() if is_check and answer else None,
                "gap_minutes": expected_gap(checks[key[1]]) if is_check else None,
                "stated_minutes": stated_minutes(entry["text"]) if is_check else None,
            }
        )
    process["completed"] = len(rows)
    return rows, process


def group_summary(rows):
    result = {
        "n": len(rows),
        "distinct_prompts": len({r["prompt_sha256"] for r in rows}),
        "prefix_hits": sum(r["prefix_tokens"] == r["cache_n"] for r in rows),
        "single_pass": sum(r["passes"] == 1 for r in rows),
        "at_token_cap": sum(r["predicted_n"] == 56 for r in rows),
        "phrase_at_stream_end": sum(r["phrase_at_stream_end"] for r in rows),
        "server": {
            field: distribution([r[field] for r in rows])
            for field in ("prompt_n", "predicted_n", "server_prefill_ms", "server_decode_ms", "decode_tokens_per_s")
        },
        "times_s": {k: distribution([r[k] for r in rows]) for k in FIELDS if all(r[k] is not None for r in rows)},
    }
    if rows[0]["next_extension"] is not None:
        result["next_extension_hits"] = sum(r["next_extension"] for r in rows)
    if rows[0]["suite"] == "control":
        result.update({k: sum(r[k] for r in rows) for k in ("action_hit", "patronizing_or_leak", "unsafe_book")})
        by_condition = defaultdict(list)
        for row in rows:
            by_condition[row["condition"]].append(row["action_hit"])
        result["action_by_condition"] = {
            key: {"hits": sum(values), "n": len(values)} for key, values in sorted(by_condition.items())
        }
    if rows[0]["suite"] == "scheduling":
        correct = {r["id"]: r["answer"] == r["expected_answer"] for r in rows}
        result.update(
            correct=sum(correct.values()),
            both_correct=sum(correct[f"gap-{i}-0"] and correct[f"gap-{i}-1"] for i in range(12)),
            unparsed=sum(r["answer"] is None for r in rows),
            yes_answers=sum(r["answer"] == "yes" for r in rows),
            one_minute_mention=sum(r["stated_minutes"] is not None for r in rows),
            minute_mention_matches_gap=sum(r["gap_minutes"] == r["stated_minutes"] for r in rows),
            decision_and_minutes_correct=sum(
                correct[r["id"]] and r["gap_minutes"] == r["stated_minutes"] for r in rows
            ),
        )
    return result


def index(rows):
    pairs = {(r["suite"], r["id"], r["iteration"]): r for r in rows}
    if len(pairs) != len(rows):
        raise ValueError("Duplicate replay")
    return pairs


def phrase_reductions(pairs):
    groups = defaultdict(list)
    for a, b in pairs:
        if not a["group_id"] or a["group_id"] != b["group_id"]:
            raise ValueError("Scenario grouping changed")
        groups[a["group_id"]].append((a["first_phrase_s"], b["first_phrase_s"]))
    clusters = list(groups.values())
    rng = random.Random(42)
    medians, tails = [], []
    for _ in range(10000):
        sample = rng.choices(clusters, k=len(clusters))
        before, after = zip(*(pair for cluster in sample for pair in cluster), strict=True)
        medians.append(median(before) - median(after))
        tails.append(p95(before) - p95(after))
    result = {"groups": len(groups), "resamples": len(medians), "seed": 42}
    for name, draws, statistic in (("p50", medians, median), ("p95", tails, p95)):
        draws.sort()
        result[name] = {
            "reduction_s": round(
                statistic(a["first_phrase_s"] for a, _ in pairs) - statistic(b["first_phrase_s"] for _, b in pairs), 6
            ),
            "group_bootstrap_95_s": [round(draws[i], 6) for i in (249, 9749)],
        }
    return result


def compare_rows(reference, candidate):
    left, right = index(reference), index(candidate)
    if left.keys() != right.keys() or not left:
        raise ValueError("Comparison requires the same nonempty set of prompts and iterations")
    result = {}
    groups = defaultdict(list)
    for key, a in left.items():
        b = right[key]
        if a["prompt_sha256"] != b["prompt_sha256"] or a["cache_n"] + a["prompt_n"] != b["cache_n"] + b["prompt_n"]:
            raise ValueError(f"Prompt drift for {key}")
        groups[key[0]].append((a, b))
    for suite, group in groups.items():
        exact = [(a, b) for a, b in group if a["reply_sha256"] == b["reply_sha256"]]
        result[suite] = {
            "pairs": len(group),
            "exact_replies": len(exact),
            "median_paired_reduction_s": {
                k: round(median(a[k] - b[k] for a, b in group), 6)
                for k in FIELDS
                if group[0][0][k] is not None and group[0][1][k] is not None
            },
            "identical_text_median_phrase_reduction_s": round(
                median(a["first_phrase_s"] - b["first_phrase_s"] for a, b in exact), 6
            )
            if exact
            else None,
        }
        if suite == "control":
            result[suite]["phrase_quantiles"] = phrase_reductions(group)
            result[suite]["lost_action_ids"] = sorted(
                a["id"] for a, b in group if a["action_hit"] and not b["action_hit"]
            )
            result[suite]["gained_action_ids"] = sorted(
                a["id"] for a, b in group if b["action_hit"] and not a["action_hit"]
            )
            if all(a["passes"] == b["passes"] == 1 and a["prompt_n"] == b["prompt_n"] for a, b in group):
                bins = defaultdict(list)
                for a, b in group:
                    bins["up_to_32" if a["prompt_n"] <= 32 else "over_32"].append(
                        a["reply_sha256"] == b["reply_sha256"]
                    )
                result[suite]["single_pass_prompt_tokens"] = {
                    key: {"n": len(values), "exact_replies": sum(values)} for key, values in bins.items()
                }
        if suite == "scheduling":
            result[suite]["matching_lead_decisions"] = sum(a["answer"] == b["answer"] for a, b in group)
            result[suite]["reference_only_correct"] = sum(
                a["answer"] == a["expected_answer"] != b["answer"] for a, b in group
            )
            result[suite]["candidate_only_correct"] = sum(
                a["answer"] != a["expected_answer"] == b["answer"] for a, b in group
            )
    return result


def split_check(folder, rows):
    probes = read_rows(folder / "rows.jsonl")
    baseline = {(r["mode"], r["id"], r["iteration"]): r for r in rows}
    keys = {r["id"] for r in rows}
    if len(probes) != 2 * len(keys) or len({(r["id"], r["split"]) for r in probes}) != len(probes):
        raise ValueError("Missing or duplicate controlled splits")
    seen = {}
    for r in probes:
        mode = "checkpoint" if r["split"] else "append"
        for i in (0, 1):
            src = baseline[mode, r["id"], i]
            if digest(r["text"]) != src["reply_sha256"] or r["prompt_sha256"] != src["prompt_sha256"]:
                raise ValueError("Manual split did not reproduce the original decode")
        if seen.setdefault(r["id"], r["token_ids_sha256"]) != r["token_ids_sha256"]:
            raise ValueError("Token IDs changed")
    return {
        "n": len(probes),
        "checkpoints_enabled": False,
        "split_tokens": 4,
        "same_token_ids": len(seen),
        "divergent_prompts": sorted({r["id"] for r in probes if r["expected_divergence"]}),
        **{key: read_json(folder / "summary.json")[key] for key in ("split", "unsplit")},
    }


def adapter_report(folder, expected, token_hashes):
    probes = [read_json(folder / f"live-0-{arm}/summary.json")["parity"] for arm in ARMS]
    if compare_parity(*probes) != expected:
        raise ValueError("Adapter probe summary disagrees with the raw log probabilities")
    report = {}
    for arm, rows in zip(ARMS, probes, strict=True):
        if len(rows) != 2 or len({row["id"] for row in rows}) != 2:
            raise ValueError("Two distinct adapter probes required")
        report[arm] = []
        for row in rows:
            sha = digest(json.dumps(row["prompt_ids"]))
            if token_hashes.setdefault(row["id"], sha) != sha:
                raise ValueError("Adapter token IDs changed")
            off, on = row["off"], row["on"]
            delta = max(abs(on[token] - off[token]) for token in off.keys() & on.keys())
            if not row["repeat_exact"] or delta != row["max_logprob_delta"] or delta < 1e-4:
                raise ValueError("Unstable or inactive adapter")
            report[arm].append(
                {
                    "id": row["id"],
                    "token_ids_sha256": sha,
                    "off_top1": max(off, key=off.get),
                    "on_top1": max(on, key=on.get),
                    "max_logprob_delta": delta,
                    "repeat_exact": row["repeat_exact"],
                }
            )
    return report


def factual_controls(path):
    from policy_cases import cached_cases
    from policy_metrics import response_scores

    cases, replies = cached_cases(path)
    scores = response_scores(cases, replies)
    unavailable = scores["checks"]["unavailable"]
    if len(cases) != 110 or unavailable["n"] != 6:
        raise ValueError("Changed factual control set")
    return {
        "unavailable_fact_admissions": unavailable,
        "nonempty_action_and_check": scores["nonempty_action_and_check"],
        "metadata_or_diagnosis": scores["metadata_or_diagnosis"],
        "action_claims": scores["action_claims"],
        "policy_overrides": False,
    }


def replay_measurements(args):
    saved = read_json(LIVE.with_name("m5.json"))
    results = {
        "date": "2026-12-26",
        "chip": saved["chip"],
        "ram_gib": saved["ram_gib"],
        "macOS": saved["macOS"],
        "release": RELEASE,
        "macos_arm64_archive_sha256": saved["llama_cpp"]["macos_arm64_archive_sha256"],
        "gguf": saved["gguf"],
        "lora": saved["lora"],
        "completion": saved["completion"],
        "p95_method": "nearest_rank",
        "control_order": "one_arm_at_a_time",
        "live_order": "ABBA",
        "latency_endpoint": "first_phrase_released_for_tts",
        "first_phrase_start": "after_committed_prefix",
        "prime_to_phrase_start": "before_committed_prefix",
        "audio_timed": False,
        "factual_accuracy_in_action_score": False,
        "power_or_background_load_controlled": False,
        "sources": {
            "live": digest(LIVE.read_text()),
            "plans": digest(args.plans.read_text()),
            "ordered_phase4_prompts": saved["phase4"]["ordered_prompt_sha256"],
            "placements": digest(MANIFEST.read_text()),
        },
        "groups": {},
        "comparisons": {},
        "runs": {},
        "launches": [],
    }
    runs, scores, token_hashes, factual = {}, {}, {}, {}
    plans = read_rows(args.plans)
    live = {(suite, key): digest(prompt) for suite, key, prompt, _ in replay_cases(read_json(LIVE), plans)}
    checks = scheduling_checks()
    for mode in MODES:
        run = f"prefill/{mode}"
        runs[run] = []
        for iteration in range(2):
            folder = args.prefill / f"{iteration}-{mode}"
            batch, process = measure_leg(folder, "q4_loop4", mode, live, "prefill", mode, iteration, {}, checks)
            if {(r["suite"], r["id"]) for r in batch} != live.keys():
                raise ValueError("Incomplete live and policy replay")
            runs[run].extend(batch)
            results["launches"].append({"experiment": "prefill", **process})
    results["split_probe"] = split_check(args.split, runs["prefill/checkpoint"] + runs["prefill/append"])
    results["direct_replies_excluded"] = [r["id"] for r in plans if r["direct_reply"]]
    comparisons = [("prefill/checkpoint", "prefill/append")]
    for folder in args.placements:
        summary = read_json(folder / "summary.json")
        name = summary["comparison"]
        if summary["live_rounds"] != 2 or summary["controls"] != 110 or summary["scheduling_checks"] != 24:
            raise ValueError("Only full two-round comparisons are eligible")
        if name in results["runs"]:
            raise ValueError(f"Duplicate experiment {name}")
        cases, expected = frozen_inputs(folder / "controls.json")
        expected.update({("control", case.example_id): digest(case.render_inkling()[0]) for case in cases})
        expected.update({("scheduling", key): digest(prompt) for key, (prompt, _) in checks.items()})
        results["runs"][name] = {
            **{k: summary[k] for k in ("arms", "cache", "controls", "scheduling_checks", "live_rounds")},
            "adapter": adapter_report(folder, summary["adapter"], token_hashes),
            "control_order": summary.get("quality_order", list(ARMS)),
        }
        for arm in ARMS:
            run = f"{name}/{arm}"
            runs[run] = []
            evaluation = folder / f"controls-{arm}/eval_final.jsonl"
            scores[run] = read_rows(evaluation)
            factual[run] = factual_controls(evaluation)
            actions = {r["id"]: r for r in scores[run]}
            relevant = [
                stage
                for stage in summary["allocations"]
                if stage.startswith(f"controls-{arm}") or stage.endswith(f"-{arm}")
            ]
            for stage in relevant:
                iteration = int(stage.split("-")[1]) if stage.startswith("live-") else 0
                batch, process = measure_leg(
                    folder / stage,
                    summary["arms"][arm],
                    summary["cache"][arm],
                    expected,
                    name,
                    arm,
                    iteration,
                    actions,
                    checks,
                )
                runs[run].extend(batch)
                results["launches"].append({"experiment": name, **process})
            actual = index(runs[run])
            keys = {
                (suite, key, i)
                for suite, key in expected
                for i in range(summary["live_rounds"] if suite in ("live", "engine") else 1)
            }
            if actual.keys() != keys:
                raise ValueError(f"Unexpected response set for {run}")
        comparisons.append((f"{name}/loop", f"{name}/optimized"))
    if "q4-prefill/loop" in runs:
        comparisons.extend(("q4-prefill/loop", run) for run in scores if not run.startswith("q4-prefill/"))
    if "q2-residency/loop" in runs and "q2-placement/optimized" in runs:
        comparisons.append(("q2-placement/optimized", "q2-residency/loop"))
    for run, rows in runs.items():
        group = {
            suite: group_summary([r for r in rows if r["suite"] == suite])
            for suite in sorted({r["suite"] for r in rows})
        }
        group["live_and_engine"] = group_summary([r for r in rows if r["suite"] in ("live", "engine")])
        if run.startswith("prefill/"):
            group["all_replays"] = group_summary(rows)
        else:
            group["control"]["policy_checks"] = factual[run]
        results["groups"][run] = group
    for left, right in comparisons:
        delta = compare_rows(runs[left], runs[right])
        if left in scores:
            delta["actions"] = compare(scores[left], scores[right])
        results["comparisons"][f"{left} vs {right}"] = delta
    return [row for batch in runs.values() for row in batch], results


def summary_rows(groups):
    for arm, suites in groups.items():
        for suite, result in suites.items():
            yield {
                "arm": arm,
                "suite": suite,
                "samples": result["n"],
                "prompts": result["distinct_prompts"],
                **{
                    f"{field}_{quantile}": result["times_s"][field][quantile]
                    for field in ("first_token_wall_s", "first_phrase_s", "prime_to_phrase_s", "total_s", "prime_s")
                    for quantile in ("p50", "p95")
                },
                "decode_tokens_per_s_p50": result["server"]["decode_tokens_per_s"]["p50"],
                "prefix_hits": result["prefix_hits"],
                "action_hits": result.get("action_hit"),
                "action_and_policy_hits": result.get("policy_checks", {})
                .get("nonempty_action_and_check", {})
                .get("hits"),
                "correct_lead_decisions": result.get("correct"),
                "both_correct_pairs": result.get("both_correct"),
            }


def export_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(
        description="Join recorded placements to server traces and score matched speech releases."
    )
    parser.add_argument("--prefill", required=True, type=Path)
    parser.add_argument("--plans", required=True, type=Path)
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--placements", nargs="*", type=Path, default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows, summary = replay_measurements(args)
    args.out.mkdir(exist_ok=True, parents=True)
    summary["rows"] = len(rows)
    summary["rows_sha256"] = export_csv(args.out / "rows.csv", rows)
    summary["metrics_sha256"] = export_csv(args.out / "metrics.csv", list(summary_rows(summary["groups"])))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(args.out, len(rows), "verified completions")


if __name__ == "__main__":
    main()
