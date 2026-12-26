import argparse
import json
import re
from collections import Counter
from hashlib import sha256
from math import ceil
from pathlib import Path
from statistics import median

from benchmark_decode import LIVE, SYSTEM, argument_parser, benchmark_command, engine_prompt, live_cases, run_benchmark
from decode_controls import compare, save_cases, score, select_cases
from decode_gguf import HEADERS, read_index
from inkling_decode import ADAPTER, ARTIFACTS, Q2, cached_model
from pilot_dataset import PilotExample
from profile_decode_placement import MANIFEST, verify_server

from inkling_duplex.llm import Turn, render_prompt

ARMS = ("loop", "optimized")
COMPARISONS = {
    "q4-prefill": ("q4_loop4", "q4_loop4"),
    "q2-placement": ("q2_equal_budget_loop", "q2_equal_budget_optimized"),
    "q4-placement": ("q4_loop8", "q4_equal_budget_optimized"),
    "q4-vs-q2": ("q4_loop4", "q2_equal_budget_optimized"),
}
TIMES = ("prime_s", "first_token_wall_s", "first_phrase_s", "prime_to_phrase_s", "total_s")


def scheduling_checks():
    def time_of_day(minutes):
        hour, minute = divmod(minutes, 60)
        return f"{hour:02}:{minute:02}"

    checks = {}
    for group in range(12):
        start = 60 * (8 + group % 8) + (0, 15, 35, 50)[group % 4]
        duration = (20, 35, 40, 55)[group // 3]
        gap = (10, 15, 20)[group % 3]
        shorter = group % 2 == 1
        for variant in range(2):
            offset = 5 if variant == (group // 2) % 2 else -5
            next_call = start + duration + gap + offset
            user = (
                f"My first call starts at {time_of_day(start)} and lasts {duration} minutes. "
                f"My next call starts at {time_of_day(next_call)} the same day. "
                f"Will I have {'less than' if shorter else 'at least'} {gap} minutes between calls? "
                "Start your answer with yes or no."
            )
            answer = "yes" if (offset < 0) == shorter else "no"
            checks[f"gap-{group}-{variant}"] = (render_prompt(SYSTEM, [Turn("user", user)]), answer)
    return checks


def scheduling_scores(checks, rows):
    answers = {}
    for r in rows:
        if r["suite"] == "scheduling":
            match = re.match(r"\s*(yes|no)\b", r["text"], re.IGNORECASE)
            answers[r["id"]] = match[1].lower() if match else None
    if answers.keys() != checks.keys():
        raise ValueError("Missing scheduling answers")
    correct = {key: answers[key] == target for key, (_, target) in checks.items()}
    groups = {key.rsplit("-", 1)[0] for key in checks}
    return {
        "n": len(checks),
        "correct": sum(correct.values()),
        "unparsed": sum(value is None for value in answers.values()),
        "groups": len(groups),
        "both_correct": sum(correct[f"{g}-0"] and correct[f"{g}-1"] for g in groups),
        "answers": answers,
    }


def frozen_inputs(path):
    saved = json.loads(LIVE.with_name("m5.json").read_text())
    report = json.loads(LIVE.read_text())
    prompts = {("live", r["id"]): sha256(r["prompt"].encode()).hexdigest() for r in live_cases(report)}
    if prompts != {("live", r["id"]): r["prompt_sha256"] for r in saved["live_cases"]}:
        raise ValueError("Live replay prompts changed")
    prompts["engine", "duplex_engine"] = sha256(engine_prompt(report).encode()).hexdigest()
    if prompts["engine", "duplex_engine"] != saved["engine_prompt_sha256"]:
        raise ValueError("Engine replay prompt changed")
    cases = [PilotExample(**row) for row in json.loads(path.read_text())]
    texts = [case.render_inkling()[0] for case in cases]
    if sha256(json.dumps(texts).encode()).hexdigest() != saved["phase4"]["ordered_prompt_sha256"]:
        raise ValueError("Expected all 110 frozen Phase 4 control prompts in order")
    return cases, prompts


def arm_options(directory, plan, model, port, *, cache="append", controls=None, parity=False):
    options = [
        "--out",
        str(directory),
        "--base-gguf",
        str(model),
        "--ctx",
        "1024",
        "--port",
        str(port),
        "--cache",
        cache,
        "--cache-mib",
        str(plan["cache_mib"]),
        "--host-expert-layers",
        *map(str, plan["host_expert_layers"]),
        "--rounds",
        "0" if controls else "1",
    ]
    options.extend(["--controls", str(controls)] if controls else ["--engine-prompt"])
    if parity:
        options.append("--parity")
    return argument_parser().parse_args(options)


def read_rows(path):
    return list(map(json.loads, path.read_text().splitlines()))


def p95(values):
    ordered = sorted(values)
    return ordered[ceil(0.95 * len(ordered)) - 1]


def pair_timings(before, after, prompts):
    if not prompts:
        raise ValueError("No expected prompts")
    arms = []
    for rows in (before, after):
        if Counter((r["suite"], r["id"]) for r in rows) != Counter(prompts.keys()):
            raise ValueError("Missing, extra or duplicate prompt")
        arm = {}
        for row in rows:
            key = row["suite"], row["id"]
            if row["prompt_sha256"] != prompts[key]:
                raise ValueError(f"Prompt changed for {key}")
            arm[key] = {**row, "prime_to_phrase_s": row["prime_s"] + row["first_phrase_s"]}
        arms.append(arm)
    result = []
    for key in prompts:
        a, b = (arm[key] for arm in arms)
        lengths = {r["server"]["cache_n"] + r["server"]["prompt_n"] for r in (a, b)}
        if a["prefix_tokens"] != b["prefix_tokens"] or len(lengths) != 1:
            raise ValueError(f"Tokenizer lengths changed for {key}")
        result.append((a, b))
    return result


def timing_summary(pairs):
    exact = [(a, b) for a, b in pairs if a["text"] == b["text"]]
    hits = [(a, b) for a, b in pairs if all(r["server"]["cache_n"] == r["prefix_tokens"] for r in (a, b))]
    result = {
        "pairs": len(pairs),
        "distinct_prompts": len({a["prompt_sha256"] for a, _ in pairs}),
        "exact_replies": len(exact),
        "both_prefix_hits": len(hits),
    }
    for label, subset in (("all", pairs), ("both_hits", hits), ("exact_replies", exact)):
        if subset:
            result[f"{label}_median_paired_reduction_s"] = {
                field: median(a[field] - b[field] for a, b in subset) for field in TIMES
            }
    for index, arm in enumerate(ARMS):
        rows = [pair[index] for pair in pairs]
        result[arm] = {
            "prefix_hits": sum(r["server"]["cache_n"] == r["prefix_tokens"] for r in rows),
            "median_s": {field: median(r[field] for r in rows) for field in TIMES},
            "p95_s": {field: p95(r[field] for r in rows) for field in TIMES},
            "median_decode_tokens": median(r["server"]["predicted_n"] for r in rows),
        }
    return result


def compare_parity(before, after):
    if not before or [r["prompt_ids"] for r in before] != [r["prompt_ids"] for r in after]:
        raise ValueError("LoRA parity probes differ")
    return [
        {
            "id": left["id"],
            "max_logprob_delta": [r["max_logprob_delta"] for r in (left, right)],
            "top1_match": {k: max(left[k], key=left[k].get) == max(right[k], key=right[k].get) for k in ("off", "on")},
        }
        for left, right in zip(before, after, strict=True)
    ]


def benchmark(args):
    selected = dict(zip(ARMS, COMPARISONS[args.comparison], strict=True))
    models = {arm: Q2 if name.startswith("q2_") else cached_model() for arm, name in selected.items()}
    for model in {ADAPTER, *models.values()}:
        read_index(model, HEADERS[model.name])
    cases, prompts = frozen_inputs(args.controls)
    cases = select_cases(cases, args.groups_per_pattern, set())
    controls = {("control", c.example_id): sha256(c.render_inkling()[0].encode()).hexdigest() for c in cases}
    checks = scheduling_checks()
    check_prompts = [(key, prompt) for key, (prompt, _) in checks.items()]
    quality_prompts = controls | {
        ("scheduling", key): sha256(prompt.encode()).hexdigest() for key, prompt in check_prompts
    }
    plans = json.loads(MANIFEST.read_text())["predicted_allocations"]
    plans = {arm: plans[name] for arm, name in selected.items()}
    cache = {"loop": "checkpoint" if args.comparison == "q4-prefill" else "append", "optimized": "append"}
    report = {
        "comparison": args.comparison,
        "cache": cache,
        "p95_method": "nearest_rank",
        "arms": selected,
        "controls": len(cases),
        "scheduling_checks": len(checks),
        "live_rounds": args.rounds,
        "plans": plans,
        "commands": {
            arm: benchmark_command(
                arm_options(args.out / arm, plan, models[arm], args.port, cache=cache[arm]),
                append_prefill=cache[arm] == "append",
            )
            for arm, plan in plans.items()
        },
    }
    if args.inspect:
        print(json.dumps(report, indent=2))
        return report
    args.out.mkdir(parents=True, exist_ok=False)
    selection = args.out / "controls.json"
    save_cases(cases, selection)
    (args.out / "scheduling.json").write_text(json.dumps(checks, indent=2) + "\n")
    measurements, probes, observations = [], {}, {}
    for turn in range(args.rounds + 1):
        quality = turn == args.rounds
        rows = {}
        for arm in ARMS if turn % 2 == 0 else reversed(ARMS):
            directory = args.out / (f"controls-{arm}" if quality else f"live-{turn}-{arm}")
            options = arm_options(
                directory,
                plans[arm],
                models[arm],
                args.port,
                cache=cache[arm],
                controls=selection if quality else None,
                parity=turn == 0,
            )
            run_benchmark(options, scheduling=check_prompts if quality else ())
            observations[directory.name] = verify_server((directory / "server.log").read_text(), plans[arm])
            if turn == 0:
                probes[arm] = json.loads((directory / "summary.json").read_text())["parity"]
            rows[arm] = read_rows(directory / "rows.jsonl")
        measurements.extend(pair_timings(rows["loop"], rows["optimized"], quality_prompts if quality else prompts))
        if quality:
            report["scheduling"] = {arm: scheduling_scores(checks, rows[arm]) for arm in ARMS}
        if turn == 0:
            report["adapter"] = compare_parity(probes["loop"], probes["optimized"])
        report["allocations"] = observations
        report["timing"] = {
            suite: timing_summary([pair for pair in measurements if pair[0]["suite"] == suite])
            for suite in sorted({a["suite"] for a, _ in measurements})
        }
        (args.out / "timing.json").write_text(json.dumps(report, indent=2) + "\n")
    scored = {}
    for arm in ARMS:
        folder = args.out / f"controls-{arm}"
        score(cases, [folder], folder)
        scored[arm] = read_rows(folder / "eval_final.jsonl")
    report["phase4"] = compare(scored["loop"], scored["optimized"])
    for prior in ("loop4", "q2joined"):
        path = ARTIFACTS / prior / "eval_final.jsonl"
        if path.is_file():
            frozen = [r for r in read_rows(path) if ("control", r["id"]) in controls]
            report[f"phase4_vs_{prior}"] = {arm: compare(frozen, scored[arm]) for arm in ARMS}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(
        description="Pair full-depth Inkling placements with the same adapter and controls."
    )
    parser.add_argument(
        "--comparison",
        choices=COMPARISONS,
        default="q2-placement",
        help="Compare Q4 committed prefixes, matched placement budgets, or Q4 loop4 vs optimized Q2.",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--controls", type=Path, default=ARTIFACTS / "phase4-rows.json")
    parser.add_argument(
        "--rounds", type=int, default=2, help="Alternating AB then BA with four live and one engine prompt."
    )
    parser.add_argument("--groups-per-pattern", type=int, help="Optional short run with intact control groups.")
    parser.add_argument("--port", type=int, default=18827)
    parser.add_argument(
        "--inspect", action="store_true", help="Check local headers, prompts and commands without inference."
    )
    args = parser.parse_args()
    if args.rounds < 1 or (args.groups_per_pattern is not None and args.groups_per_pattern < 1):
        parser.error("Counts must be positive.")
    benchmark(args)


if __name__ == "__main__":
    main()
