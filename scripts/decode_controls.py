import argparse
import json
import random
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from local_gpu import acquire_gpu
from pilot_dataset import PilotExample


def prepare(path):
    from phase4_emotion_dataset import build_phase4_datasets

    with acquire_gpu("preparing held-out Inkling prompts"):
        _, cases, _ = build_phase4_datasets(seed=42)
    save_cases(cases, path)


def save_cases(cases, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as output:
        json.dump([asdict(case) for case in cases], output, ensure_ascii=False)
    print(len(cases), path)


def control_rows(runs):
    return [
        row
        for run in runs
        for row in map(json.loads, (run / "rows.jsonl").read_text().splitlines())
        if row["suite"] == "control" and "predicted_n" in row.get("server", {})
    ]


def select_cases(cases, groups_per_pattern, completed):
    patterns = {}
    for case in cases:
        patterns.setdefault(case.group_id, []).append(case.condition)
    seen = Counter()
    keep = set()
    for group, conditions in patterns.items():
        pattern = tuple(sorted(conditions))
        seen[pattern] += 1
        if groups_per_pattern is None or seen[pattern] <= groups_per_pattern:
            keep.add(group)
    return [case for case in cases if case.group_id in keep and case.example_id not in completed]


def ordered_replies(cases, rows):
    ids = [case.example_id for case in cases]
    actual = [row["id"] for row in rows]
    if len(set(ids)) != len(ids) or Counter(actual) != Counter(ids):
        raise ValueError("Each control must have exactly one output")
    by_id = {row["id"]: row for row in rows}
    for case in cases:
        recorded = by_id[case.example_id].get("prompt_sha256")
        if recorded is not None and recorded != sha256(case.render_inkling()[0].encode()).hexdigest():
            raise ValueError(f"Prompt changed for control {case.example_id}")
    return [by_id[key]["text"] for key in ids]


def score(cases, runs, directory):
    from phase4_emotion_dataset import score_phase4_reply, summarize_phase4_eval

    replies = ordered_replies(cases, control_rows(runs))
    outputs = [
        {
            "id": case.example_id,
            "prompt_sha256": sha256(case.render_inkling()[0].encode()).hexdigest(),
            "group_id": case.group_id,
            "condition": case.condition,
            "prompt_family": case.prompt_family,
            "allowed_action": case.allowed_action,
            "cue_suffix": case.cue_suffix,
            "reply": reply,
            **score_phase4_reply(case, reply),
        }
        for case, reply in zip(cases, replies, strict=True)
    ]
    report = summarize_phase4_eval(cases, outputs)
    report["runs"] = [str(run) for run in runs]
    report["action_hits"] = sum(row["action_hit"] for row in outputs)
    report["factual_responses"] = [
        {"id": case.example_id, "reference": case.target_reply, "reply": reply}
        for case, reply in zip(cases, replies, strict=True)
        if case.condition == "factual_invariant"
    ]
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "eval_final.jsonl").write_text("".join(json.dumps(row) + "\n" for row in outputs))
    (directory / "controls.json").write_text(json.dumps(report, indent=2) + "\n")
    print(directory, report["action_hits"], "/", report["n_total"], report["by_condition_acc"])


def compare(reference, candidate):
    by_id = {row["id"]: row for row in candidate}
    if not reference or len(by_id) != len(candidate) or Counter(by_id.keys()) != Counter(r["id"] for r in reference):
        raise ValueError("Both runs need exactly one reply for each of the same prompts")
    groups = defaultdict(list)
    exact = 0
    for before in reference:
        after = by_id[before["id"]]
        for field in ("cue_suffix", "condition", "group_id", "prompt_family", "allowed_action"):
            if before[field] != after[field]:
                raise ValueError(f"{field} changed for {before['id']}")
        if "prompt_sha256" in before and "prompt_sha256" in after and before["prompt_sha256"] != after["prompt_sha256"]:
            raise ValueError(f"Prompt changed for {before['id']}")
        groups[before["group_id"]].append(int(after["action_hit"]) - int(before["action_hit"]))
        exact += before["reply"].strip() == after["reply"].strip()
    counts = [(sum(deltas), len(deltas)) for deltas in groups.values()]
    rng = random.Random(42)
    draws = []
    for _ in range(10_000):
        sample = rng.choices(counts, k=len(counts))
        draws.append(100 * sum(d for d, n in sample) / sum(n for d, n in sample))
    draws.sort()
    changes = Counter(delta for group in groups.values() for delta in group)
    return {
        "n": len(reference),
        "groups": len(groups),
        "reference_hits": sum(row["action_hit"] for row in reference),
        "candidate_hits": sum(row["action_hit"] for row in candidate),
        "reference_only_hits": changes[-1],
        "candidate_only_hits": changes[1],
        "exact_text": exact,
        "change_pp": round(100 * (changes[1] - changes[-1]) / len(reference), 3),
        "group_bootstrap_95_pp": [round(draws[i], 3) for i in (249, 9749)],
    }


def verify_tokens(cases, port):
    from benchmark_decode import LIVE, live_cases
    from pilot_dataset import build_heldout_eval_rows, make_inkling2_renderer, render_inkling2_prompt_tokens

    from inkling_duplex.llm import Inkling, TinkerInkling

    renderer = make_inkling2_renderer()
    offline = TinkerInkling(tokenizer=renderer.tokenizer)
    expected = {}
    for case in [*cases, *build_heldout_eval_rows()]:
        prompt, _ = case.render_inkling()
        tokens = render_inkling2_prompt_tokens(renderer, case)
        if tokens != offline.tokenize(prompt):
            raise ValueError(f"Official renderer mismatch for {case.example_id}")
        expected[case.example_id] = (prompt, tokens)
    for row in live_cases(json.loads(LIVE.read_text())):
        expected[row["id"]] = (row["prompt"], offline.tokenize(row["prompt"]))
    llm = Inkling(f"http://127.0.0.1:{port}")
    with llm.client:
        for key, (prompt, tokens) in expected.items():
            if tokens != llm.tokenize(prompt):
                raise ValueError(f"Server tokenizer mismatch for {key}")
    print(f"Matched all token IDs on {len(expected)} prompts")


def main():
    parser = argparse.ArgumentParser(description="Rebuild or score the frozen Phase 4 spoken-response controls.")
    commands = parser.add_subparsers(required=True, dest="action")
    commands.add_parser("prepare").add_argument("prompts", type=Path)
    tokens = commands.add_parser("verify-tokens", help="Check the local server against the offline Inkling renderer.")
    tokens.add_argument("prompts", type=Path)
    tokens.add_argument("--port", type=int, default=8091)
    subset = commands.add_parser("subset")
    subset.add_argument("prompts", type=Path)
    subset.add_argument("output", type=Path)
    subset.add_argument("--groups-per-pattern", type=int, help="First N complete groups per combination of conditions.")
    subset.add_argument("--exclude-runs", type=Path, nargs="+", default=[], help="Skip previously measured prompt IDs.")
    scoring = commands.add_parser("score")
    scoring.add_argument("prompts", type=Path)
    scoring.add_argument("runs", type=Path, nargs="+")
    scoring.add_argument("--combine-to", type=Path, help="Score disjoint parts of one run together.")
    paired = commands.add_parser("compare", help="Paired action hit deltas with a scenario-group bootstrap.")
    paired.add_argument("reference", type=Path)
    paired.add_argument("candidate", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.prompts)
    elif args.action == "compare":
        results = [
            list(map(json.loads, (run / "eval_final.jsonl").read_text().splitlines()))
            for run in (args.reference, args.candidate)
        ]
        print(json.dumps(compare(*results), indent=2))
    else:
        cases = [PilotExample(**case) for case in json.loads(args.prompts.read_text())]
        if args.action == "verify-tokens":
            verify_tokens(cases, args.port)
        elif args.action == "subset":
            completed = {r["id"] for r in control_rows(args.exclude_runs)}
            save_cases(select_cases(cases, args.groups_per_pattern, completed), args.output)
        elif args.combine_to:
            score(cases, args.runs, args.combine_to)
        else:
            for directory in args.runs:
                score(cases, [directory], directory)


if __name__ == "__main__":
    main()
