import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import monotonic

from benchmark_decode import (
    LIVE,
    engine_prompt,
    guarded_server,
    live_cases,
    stream_record,
)
from inkling_decode import add_server_options, server_command
from profile_decode_prefill import matching_pass, prompt_passes

from inkling_duplex.llm import END, MODEL, TEXT, USER, Inkling, TinkerInkling
from inkling_duplex.phrases import PhraseSplitter

MODES = ("checkpoint", "append")
TIMINGS = ("prime_s", "first_token_wall_s", "prime_and_first_token_s", "first_phrase_s", "total_s", "next_prime_s")


def replay_cases(report, plans=()):
    for case in live_cases(report):
        yield "live", case["id"], case["prompt"], case["prompt"]
    prompt = engine_prompt(report)
    yield "engine", "duplex_engine", prompt, prompt
    transcripts = {f"live_{r['sentence_code']}": r["asr_text"] for r in report["live_e2e_audio_demos"]}
    for plan in plans:
        if plan["direct_reply"]:
            continue
        prompt = plan["prompt"]
        header, marker, body = prompt.partition(USER + TEXT)
        transcript = transcripts[plan["id"]].replace("<|", "< |")
        if not marker or not body.startswith(transcript) or not prompt.endswith(END + MODEL + TEXT):
            raise ValueError(f"Unrecognized policy prompt for {plan['id']}")
        yield plan["arm"], plan["id"], prompt, header + marker + transcript + END + MODEL + TEXT


def committed_prefix(prompt):
    header, marker, _ = prompt.partition(USER + TEXT)
    if not marker:
        raise ValueError("Missing user boundary")
    return header + marker


def inspect_prefixes(cases, tokenize):
    for suite, identifier, prompt, history in cases:
        ids = tokenize(prompt)
        prefix = tokenize(committed_prefix(prompt))
        if ids[: len(prefix)] != prefix or len(prefix) == len(ids):
            raise ValueError(f"Expected a strict token prefix for {identifier}")
        yield {
            "suite": suite,
            "id": identifier,
            "prompt_sha256": sha256(prompt.encode()).hexdigest(),
            "prefix_n": len(prefix),
            "remainder_n": len(ids) - len(prefix),
            "next_history_keeps_prompt": ids == tokenize(history),
        }


def measure(llm, case):
    suite, identifier, prompt, history = case
    start = monotonic()
    prefix_tokens = llm.prime_prefix(committed_prefix(prompt))
    prime_s = monotonic() - start
    reply = stream_record(llm, prompt, True)
    splitter = PhraseSplitter()
    spoken = [phrase for piece in reply["pieces"] for phrase in splitter.feed(piece)]
    next_prefix = history + " ".join(spoken + splitter.flush()) + END + USER + TEXT
    start = monotonic()
    llm.prime_prefix(next_prefix)
    return {
        "suite": suite,
        "id": identifier,
        "prompt_sha256": sha256(prompt.encode()).hexdigest(),
        "prefix_tokens": prefix_tokens,
        "prime_s": prime_s,
        "prime_and_first_token_s": prime_s + reply["first_token_wall_s"],
        "next_prime_s": monotonic() - start,
        **reply,
    }


def session(args, iteration, mode, cases):
    directory = args.out / f"{iteration}-{mode}"
    directory.mkdir()
    append = mode == "append"
    command = [*server_command(args, append_prefill=append), "--lora-init-without-apply", "-lv", "4"]
    settings = {"command": command, "temperature": 0, "max_tokens": 56, "lora": [{"id": 0, "scale": 1.0}]}
    rows = []
    with (
        guarded_server(command, directory, args.port) as (url, startup),
        (directory / "partial.jsonl").open("w") as out,
    ):
        settings["startup_s"] = startup
        (directory / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
        llm = Inkling(url, temperature=0, max_tokens=settings["max_tokens"], append_prefill=append)
        try:
            llm.set_lora(settings["lora"])
            for case in cases:
                row = {"round": iteration, "mode": mode, **measure(llm, case)}
                rows.append(row)
                out.write(json.dumps(row) + "\n")
                out.flush()
                print(iteration, mode, row["id"], row["first_token_wall_s"], row["server"], flush=True)
        finally:
            llm.client.close()
    with (directory / "server.log").open() as log:
        timings = list(prompt_passes(log))
    if len(timings) != 3 * len(rows):
        raise ValueError(f"Expected a primer, reply and next primer per turn in {directory}")
    for i, row in enumerate(rows):
        prime, reply, following = timings[3 * i : 3 * (i + 1)]
        matching_pass(row, [reply])
        if prime["retained_n"] != row["prefix_tokens"] + (0 if append else 4):
            raise ValueError(f"Unexpected committed prefix length for {row['id']}")
        row["passes"] = reply["passes"]
        row["next_extension"] = following["cache_n"] == reply["retained_n"]
        row["next_prime_prompt_n"] = following["prompt_n"]
    (directory / "timings.json").write_text(json.dumps(timings, indent=2) + "\n")
    (directory / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (directory / "partial.jsonl").unlink()
    return rows


def paired_summary(rows):
    pairs = {}
    for row in rows:
        key = row["round"], row["suite"], row["id"]
        pair = pairs.setdefault(key, {})
        if row["mode"] in pair:
            raise ValueError(f"Duplicate measurement for {key}")
        pair[row["mode"]] = row
    for key, pair in pairs.items():
        if pair.keys() != set(MODES) or len({r["prompt_sha256"] for r in pair.values()}) != 1:
            raise ValueError(f"Missing or mismatched replay for {key}")
    summary = {}
    for suite in sorted({r["suite"] for r in rows}):
        subset = [pair for key, pair in pairs.items() if key[1] == suite]
        result = {
            "pairs": len(subset),
            "exact_text": sum(p["checkpoint"]["text"] == p["append"]["text"] for p in subset),
            "median_paired_reduction_s": {
                k: median(p["checkpoint"][k] - p["append"][k] for p in subset) for k in TIMINGS
            },
        }
        for mode in MODES:
            arm = [p[mode] for p in subset]
            result[mode] = {
                "full_prefix_hits": sum(r["server"]["cache_n"] == r["prefix_tokens"] for r in arm),
                "single_pass": sum(r["passes"] == 1 for r in arm),
                "next_extension_hits": sum(r["next_extension"] for r in arm),
                "median_next_prime_prompt_n": median(r["next_prime_prompt_n"] for r in arm),
                "median_s": {k: median(r[k] for r in arm) for k in TIMINGS},
            }
        summary[suite] = result
    return summary


def benchmark(args):
    plans = list(map(json.loads, args.plans.read_text().splitlines())) if args.plans else []
    cases = list(replay_cases(json.loads(LIVE.read_text()), plans))
    args.out.mkdir(parents=True, exist_ok=False)
    report = {"direct_replies_excluded": [p["id"] for p in plans if p["direct_reply"]]}
    if args.inspect:
        report["tokenizer_only"] = list(inspect_prefixes(cases, TinkerInkling().tokenize))
    else:
        rows = []
        for iteration in range(args.rounds):
            for mode in MODES if iteration % 2 == 0 else reversed(MODES):
                rows.extend(session(args, iteration, mode, cases))
        report["summary"] = paired_summary(rows)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Compare rolling checkpoints with exact append on independent turns.")
    add_server_options(parser)
    parser.set_defaults(port=18827)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=2, help="Paired rounds in alternating AB and BA order.")
    parser.add_argument("--plans", type=Path, help="Also replay non-direct calls from a saved live_plans.jsonl.")
    parser.add_argument("--inspect", action="store_true", help="Check local tokenizer prefixes only, without a server.")
    args = parser.parse_args()
    if args.rounds <= 0 or args.profile == "reference":
        parser.error("Use a positive round count and the b13718 launcher.")
    benchmark(args)


if __name__ == "__main__":
    main()
