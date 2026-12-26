import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean

from benchmark_decode_native import (
    ARMS,
    CAP,
    COUNTS,
    NATIVE_RUN,
    TIMES,
    digest,
    encode,
    file_sha256,
    read_rows,
    render_protocol,
    requests,
)
from inkling_decode import check_sample
from reasoning_challenge import baseline_delta, by_domain, contrast_cases, verdict
from report_decode_runs import check_settings, distribution, read_json


def grade(cases, rows):
    if len(rows) != len(cases) * len(ARMS):
        raise ValueError("Only a complete paired run can be graded")
    per_arm = {}
    texts, predictions = {}, {}
    for arm in ARMS:
        subset = [r for r in rows if r["arm"] == arm]
        texts[arm] = {r["id"]: r["text"] for r in subset}
        if len(subset) != len(cases) or len(texts[arm]) != len(cases):
            raise ValueError("Missing or duplicated questions")
        answers = predictions[arm] = {key: verdict(text) for key, text in texts[arm].items()}
        scores = by_domain(cases, answers)
        for score in [scores["all"], *scores["domains"].values()]:
            score["parsed"] = score["answered"] - score["counts"]["unparsed"]
            del score["answered"]
        counts = Counter(r["status"] for r in subset)
        elapsed = sum(r["total_s"] - r["prime_s"] - r["prefill_s"] for r in subset)
        n = len(subset)
        valid = [r for r in subset if r["status"] == "ok"]
        totals = {k: sum(r[k] for r in subset) for k in COUNTS if k != "index"}
        totals["control_tokens"] = totals["generated"] - totals["speech_count"] - totals["private_count"]
        per_arm[arm] = {
            "lead_yes_no": scores,
            "status": {k: counts[k] for k in ("ok", "capped", "malformed", "invalid_text")},
            "cap_failure_rate": counts["capped"] / n,
            "at_budget_rate": sum(r["generated"] == CAP for r in subset) / n,
            "with_private_blocks": sum(r["private_blocks"] > 0 for r in subset),
            "with_private_tokens": sum(r["private_count"] > 0 for r in subset),
            "mean_generated": mean(r["generated"] for r in subset),
            "totals": {**totals, **{k: round(sum(r[k] for r in subset), 6) for k in TIMES}},
            "counts": {k: distribution([r[k] for r in subset]) for k in COUNTS if k != "index"},
            "all_requests": {k: distribution([r[k] for r in subset]) for k in TIMES},
            "seconds_to_valid_speech": distribution([r["total_s"] for r in valid]) if valid else None,
            "post_prime_to_valid_speech": (
                distribution([r["total_s"] - r["prime_s"] for r in valid]) if valid else None
            ),
            "decode_tokens_per_s": round(sum(r["generated"] - 1 for r in subset) / elapsed, 6),
        }
    comparisons = {}
    for a, b in combinations(ARMS, 2):
        delta = baseline_delta(cases, predictions[a], predictions[b])
        comparisons[f"{a}_vs_{b}"] = {
            "baseline": a,
            "candidate": b,
            "gains": sum(predictions[b][c.key] == c.expected != predictions[a][c.key] for c in cases),
            "losses": sum(predictions[a][c.key] == c.expected != predictions[b][c.key] for c in cases),
            "difference_pp": delta["difference_pp"],
            "pair_bootstrap_95_pp": delta["pair_bootstrap_95_pp"],
            "exact_valid_text": sum(bool(t) and t == texts[b][key] for key, t in texts[a].items()),
            "same_parsed_verdict": sum(v != "unparsed" and v == predictions[b][k] for k, v in predictions[a].items()),
        }
    return {"arms": per_arm, "comparisons": comparisons}


def verify_segments(directory, records):
    runs = []
    offset = 0
    for path in sorted(directory.glob("segment-*")):
        run = read_json(path / "run.json")
        samples = run.pop("memory")
        if run["start"] != offset or not offset < run["stop"] <= len(records) or not samples:
            raise ValueError("Inconsistent request offsets")
        expected = []
        for i in range(run["start"], run["stop"]):
            _, arm, prefix, ids = records[i]
            expected.append(" ".join(map(str, (i, int(arm == "direct"), prefix, len(ids), *ids))) + "\n")
        if digest("".join(expected)) != run["input_sha256"] or file_sha256(path / "input.txt") != run["input_sha256"]:
            raise ValueError("Input list changed")
        count = sum(bool(line) for line in (path / "rows.jsonl").read_text().split("\n"))
        offset += count
        if offset > run["stop"] or (run["exit"] == 0 and offset != run["stop"]):
            raise ValueError("Unexpected segment length")
        previous = samples[0]
        guard_stop = False
        for sample in samples:
            try:
                check_sample(sample, samples[0]["swap_mib"], previous["free_pct"])
            except RuntimeError:
                guard_stop = True
                break
            previous = sample
        if guard_stop and run["exit"] == 0:
            raise ValueError("Uninterrupted segment exceeded the memory guard")
        runs.append(
            {
                **run,
                "completed": count,
                "memory_guard_stop": guard_stop,
                "initial_free_pct": samples[0]["free_pct"],
                "initial_swap_mib": samples[0]["swap_mib"],
                "minimum_free_pct": min(s["free_pct"] for s in samples),
                "maximum_pressure": max(s["pressure"] for s in samples),
                "swap_growth_mib": max(s["swap_mib"] for s in samples) - samples[0]["swap_mib"],
            }
        )
    return runs


def parser_failures(directory, protocol, rows):
    if (directory / "protocol.json").read_text() != encode(protocol):
        raise ValueError("Different initial trial protocol")
    records = requests(protocol)
    attempts = read_rows(directory, records)
    if not attempts or len(attempts) > len(rows):
        raise ValueError("Expected recorded failures with paired replacements")
    for failed, retry in zip(attempts, rows):
        overhead = 2 if failed["arm"] == "direct" else 4
        if (
            (failed["index"], failed["id"], failed["arm"]) != (retry["index"], retry["id"], retry["arm"])
            or failed["status"] != "malformed"
            or failed["private_blocks"]
            or not failed["speech_count"]
            or failed["generated"] != failed["speech_count"] + overhead
        ):
            raise ValueError("Unexpected initial parser outcome")
    failures = "".join(
        json.dumps({**r, "decoder_status": r["status"], "status": "parser_failure"}, allow_nan=False) + "\n"
        for r in attempts
    )
    audit = {
        "rows_file": "boundary_failures.jsonl",
        "rows_sha256": digest(failures),
        "attempts": len(attempts),
        "by_arm": Counter(r["arm"] for r in attempts),
        "segments": verify_segments(directory, records),
        "required_sampling_marker_after_complete_speech": True,
        "post_speech_token_id_recorded": False,
        "included_in_corrected_scores": False,
        "corrected_ok_matching_speech_count": sum(
            b["status"] == "ok" and a["speech_count"] == b["speech_count"] for a, b in zip(attempts, rows)
        ),
    }
    return audit, failures


def reference_parity(directory, protocol, rows):
    settings = read_json(directory / "settings.json")
    if check_settings(settings, "q2_equal_budget_optimized", "append") != protocol["context"]:
        raise ValueError("Different reference context")
    source = directory / "rows.jsonl"
    direct = {r["id"]: r["text"] for r in rows if r["arm"] == "direct"}
    generated = {r["id"]: r["generated"] for r in rows if r["arm"] == "direct"}
    matching_count = 0
    reference = {}
    for line in source.read_text().splitlines():
        r = json.loads(line)
        key = r["id"]
        case = protocol["questions"][key]
        if (
            key in reference
            or r["prompt_sha256"] != case["direct_prompt_sha256"]
            or r["suite"] != "control"
            or r["prefix_tokens"] != len(protocol["prefixes"]["0.0"]["ids"])
            or r["server"]["cache_n"] != r["prefix_tokens"]
            or r["server"]["prompt_n"] != len(case["suffix_ids"]) + 2
            or not r["text"].strip()
            or r["text"] != "".join(r["pieces"])
        ):
            raise ValueError("Invalid direct reference")
        reference[key] = r["text"]
        matching_count += generated.get(key) == r["server"]["predicted_n"]
    if direct.keys() != reference.keys():
        raise ValueError("Different reference prompt set")
    return {
        "source_rows_sha256": file_sha256(source),
        "settings_sha256": file_sha256(directory / "settings.json"),
        "reference_max_tokens": settings["max_tokens"],
        "n": len(direct),
        "exact": sum(t == reference[k] for k, t in direct.items()),
        "matching_generated_count": matching_count,
        "same_yes_no": sum(verdict(t) != "unparsed" and verdict(t) == verdict(reference[k]) for k, t in direct.items()),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Audit paired Inkling effort trials. Only complete runs can be exported."
    )
    parser.add_argument("--source", type=Path, default=NATIVE_RUN)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--parser-failures", type=Path)
    args = parser.parse_args()
    protocol_file = args.source / "protocol.json"
    protocol = read_json(protocol_file)
    records = requests(protocol)
    rows = read_rows(args.source, records)
    if args.out is None:
        for arm in ARMS:
            subset = [r for r in rows if r["arm"] == arm]
            elapsed = sum(r["total_s"] for r in subset)
            remaining = len(records) // len(ARMS) - len(subset)
            print(
                json.dumps(
                    {
                        "arm": arm,
                        "n": len(subset),
                        "status": Counter(r["status"] for r in subset),
                        "generated": sum(r["generated"] for r in subset),
                        "elapsed_s": round(elapsed, 3),
                        "projected_remaining_s": round(remaining * elapsed / len(subset), 1) if subset else None,
                    }
                )
            )
        return
    if protocol_file.read_text() != encode(render_protocol()):
        raise ValueError("Protocol changed")
    report = grade(contrast_cases(), rows)
    report["segments"] = verify_segments(args.source, records)
    if len({r["binary_sha256"] for r in report["segments"] if r["completed"]}) != 1:
        raise ValueError("Multiple native binaries contributed results")
    report["protocol_sha256"] = file_sha256(protocol_file)
    report["question_source"] = "experiments/reasoning/contrast.json"
    report["renderer_protocol"] = "experiments/decode/effort.json"
    upstream = f"https://github.com/ggml-org/llama.cpp/blob/{protocol['release']}"
    report["sources"] = [
        "https://tinker-docs.thinkingmachines.ai/cookbook/inkling/thinking-effort/",
        f"{upstream}/common/parsers/inkling.cpp#L84-L145",
        f"{upstream}/src/llama-batch.cpp#L76-L78",
        f"{upstream}/src/llama-batch.cpp#L1209-L1247",
        f"{upstream}/src/llama-moe-cache.cpp#L1385-L1399",
    ]
    report["entrypoint"] = (
        "daemon-run --name inkling-native --log out/decode/native.log -- env HF_HUB_OFFLINE=1 "
        "OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "
        "TOKENIZERS_PARALLELISM=false .venv/bin/python -u scripts/benchmark_decode_native.py --run </dev/null"
    )
    report["resume_flag_after_guard_stop"] = "--resume"
    report["bootstrap"] = {"groups": 50, "resamples": 5000, "seed": 1723}
    report["overall_token_budget"] = CAP
    report["release_after_sampling_stop"] = False
    report["terminal"] = {
        "event": "first_complete_model_text_end_message",
        "end_message_id": 200010,
        "renderer_sampling_stop_id": protocol["stop_id"],
        "sampling_stop_is_separate_message": True,
        "private_end_message_continues": True,
    }
    report["audio_included"] = False
    report["sentence_correctness_graded"] = False
    if args.reference is not None:
        report["direct_parity"] = reference_parity(args.reference, protocol, rows)
    if args.parser_failures is not None:
        report["initial_parser_failures"], failures = parser_failures(args.parser_failures, protocol, rows)
    output = "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows)
    report["rows_sha256"] = digest(output)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.parser_failures is not None:
        (args.out / report["initial_parser_failures"]["rows_file"]).write_text(failures)
    (args.out / "protocol.json").write_text(encode(protocol))
    (args.out / "rows.jsonl").write_text(output)
    (args.out / "summary.json").write_text(encode(report))
    print(json.dumps(report["comparisons"]))


if __name__ == "__main__":
    main()
