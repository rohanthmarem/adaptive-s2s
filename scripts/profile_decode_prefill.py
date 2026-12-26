import argparse
import csv
import json
import re
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import median

from benchmark_decode import LIVE, engine_prompt, live_cases
from inkling_decode import ARTIFACTS

from inkling_duplex.llm import END, TEXT, USER, TinkerInkling
from inkling_duplex.phrases import PhraseSplitter

LINE = re.compile(r"(\d+)\.(\d+)\.(\d+)\.(\d+) I slot .*? task (\d+) \| (.*)")
EVAL = re.compile(r"prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens")
RELEASE = re.compile(r"stop processing: n_tokens = (\d+), truncated = (\d+)")
CHECKPOINT = re.compile(r"created context checkpoint .*?pos_min = (\d+), pos_max = (\d+), n_tokens = (\d+),")


def prompt_passes(lines):
    starts = {}
    batches = defaultdict(list)
    timings = {}
    checkpoints = {}
    for line in lines:
        match = LINE.match(line)
        if not match:
            continue
        minute, second, ms, us, task = map(int, match.groups()[:5])
        timestamp = 60_000 * minute + 1000 * second + ms + us / 1000
        event = match[6]
        if event.startswith("new prompt,"):
            starts[task] = (timestamp, int(event.rsplit("=", 1)[-1]))
        if event.startswith("cached n_tokens ="):
            batches[task].append((timestamp, int(event.split(",")[0].split("=")[1])))
        if result := CHECKPOINT.match(event):
            low, high, length = map(int, result.groups())
            if low == high == length - 1:
                checkpoints[task] = timestamp, length
        if result := EVAL.match(event):
            prompt_ms, processed = float(result[1]), int(result[2])
            started, total = starts.pop(task)
            passes = batches.pop(task)
            if total - passes[0][1] != processed:
                raise ValueError(f"Inconsistent cache and prompt lengths for task {task}")
            last_start, cached = passes[-1]
            saved_at, length = checkpoints.pop(task, (None, None))
            timings[task] = {
                "task": task,
                "cache_n": passes[0][1],
                "prompt_n": processed,
                "prompt_ms": prompt_ms,
                "passes": len(passes),
                "last_n": total - cached,
                "before_last_ms": round(last_start - started, 3),
                "checkpoint_interval_ms": round(saved_at - last_start, 3) if length == cached else None,
            }
        if result := RELEASE.match(event):
            if result[2] != "0":
                raise ValueError(f"Truncated task {task}")
            yield {**timings.pop(task), "retained_n": int(result[1])}


def matching_pass(record, passes):
    stats = record["server"]
    for task in passes:
        if (
            stats["cache_n"] == task["cache_n"]
            and stats["prompt_n"] == task["prompt_n"]
            and abs(stats["prompt_ms"] - task["prompt_ms"]) < 0.006
        ):
            if task["retained_n"] != task["cache_n"] + task["prompt_n"] + stats["predicted_n"] - 1:
                raise ValueError(f"Unexpected retained length for {record['id']}")
            return task
    raise ValueError(f"Missing matching server timing for {record['id']}")


def preserves_reply(record, tokenize):
    splitter = PhraseSplitter()
    phrases = [phrase for piece in record["pieces"] for phrase in splitter.feed(piece)]
    spoken = " ".join(phrases + splitter.flush())
    pieces = [token for piece in record["pieces"] for token in tokenize(piece)]
    next_ids = tokenize(spoken + END + USER + TEXT)
    return len(pieces) + 1 == record["server"]["predicted_n"] and next_ids == pieces + tokenize(END + USER + TEXT)


def profile(run, tokenize, prompts):
    with (run / "rows.jsonl").open() as rows, (run / "server.log").open() as log:
        passes = prompt_passes(log)
        for row in map(json.loads, rows):
            task = matching_pass(row, passes)
            if task["passes"] != 2 or task["last_n"] != 4:
                raise ValueError(f"Expected a split before the final four tokens for {row['id']}")
            if task["checkpoint_interval_ms"] is None:
                raise ValueError(f"Missing recurrent checkpoint for {row['id']}")
            if row["suite"] in ("live", "engine"):
                prompt = prompts[row["id"]]
                if row.get("prompt_sha256") and sha256(prompt.encode()).hexdigest() != row["prompt_sha256"]:
                    raise ValueError(f"Prompt changed for {row['id']}")
                if len(tokenize(prompt)) != task["cache_n"] + task["prompt_n"]:
                    raise ValueError(f"Prompt length changed for {row['id']}")
            last_ms = row["server"]["prompt_ms"] - task["before_last_ms"]
            yield {
                "run": run.name,
                "suite": row["suite"],
                "id": row["id"],
                "round": row.get("iteration", 0),
                **task,
                "last_segment_ms": round(last_ms, 3),
                "after_checkpoint_ms": round(last_ms - task["checkpoint_interval_ms"], 3),
                "first_token_ms": round(row["first_token_s"] * 1000, 3),
                "speech_retokenizes": int(preserves_reply(row, tokenize)),
            }


def summarize(rows):
    return {
        "n": len(rows),
        "median_first_token_ms": round(median(r["first_token_ms"] for r in rows), 3),
        "median_last_segment_ms": round(median(r["last_segment_ms"] for r in rows), 3),
        "median_after_checkpoint_ms": round(median(r["after_checkpoint_ms"] for r in rows), 3),
        "median_fraction_after_checkpoint": round(
            median(r["after_checkpoint_ms"] / r["first_token_ms"] for r in rows), 4
        ),
        "speech_retokenizes": sum(r["speech_retokenizes"] for r in rows),
    }


def main():
    parser = argparse.ArgumentParser(description="Measure the final four-token segment of saved b13718 prefill traces.")
    parser.add_argument("--runs", type=Path, nargs="+", default=[ARTIFACTS / "loop4engine", ARTIFACTS / "loop4"])
    parser.add_argument("--out", type=Path, default=ARTIFACTS / "prefill.csv")
    args = parser.parse_args()
    report = json.loads(LIVE.read_text())
    prompts = {row["id"]: row["prompt"] for row in live_cases(report)}
    prompts["duplex_engine"] = engine_prompt(report)
    tokenize = TinkerInkling().tokenize
    rows = [r for run in args.runs for r in profile(run, tokenize, prompts)]
    groups = defaultdict(list)
    for row in rows:
        groups[row["run"], row["suite"]].append(row)
    for key, group in groups.items():
        print(*key, json.dumps(summarize(group)))
    with args.out.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
