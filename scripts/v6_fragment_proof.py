import argparse
import hashlib
import itertools
import json
import re
import statistics
import time
from pathlib import Path

from inkling_duplex.llm import END, MODEL, TEXT, USER, Inkling, StreamStats
from scripts.v6_live_audit import BASE, read, signature

INDEX = Path("experiments/encoder_v6/live_wiring.json")
ARMS = ("control", "omit", "join")
EMPTY = MODEL + TEXT + END
USER_OPEN = USER + TEXT
BOUNDARY = END + EMPTY + USER_OPEN
LEAK = re.compile(
    r"<\||\b(?:hesitation|urgency|tone|evidence|heard|emphasis)\s*=", re.IGNORECASE
)


def alternatives(prompt):
    count = prompt.count(EMPTY)
    if (
        not count
        or prompt.count(BOUNDARY) != count
        or not prompt.endswith(END + MODEL + TEXT)
    ):
        raise ValueError("Expected a placeholder between two user messages")
    previous = prompt.split(BOUNDARY)[:-1]
    if any(USER_OPEN not in part.rsplit(END, 1)[-1] for part in previous[:1]):
        raise ValueError("Missing preceding user")
    if any(
        END in part and USER_OPEN not in part.rsplit(END, 1)[-1]
        for part in previous[1:]
    ):
        raise ValueError("Missing preceding user")
    return {
        "control": prompt,
        "omit": prompt.replace(BOUNDARY, END + USER_OPEN),
        "join": prompt.replace(BOUNDARY, "\n"),
    }


def samples():
    index = read(INDEX)
    result = []
    for panel, folder in (("ranking", "rank_wall"), ("pauses", "pause_wall")):
        for key, sha in sorted(index[panel]["files"].items()):
            if not key.endswith(".trace.json"):
                continue
            path = BASE / folder / key
            if signature(path) != sha:
                raise ValueError("Trace drift")
            trace = read(path)
            if trace["model_id"] != index[panel]["model"]:
                raise ValueError("Model drift")
            for n, stream in enumerate(trace["streams"]):
                prompt = stream["prompt"]
                if EMPTY not in prompt:
                    continue
                meta = {
                    "index": len(result),
                    "panel": panel,
                    "file": key,
                    "stream": n,
                    "final": n + 1 == len(trace["streams"]),
                    "originally_empty": stream["tokens"] == 0
                    if stream["complete"]
                    else None,
                    "placeholders": prompt.count(EMPTY),
                }
                result.append((meta, alternatives(prompt)))
    if len(result) != 26 or len({pair[1]["control"] for pair in result}) != len(result):
        raise ValueError("Unexpected intervention cohort")
    return result


def compare(rows):
    arms = {arm: {} for arm in ARMS}
    for row in rows:
        arm, i = row["arm"], row["index"]
        if arm not in arms or i in arms[arm]:
            raise ValueError("Duplicate or unknown condition")
        arms[arm][i] = row
    control = arms["control"]
    if not control or any(r.keys() != control.keys() for r in arms.values()):
        raise ValueError("Broken matching")

    def counts(out):
        return {
            "count": len(out),
            "empty": sum(row["empty"] for row in out),
            "recovered": sum(
                control[r["index"]]["empty"] and not r["empty"] for r in out
            ),
            "lost": sum(not control[r["index"]]["empty"] and r["empty"] for r in out),
            "leaks": sum(r["leak"] for r in out),
        }

    result = {}
    for arm, by_id in arms.items():
        records = list(by_id.values())
        if any(
            (r["final"], r["originally_empty"])
            != (control[i]["final"], control[i]["originally_empty"])
            for i, r in by_id.items()
        ):
            raise ValueError("Different interventions")
        result[arm] = counts(records) | {
            "final": counts([r for r in records if r["final"]]),
            "empty_in_replay": counts([r for r in records if r["originally_empty"]]),
            "generation_median_s": statistics.median(r["seconds"] for r in records),
            "predicted_tokens": sum(r["predicted"] for r in records),
            "prompt_tokens": sum(r["prompt_tokens"] for r in records),
        }
    return result


def run(url, folder):
    examples = samples()
    llm = Inkling(
        url,
        slot=0,
        max_tokens=56,
        temperature=0.0,
        lora=[{"id": 0, "scale": 1.0}],
        append_prefill=True,
    )
    orders = list(itertools.permutations(ARMS))
    rows = []
    folder.mkdir(exist_ok=True, parents=True)
    try:
        with (folder / "outputs.jsonl").open("x") as fp:
            for meta, variants in examples:
                for arm in orders[meta["index"] % len(orders)]:
                    prompt = variants[arm]
                    stats = StreamStats()
                    start = time.perf_counter()
                    output = "".join(llm.stream(prompt, stats, cache_prompt=False))
                    elapsed = time.perf_counter() - start
                    timing = stats.server_timings
                    if timing.get("predicted_n", 0) < 1:
                        raise RuntimeError("No end or generation token from server")
                    row = meta | {
                        "arm": arm,
                        "sha": hashlib.sha256(prompt.encode()).hexdigest(),
                        "empty": not output.strip(),
                        "leak": bool(LEAK.search(output)),
                        "predicted": timing["predicted_n"],
                        "prompt_tokens": timing["prompt_n"],
                        "cached": timing.get("cache_n"),
                        "seconds": elapsed,
                        "first_token_s": stats.first_token_s,
                    }
                    fp.write(json.dumps(row | {"text": output}) + "\n")
                    fp.flush()
                    rows.append(row)
                print("finished", meta["index"] + 1, flush=True)
    finally:
        llm.client.close()
    report = {
        "aggregate": compare(rows),
        "responses": signature(folder / "outputs.jsonl"),
        "rows": rows,
        "source": signature(INDEX),
        "code": signature(Path(__file__)),
        "cache": False,
        "temperature": 0.0,
        "max_tokens": 56,
        "model_id": read(INDEX)["pauses"]["model"],
    }
    (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["aggregate"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--out", type=Path, default=BASE / "fragment_proof")
    args = parser.parse_args()
    run(args.url, args.out)
