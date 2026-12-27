import csv
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "experiments/reasoning/reasoning_branch_protocol.json"
SUMMARY = SPEC.with_name("reasoning_branch_dev.json")
ROWS = "experiments/decode/paired/rows.csv"
PROTO_SHA = "dc1c3805dff50b35e93f6fdf67f9e62544c162f71981b7cf744ef44bda11aa87"


def digest(path):
    with path.open("rb") as source:
        return sha256(source.read()).hexdigest()


def protocol():
    if digest(SPEC) != PROTO_SHA:
        raise ValueError("Changed predeclared measurements")
    return json.loads(SPEC.read_text())


def frozen_rows():
    spec = protocol()
    if digest(ROOT / ROWS) != spec["files"][ROWS]:
        raise ValueError("Changed paired table")
    rows = {}
    with (ROOT / ROWS).open() as traces:
        for r in csv.DictReader(traces):
            if r["experiment"] != "prefill":
                continue
            key = (r["mode"], int(r["iteration"]), r["suite"], r["id"])
            if key in rows or int(r["cache_n"]) != int(r["prefix_tokens"]):
                raise ValueError("Duplicate measurement or current primer miss")
            rows[key] = r
    counts = Counter(k[:2] for k in rows)
    expected = spec["evidence"]["prefill"]
    if counts != {
        (a, i): expected["per_arm_per_round"] for a in expected["arms"] for i in expected["rounds"]
    }:
        raise ValueError("Incomplete measurement panel")
    return rows


def exposed(append_ms, checkpoint_ms, lead_ms):
    if min(append_ms, checkpoint_ms, lead_ms) < 0:
        raise ValueError("Negative service or available time")
    return max(0, append_ms - lead_ms) - max(0, checkpoint_ms - lead_ms)


def stats(values):
    data = sorted(values)
    if not data:
        return {"n": 0}
    return {
        "n": len(data),
        "mean": round(mean(data), 5),
        "median": round(median(data), 5),
        "p95": round(data[(95 * len(data) - 1) // 100], 5),
        "min": round(data[0], 5),
        "max": round(data[-1], 5),
    }


def clock_summary(pairs, leads):
    aggregate = defaultdict(list)
    for a, c in pairs:
        if a["prompt_sha256"] != c["prompt_sha256"] or a["reply_sha256"] != c["reply_sha256"]:
            raise ValueError("Only exact histories can enter this clock comparison")
        aggregate[a["suite"], a["id"]].append((a, c))
    result = {}
    for name in ("prime_s", "first_phrase_s", "prime_to_phrase_s", "total_s", "next_prime_s"):
        for arm, index in (("append", 0), ("checkpoint", 1)):
            result[f"{arm}_{name.removesuffix('_s')}_ms"] = stats(
                median(1000 * float(pair[index][name]) for pair in case) for case in aggregate.values()
            )
        result[f"append_minus_checkpoint_{name.removesuffix('_s')}_ms"] = stats(
            median(1000 * (float(a[name]) - float(c[name])) for a, c in case) for case in aggregate.values()
        )
    result["conditional_append_minus_checkpoint_next_wait_ms"] = {
        str(lead): stats(
            median(
                exposed(float(a["next_prime_s"]) * 1000, float(c["next_prime_s"]) * 1000, lead)
                for a, c in case
            )
            for case in aggregate.values()
        )
        for lead in leads
    }
    result["pairs"] = len(pairs)
    result["cases"] = len(aggregate)
    return result


def recorded():
    rows = frozen_rows()
    leads = protocol()["evidence"]["conditional_clock"]["lead_ms"]
    result = {}
    for mode in ("raw", "policy"):
        pairs = [
            (a, rows["checkpoint", i, suite, name])
            for (arm, i, suite, name), a in rows.items()
            if arm == "append" and (suite == "policy") == (mode == "policy")
        ]
        if any(a["prompt_sha256"] != c["prompt_sha256"] for a, c in pairs):
            raise ValueError("Mismatched paired prompts")
        matched = [(a, c) for a, c in pairs if a["reply_sha256"] == c["reply_sha256"]]
        result[mode] = {
            "current_prompt_pairs": len(pairs),
            "cases": len({r["id"] for r, _ in pairs}),
            "append_next_extends": sum(a["next_extension"] == "True" for a, _ in pairs),
            "checkpoint_next_extends": sum(c["next_extension"] == "True" for _, c in pairs),
            "identical_replies": len(matched),
            "exact_only": clock_summary(matched, leads),
        }
    return result


if __name__ == "__main__":
    table = recorded()
    if table != json.loads(SUMMARY.read_text())["recorded"]:
        raise SystemExit("Archived clock table differs")
    print(json.dumps(table, indent=2))
