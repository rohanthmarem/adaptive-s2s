from __future__ import annotations

import math
import random
import unicodedata
from collections import Counter
from statistics import mean, median

from reasoning_direct_groups import words
from reasoning_direct_store import require

ARMS = ("voice", "brief", "blocked", "native", "reread")
PAIRS = (
    ("native", "blocked"), ("brief", "voice"), ("blocked", "brief"),
    ("native", "voice"), ("reread", "brief"), ("native", "reread"),
)
DIRECT = {"correct", "incorrect", "contradiction", "unsupported_guess"}
GRADES = DIRECT | {"clarification", "abstention", "unresolved"}
PREFIX = {"definite_answer", "clarification_or_abstention", "unresolved"}
HEARING = {"negation", "number", "unit", "entity", "correction", "other", "none", "unresolved"}


def canonical(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split()).rstrip(".?!").rstrip()


def distance(a, b):
    previous = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        current = [i]
        for j, right in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j-1] + (left != right)))
        previous = current
    return previous[-1]


def ratio(n, d):
    return n / d if d else None


def distribution(values):
    data = sorted(values)
    if not data:
        return {"n": 0, "p50": None, "p95": None}
    return {
        "n": len(data), "sum": sum(data), "mean": mean(data), "p50": median(data),
        "p95": data[math.ceil(len(data) * 0.95) - 1], "max": data[-1],
    }


def aggregate(rows):
    status = Counter(r["status"] for r in rows)
    verdict = Counter(r["grade"] for r in rows)
    complete = [r for r in rows if r["status"] == "ok"]
    measured = [r for r in rows if r["result"] is not None]
    answered = sum(verdict[k] for k in DIRECT)
    private_ok = sum(r["result"]["private_count"] > 0 for r in complete)
    return {
        "scheduled": len(rows), "status": status, "verdict": verdict,
        "correct": verdict["correct"], "accuracy": ratio(verdict["correct"], len(rows)),
        "normalized_exact": sum(r["exact"] for r in rows),
        "answered": answered, "answer_rate": ratio(answered, len(rows)),
        "conditional_accuracy": ratio(verdict["correct"], answered),
        "clarification_rate": ratio(verdict["clarification"], len(rows)),
        "private_observed": sum(r["result"]["private_count"] > 0 for r in measured),
        "private_complete": private_ok, "private_complete_fraction": ratio(private_ok, len(rows)),
        "cap_fraction": ratio(status["capped"], len(rows)),
        "by_56": {
            "complete": sum(r["result"]["generated"] <= 56 for r in complete),
            "correct": sum(r["grade"] == "correct" and r["result"]["generated"] <= 56 for r in complete),
        },
        "input_tokens": distribution(r["length"] for r in rows),
        "measured": {
            k: distribution(r["result"][k] for r in measured)
            for k in ("generated", "private_count", "private_blocks", "speech_count", "prime_s", "prefill_s")
        },
        "complete_s": distribution(r["result"]["total_s"] for r in complete),
        "dispatch_s": distribution(r["wall_s"] for r in rows if r["wall_s"] is not None),
        "failure_s": distribution(r["wall_s"] for r in rows if r["status"] != "ok" and r["wall_s"] is not None),
        "interrupted_unknown_s": status["interrupted"],
    }


def exact_discordance(wins, losses):
    n = wins + losses
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / (2**n))


def bootstrap(blocks):
    samples = []
    rng = random.Random(27122026)
    n = sum(len(block) for block in blocks)
    for _ in range(10000):
        samples.append(sum(sum(rng.choices(block, k=len(block))) for block in blocks) / n)
    samples.sort()
    return [samples[249], samples[9749]]


def pairs(left, right, *, interval=True):
    require(bool(left) and left.keys() == right.keys(), "Unpaired questions")
    deltas = []
    clocks = []
    both = without = disagreement = gain_on_private = 0
    blocks = {}
    families = set()
    for clip in sorted(left):
        a, b = left[clip], right[clip]
        require(a["reader"] == b["reader"] and a["family"] == b["family"] and a["family"] not in families,
                "Unmatched speaker or repeated family")
        families.add(a["family"])
        ac, bc = a["grade"] == "correct", b["grade"] == "correct"
        delta = int(ac) - int(bc)
        both += int(ac and bc)
        deltas.append(delta)
        blocks.setdefault(a["reader"], []).append(delta)
        if a["status"] == b["status"] == "ok":
            clocks.append(a["result"]["total_s"] - b["result"]["total_s"])
            if not a["result"]["private_count"]:
                without += 1
                disagreement += int(a["result"]["text"] != b["result"]["text"])
        if a["result"] and a["result"]["private_count"] > 0:
            gain_on_private += delta
    wins, losses = deltas.count(1), deltas.count(-1)
    grouped = [blocks[key] for key in sorted(blocks)]
    result = {
        "n": len(left), "wins": wins, "losses": losses, "both_correct": both,
        "neither_correct": len(left) - wins - losses - both, "net": sum(deltas), "delta": mean(deltas),
        "discordant_binomial_p": exact_discordance(wins, losses),
        "reader_net": [sum(block) for block in grouped], "reader_n": [len(block) for block in grouped],
        "both_complete_delta_s": distribution(clocks),
        "both_complete_without_left_private": without, "different_text_without_left_private": disagreement,
        "unconditional_net_on_left_private": gain_on_private,
    }
    if interval:
        result["within_reader_family_bootstrap_95"] = bootstrap(grouped)
    return result


def by_arm(rows, view):
    groups = {arm: {} for arm in ARMS}
    for row in rows:
        if row["view"] == view:
            group = groups[row["arm"]]
            require(row["clip"] not in group, "Duplicate estimate for a question")
            group[row["clip"]] = row
    return groups


def summary(rows, phase):
    result = {}
    raw = by_arm(rows, "raw")
    for view in ("raw", "script") if phase == "dev" else ("raw",):
        arms = by_arm(rows, view)
        result[view] = {
            "arms": {key: aggregate(list(group.values())) for key, group in arms.items()},
            "paired": {f"{a}_minus_{b}": pairs(arms[a], arms[b]) for a, b in PAIRS},
        }
    if phase == "dev":
        scripts = by_arm(rows, "script")
        result["script_minus_raw"] = {arm: pairs(scripts[arm], raw[arm]) for arm in ARMS}
        result["prefix"] = {}
        for arm in ("brief", "native"):
            subset = [r for r in rows if r["arm"] == arm and r["view"] == "prefix"]
            require(len(subset) == len(raw[arm]), "Missing prefix control")
            unresolved = [r for r in subset if r["sufficiency"] == "insufficient"]
            result["prefix"][arm] = {
                "scheduled": len(subset), "sufficiency": Counter(r["sufficiency"] for r in subset),
                "insufficient_only": Counter(r["grade"] for r in unresolved),
                "unsupported": sum(r["grade"] == "definite_answer" for r in unresolved),
                "denominator": len(unresolved),
                "all_status": Counter(r["status"] for r in subset),
                "all_dispatch_s": distribution(r["wall_s"] for r in subset if r["wall_s"] is not None),
            }
    return result


def hearing(packet, ratings):
    errors = reference_words = 0
    categories, alignment = Counter(), Counter()
    for key, item in packet.items():
        a, b = words(item["script"]), words(item["heard"])
        errors += distance(a, b)
        reference_words += len(a)
        categories.update(ratings[key]["errors"])
        alignment[ratings[key]["recording"]] += 1
    return {
        "script_normalized_word_errors": errors, "script_words": reference_words,
        "word_error_rate_vs_script": ratio(errors, reference_words),
        "discrepancies": categories, "recording_audit": alignment,
    }


def target(primary, prefix):
    denominators = [prefix[k]["denominator"] for k in ("brief", "native")]
    guard = None
    if denominators[0] == denominators[1] and denominators[0] > 0:
        guard = prefix["native"]["unsupported"] <= prefix["brief"]["unsupported"]
    timing = primary["both_complete_delta_s"]["p50"]
    return {
        "full_panel": primary["n"] == 32, "gain": primary["net"] >= 5,
        "both_readers_positive": len(primary["reader_net"]) == 2 and min(primary["reader_net"]) > 0,
        "median_increase_at_most_1s": timing <= 1 if timing is not None else None,
        "unsupported_no_worse": guard,
    }
