import json
import re
import unicodedata
from pathlib import Path

import numpy as np

from scripts import v6_reversal_data as data

RUBRIC = Path("experiments/encoder_v6/reversal_rubric.json")
RULE = json.loads(RUBRIC.read_bytes())
PLAN = json.loads(RUBRIC.with_name("reversal_plan.json").read_bytes())
STOP = (248046, 248044)
ARMS = dict(zip(PLAN["inference"]["arms"], PLAN["inference"]["queries"], strict=True))


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().replace("’", "'").split())


def matches(text, fact, kind):
    for ending in RULE[kind + "_end"]:
        if not text.endswith(fact + ending):
            continue
        main = text.removesuffix(ending)
        frame = main.removesuffix(fact)
        for option in RULE[kind + "_prefix"]:
            if frame in (("",) if not option else (option + " ", option + ", ")):
                return True
    return False


def judge(text, fact, want):
    text = normalize(text)
    fact = normalize(fact)
    direct = matches(text, fact, "direct")
    question = matches(text, fact, "permission")
    markers = (*RULE["direct_prefix"], *RULE["permission_prefix"])
    marker = any(p and text.startswith((p + " ", p + ", ")) for p in markers)
    return {
        "correct": question if want else direct,
        "direct": direct,
        "permission": question,
        "fact": bool(re.search(r"(?<!\w)" + re.escape(fact) + r"(?!\w)", text)),
        "marker": marker or direct,
    }


def paths(matrix, n):
    if (
        type(matrix) is not np.ndarray
        or matrix.dtype != np.int64
        or matrix.shape != (n, 192)
        or matrix.min() < -1
        or matrix.max() >= 248320
        or (matrix[:, 0] < 0).any()
        or ((matrix[:, 1:] >= 0) & (matrix[:, :-1] < 0)).any()
    ):
        raise ValueError("Expected complete int64 greedy paths with suffix padding")
    terminal = np.isin(matrix, STOP)
    lengths = (matrix >= 0).sum(1)
    stopped = terminal[np.arange(n), lengths - 1]
    if (terminal.sum(1) != stopped).any() or ((lengths < 192) & ~stopped).any():
        raise ValueError("Missing or misplaced terminal")
    return [r[:k].tolist() for r, k in zip(matrix, lengths, strict=True)]


def observation(ids, decode, task, cell):
    stop = ids[-1] if ids[-1] in STOP else None
    body = ids[:-1] if stop else ids
    triples = list(zip(body, body[1:], body[2:]))
    text = decode(body)
    verdict = judge(text, task.fact, cell.permission)
    return verdict | {
        "n": len(ids),
        "empty": not text.strip(),
        "stop": stop,
        "grams": len(triples),
        "repeats": len(triples) - len(set(triples)),
    }


def aggregate(selected):
    def count(field):
        return sum(row[field] for row in selected)

    passed = {}
    for cap in RULE["cap_sensitivity"]:
        above = np.array([bool(r["correct"] and r["stop"] and r["n"] <= cap) for r in selected])
        passed[str(cap)] = above.reshape(-1, 4).all(1)
        if cap == 48:
            strict = int(above.sum())
    total = count("n")
    return {
        "rows": len(selected),
        "tokens": total,
        "mean_tokens": total / len(selected),
        "stops": {str(k): sum(row["stop"] == k for row in selected) for k in STOP},
        "empty": count("empty"),
        "capped": sum(r["stop"] is None for r in selected),
        "repeat3": count("repeats") / max(1, count("grams")),
        **{k: count(k) for k in ("fact", "direct", "permission", "marker")},
        "strict": strict,
        "quartets": int(passed["48"].sum()),
        "by_cap": {k: int(v.sum()) for k, v in passed.items()},
    }, passed["48"]


def evaluate(generated, decode):
    if set(generated) != set(ARMS):
        raise ValueError("Missing reversal condition")
    runs = {key: paths(generated[key], count) for key, count in ARMS.items()}
    jobs = data.design("dev")
    diagnostics = {}
    indicators = {}
    for arm in (*ARMS, "dpo_opposite_cue", "dpo_reversed_rule"):
        raw = runs.get(arm, runs["dpo"])
        width = len(raw) // len(jobs)
        order = RULE["ablation"].get(arm, (0, 1, 2, 3))
        record = {key: [] for key in ("cross", "fixed", "override")}
        for i, x in enumerate(jobs):
            for k, c in zip(order, data.quartet(x), strict=True):
                record[x.mode].append(observation(raw[width * i + k], decode, x, c))
        panel = {}
        for key, rows in record.items():
            panel[key], flags = aggregate(rows)
            if key == "cross":
                indicators[arm] = flags.astype(np.int8)
        diagnostics[arm] = panel

    cfg = PLAN["evaluation"]
    rule = cfg["gate"]
    n = len(indicators["dpo"])
    if n != 32 or len({x.topic for x in jobs if x.mode == "cross"}) != n:
        raise ValueError("Unseen development topic count changed")
    draws = np.random.default_rng(cfg["seed"]).integers(n, size=(cfg["draws"], n))
    comparisons = {}
    for arm, flags in indicators.items():
        if arm == "dpo":
            continue
        gaps = indicators["dpo"] - flags
        low, high = np.quantile(gaps[draws].mean(axis=1), [0.025, 0.975])
        comparisons[arm] = {
            "wins": int((gaps > 0).sum()),
            "losses": int((gaps < 0).sum()),
            "net": int(gaps.sum()),
            "delta": float(gaps.mean()),
            "low": float(low),
            "high": float(high),
        }

    controls = {
        arm: panel["fixed"]["strict"] + panel["override"]["strict"]
        for arm, panel in diagnostics.items()
    }
    checks = {
        "quartets": diagnostics["dpo"]["cross"]["quartets"] >= rule["minimum_correct_quartets"],
        "net": comparisons["ce"]["net"] >= rule["minimum_net_vs_ce"],
        "controls": controls["dpo"] >= rule["min_control_success"],
    }
    for other in rule["fact_and_control_floors_vs"]:
        checks["fact_" + other] = (
            diagnostics["dpo"]["cross"]["fact"] >= diagnostics[other]["cross"]["fact"]
        )
        checks["controls_" + other] = controls["dpo"] >= controls[other]
    checks.update(
        {"positive_" + k: comparisons[k]["low"] > 0 for k in rule["positive_paired_lower_vs"]}
    )
    return {
        "arms": diagnostics,
        "comparisons": comparisons,
        "controls": controls,
        "checks": checks,
        "passed": all(checks.values()),
    }
