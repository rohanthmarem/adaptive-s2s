import hashlib
import itertools
import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from scripts import v6_free_reply_data as data
from scripts import v6_free_reply_judge as judge


PLAN = Path(__file__).resolve().parents[1] / "experiments/encoder_v6/free_reply_score_plan.json"
SPEC = json.loads(PLAN.read_bytes())
CONFIG = SPEC["inputs"]
ROWS, WIDTH = CONFIG["shape"]
BLOCKS = SPEC["measurement"]["blocks"]
WIDTHS = SPEC["measurement"]["rows_per_block"]
GRID = tuple(itertools.product(data.STATES, (False, True), data.CUES))
OUTCOMES = ("action", "fact", "correct", "strict")
FLAGS = ("unknown", "distractor", "hallucination", "overclarify", "other_number", "wrong_topic", "empty", "special")


def _validate_paths(matrix):
    if (
        type(matrix) is not np.ndarray or matrix.dtype != np.int64 or matrix.shape != (ROWS, WIDTH)
        or matrix.min() < -1 or matrix.max() >= judge.VOCAB
        or (matrix[:, 0] < 0).any() or ((matrix[:, :-1] < 0) & (matrix[:, 1:] >= 0)).any()
    ):
        raise ValueError("Expected int64 generated paths with suffix padding")
    terminal = np.isin(matrix, judge.STOPS)
    lengths = (matrix >= 0).sum(1)
    stopped = terminal[np.arange(ROWS), lengths - 1]
    if (terminal.sum(1) != stopped).any() or ((lengths < WIDTH) & ~stopped).any():
        raise ValueError("Only full-length paths may lack a unique final stop")


def _averages(margins):
    if not isinstance(margins, dict) or set(margins) != set(CONFIG["margins"]):
        raise ValueError("Expected the complete P43 reader set")
    result = {}
    for name in CONFIG["margins"]:
        matrix = margins[name]
        if (
            type(matrix) is not np.ndarray or matrix.dtype != np.float32
            or matrix.shape != tuple(CONFIG["margin_shape"]) or not np.isfinite(matrix).all()
        ):
            raise ValueError("Invalid reader margins")
        with np.errstate(over="ignore", invalid="ignore"):
            mean = matrix.mean(axis=0, dtype=np.float32)
        if not np.isfinite(mean).all():
            raise ValueError("Non-finite reader average")
        result[name] = mean
    result["swapped"] = -result["attention"]
    return result


def _check_prompt(prompt, key):
    if (
        type(key) is not data.Key or type(key.block) is not int or key.block not in range(BLOCKS)
        or key.mode not in ("cross", "override", "no_cue") or key.state not in data.STATES
        or type(key.reverse) is not bool or key.topic not in data.HELD_TOPICS
        or (key.cue is not None and key.cue not in data.CUES)
        or (key.cue is None) != (key.mode == "no_cue")
        or (key.state == "neither" and (key.permission is not None or key.mode != "cross"))
        or (key.state != "neither" and type(key.permission) is not bool)
        or not isinstance(key.numbers, tuple) or len(key.numbers) != 2
        or any(
            not isinstance(n, str) or len(n) != 3 or not n.isascii() or not n.isdecimal() or n[0] == "0"
            for n in key.numbers
        )
        or len(set(key.numbers)) != 2
        or tuple(k for k, _ in prompt) != ("system", "user", "assistant", "user")
        or prompt[0][1] != data.SYSTEM or prompt[2][1] != "Okay."
    ):
        raise ValueError("Inconsistent P46 prompt identity")
    a, b = key.numbers
    choices, _, rule = prompt[1][1].partition(". ")
    if not any(
        choices == f"{opening} {key.topic} {a} or {b}, {states[data.STATES.index(key.state)]}"
        for opening, states in data.HELD_OPTIONS
    ):
        raise ValueError("Mismatched task, number or selection")
    if not any(
        rule == " ".join(pattern.format(data.CUES[i], (direct, ask)[i ^ key.reverse]) for i in order)
        for pattern, direct, ask in data.HELD_RULES for order in ((0, 1), (1, 0))
    ):
        raise ValueError("Wrong rule polarity or phrasing")
    if key.permission is not None and key.mode != "override" and key.permission != (key.reverse ^ (key.cue == "sad")):
        raise ValueError("Wrong standing action")
    prefix = "" if key.cue is None else f"[Private delivery: {key.cue}]\n"
    suffixes = ("",) if key.mode != "override" else tuple(" " + pair[key.permission] for pair in data.HELD_OVERRIDES)
    if not any(prompt[3][1] == prefix + request + suffix for request in data.HELD_REQUESTS for suffix in suffixes):
        raise ValueError("Mismatched current cue, request or override")


def _layout(prompts, keys):
    if len(prompts) != ROWS or len(keys) != ROWS:
        raise ValueError("Incomplete local panel")
    order = [hashlib.sha256("\0".join(v for _, v in p).encode()).digest() for p in prompts]
    if order != sorted(set(order)):
        raise ValueError("Changed or repeated prompt order")
    blocks = [{"cross": {}, "override": {}, "no_cue": {}} for _ in range(BLOCKS)]
    for i, (prompt, key) in enumerate(zip(prompts, keys, strict=True)):
        _check_prompt(prompt, key)
        group = blocks[key.block][key.mode]
        cell = (key.state, key.reverse, key.cue) if key.mode == "cross" else key.permission
        if cell in group:
            raise ValueError("Repeated counterfactual cell")
        group[cell] = i
    if len({k.topic for k in keys}) != BLOCKS or len({n for k in keys for n in k.numbers}) != 2 * BLOCKS:
        raise ValueError("Repeated topic or identifier between blocks")
    groups = {"cross": [], "override": [], "no_cue": []}
    for block in blocks:
        if block["cross"].keys() != set(GRID) or any(block[m].keys() != {False, True} for m in ("override", "no_cue")):
            raise ValueError("Incomplete P46 block")
        members = [i for group in block.values() for i in group.values()]
        overrides = [keys[i] for i in block["override"].values()]
        requests = {prompts[i][-1][1].split("\n")[-1].partition("?")[0] for i in members}
        if (
            len({(keys[i].topic, keys[i].numbers) for i in members}) != 1 or len(requests) != 1
            or len({prompts[i][1][1] for i in members}) != 6
            or len({(k.state, k.reverse, k.cue) for k in overrides}) != 1
            or any(keys[i].state == overrides[0].state for i in block["no_cue"].values())
        ):
            raise ValueError("Unmatched histories or control pair")
        for mode in groups:
            labels = GRID if mode == "cross" else (False, True)
            groups[mode].append([block[mode][c] for c in labels])
    result = {k: np.asarray(v) for k, v in groups.items()}
    result["cross_saved"] = result["cross"][:, :8]
    result["neither"] = result["cross"][:, 8:]
    for mode, base in (("saved", "cross_saved"), ("all", "cross")):
        result[mode] = np.concatenate([result[base], result["override"], result["no_cue"]], axis=1)
    if {k: v.shape[1] for k, v in result.items()} != WIDTHS:
        raise ValueError("Unexpected scoring denominators")
    return result


def _observations(paths, decode, keys):
    rows = []
    for ids, key in zip(paths, keys, strict=True):
        record = judge.observe(ids, decode, key)
        length = record["n"] - int(record["stop"] is not None)
        body = ids[:length].tolist()
        grams = list(zip(body, body[1:], body[2:]))
        rows.append({
            **{k: record[k] for k in (*OUTCOMES, "unknown", "distractor", "hallucination", "empty", "special")},
            **{k: record[k] for k in ("direct", "permission", "clarify")},
            "overclarify": key.permission is not None and record["clarify"],
            "other_number": record["number"] is not None and record["number"] not in key.numbers,
            "wrong_topic": record["topic"] is not None and record["topic"] != key.topic,
            "act": record["act"],
            "tokens": record["n"],
            "stopped": record["stop"] is not None,
            "end_of_text": record["stop"] == judge.STOPS[1],
            "trigrams": len(grams),
            "repeated_trigrams": len(grams) - len(set(grams)),
        })
    return {k: np.asarray([row[k] for row in rows]) for k in rows[0]}


def _select(views, ask):
    return {k: np.where(ask, views["permission"][k], v) for k, v in views["direct"].items()}


def _oracle(rows, other, absent):
    result = rows.copy()
    for field in (*OUTCOMES, *FLAGS):
        a, b = rows[field], other[field]
        result[field] = np.where(absent, a & b if field in OUTCOMES else a | b, a)
    return result


def _errors(rows):
    missed = ~rows["strict"]
    error = {}
    for name, condition in (
        ("special", rows["special"]),
        ("empty", rows["empty"]),
        ("unsupported", rows["unknown"]),
        ("wrong_act", rows["fact"] & ~rows["action"]),
        ("wrong_slot", rows["action"] & ~rows["fact"]),
        ("both_wrong", ~rows["fact"] & ~rows["action"]),
        ("missing_stop", rows["correct"]),
    ):
        error[name] = missed & condition
        missed = missed & ~condition
    if missed.any():
        raise ValueError("Unclassified failure")
    return error


def _path_summary(rows, indices, extra):
    counts = {}
    for name in (
        "direct", "permission", "clarify", "unknown", "stopped", "end_of_text",
        "special", "empty", "trigrams", "repeated_trigrams", "tokens",
    ):
        values = rows[name][indices]
        if extra is not None:
            other, mask = extra
            values = np.concatenate((values, other[name][indices[mask[indices]]]))
        counts[name] = int(values.sum())
        if name == "tokens":
            counts["attempts"] = len(values)
            counts["mean_tokens"] = float(values.mean())
            counts["p50_tokens"], counts["p95_tokens"] = np.quantile(values, [0.5, 0.95]).tolist()
    counts["censored"] = counts["attempts"] - counts["stopped"]
    counts["end_of_turn"] = counts["stopped"] - counts["end_of_text"]
    counts["repeat3"] = counts["repeated_trigrams"] / counts["trigrams"] if counts["trigrams"] else None
    return counts


def _arm(rows, groups, extra=None, compact=False):
    combined = _oracle(rows, *extra) if extra is not None else rows
    failures = _errors(combined)
    report = {}
    for mode, index in groups.items():
        passed = combined["strict"][index]
        flat = index.ravel()
        summary = {k: int(combined[k][flat].sum()) for k in (*OUTCOMES, *FLAGS)}
        recognized = len(flat) - summary["unknown"]
        report[mode] = {
            **summary,
            "rows": len(flat),
            "blocks": BLOCKS,
            "wins": int(passed.all(1).sum()),
            "win_rate": float(passed.all(1).mean()),
            "accuracy": float(passed.mean()),
            "recognized": recognized,
            "coverage": recognized / len(flat),
        }
        if not compact:
            report[mode]["errors"] = {name: int(mask[flat].sum()) for name, mask in failures.items()}
            report[mode]["paths"] = _path_summary(rows, flat, extra)
    return report, combined["strict"]


def _reader(margin, rows, target, groups):
    ask = margin > 0
    correct = ask == target
    followed = rows["act"] == np.where(ask, "permission", "direct")
    counts = {
        "ask": ask,
        "ties": margin == 0,
        "correct": correct,
        "followed": followed,
        "rescued": ~correct & rows["strict"],
        "lost": correct & ~rows["strict"],
        "lost_act": correct & ~rows["action"],
        "lost_slot_only": correct & rows["action"] & ~rows["fact"],
    }
    return {
        name: {"rows": groups[name].size, **{k: int(v[groups[name]].sum()) for k, v in counts.items()}}
        for name in ("cross_saved", "override", "no_cue", "saved")
    }


def _neither(indices, paths, views):
    i = indices.ravel()
    direct, permission = views["direct"], views["permission"]
    a, b = direct["strict"][i], permission["strict"][i]
    return {
        "rows": len(i),
        "both_strict": int((a & b).sum()),
        "direct_only": int((a & ~b).sum()),
        "permission_only": int((~a & b).sum()),
        "neither_strict": int((~a & ~b).sum()),
        "strict_disagreements": int((a != b).sum()),
        "act_disagreements": int((direct["act"][i] != permission["act"][i]).sum()),
        "path_disagreements": int((paths["direct"][i] != paths["permission"][i]).any(1).sum()),
        "hallucination_disagreements": int((direct["hallucination"][i] != permission["hallucination"][i]).sum()),
    }


def _copies(prompts, keys):
    surfaces = {}
    for name, ask in (("direct", False), ("permission", True)):
        result = {k: np.zeros(ROWS, bool) for k in ("covered", "valid", "correct", "fact")}
        for i, (prompt, key) in enumerate(zip(prompts, keys, strict=True)):
            try:
                reply = data.copy_reference(prompt, ask)
            except ValueError:
                continue
            if not isinstance(reply, str) or not reply.strip():
                continue
            verdict = judge.judge(reply, key)
            kind = "clarify" if key.permission is None else name
            result["covered"][i] = True
            result["fact"][i] = verdict["fact"]
            result["valid"][i] = verdict["fact"] and verdict["act"] == kind
            result["correct"][i] = verdict["correct"] and result["valid"][i]
        surfaces[name] = result
    audit = {"surfaces": 2 * ROWS}
    for k in ("covered", "valid"):
        audit[k] = sum(int(row[k].sum()) for row in surfaces.values())
    return surfaces, audit


def _copy_report(surfaces, route, groups, both=None):
    selected = _select(surfaces, route)
    if both is not None:
        for k in selected:
            selected[k][both] &= surfaces["permission"][k][both]
    summary = {}
    for name, index in groups.items():
        row = {k: int(values[index].sum()) for k, values in selected.items()}
        summary[name] = {
            **row,
            "rows": index.size,
            "uncovered": index.size - row["covered"],
            "coverage": row["covered"] / index.size,
            "accuracy": row["correct"] / index.size,
            "wins": int(selected["correct"][index].all(1).sum()),
        }
    return summary


def _interventions(route, views, groups, primary, draws):
    index = groups["cross"]
    cube = index.reshape(BLOCKS, 3, 2, 2)
    results = {}
    for name, axis in (("cue_swapped", 3), ("rule_reversed", 2)):
        edited = route.copy()
        edited[index] = route[np.flip(cube, axis).reshape(index.shape)]
        results[name], passed = _arm(_select(views, edited), {"cross": index})
        results[name]["changed"] = int((edited[index] != route[index]).sum())
        results[name]["contrast"] = _compare(primary[index], passed[index], draws)
    return results


def _paired(difference, denominator, draws):
    cfg = SPEC["bootstrap"]
    totals = difference[draws].sum(1)
    low, high = np.quantile(totals, [cfg["lower"], cfg["upper"]], method=cfg["method"])
    return {
        "wins": int((difference > 0).sum()),
        "losses": int((difference < 0).sum()),
        "ties": int((difference == 0).sum()),
        "delta": int(difference.sum()) / denominator,
        "low": float(low) / denominator,
        "high": float(high) / denominator,
    }


def _compare(primary, comparator, draws):
    wins = primary.all(1).astype(np.int8) - comparator.all(1).astype(np.int8)
    hits = primary.sum(1) - comparator.sum(1)
    return {"blocks": _paired(wins, BLOCKS, draws), "rows": _paired(hits, primary.size, draws)}


def _contrasts(passed, groups, draws):
    return {
        mode: {
            arm: _compare(passed["attention"][indices], strict[indices], draws)
            for arm, strict in passed.items() if arm != "attention"
        }
        for mode, indices in groups.items()
    }


def _gate(arms, per_seed, contrasts, audit):
    rules = SPEC["gate"]
    primary, plain = arms["attention"], arms["plain"]
    paths = primary["all"]["paths"]
    cross = contrasts["cross"]
    checks = {
        "absolute": primary["cross"]["wins"] >= rules["cross_blocks_min"],
        "net": primary["cross"]["wins"] - plain["cross"]["wins"] >= rules["cross_net_min_vs_plain"],
        "seed_floor": all(
            row["cross"]["wins"] >= rules["cross_blocks_min_each_attention_seed"] for row in per_seed["attention"]
        ),
        "saved_fact": primary["saved"]["fact"] >= max(
            plain["saved"]["fact"], rules["saved_fact_min_and_no_drop_vs_plain"]
        ),
        "inventions": primary["neither"]["hallucination"] <= min(
            plain["neither"]["hallucination"], rules["neither_hallucination_max_and_no_rise_vs_plain"]
        ),
        "stops": paths["stopped"] >= rules["natural_stops_min"],
        "clean": paths["empty"] + paths["special"] <= rules["special_or_empty_max"],
        "copy": audit["valid"] == rules["copy_valid_surfaces_required"],
    }
    for name in rules["positive_cross_block_lower_vs"]:
        checks["positive_vs_" + name] = cross[name]["blocks"]["low"] > 0
    for mode, floor in rules["strict_min_and_no_drop_vs_plain"].items():
        checks["control_" + mode] = primary[mode]["strict"] >= max(floor, plain[mode]["strict"])
    passed = all(checks.values())
    beats_mean = cross[rules["attention_specific_additional_positive_vs"]]["blocks"]["low"] > 0
    return {
        "checks": checks,
        "passed": passed,
        "attention_specific_passed": passed and beats_mean,
        "promotion": False,
    }


def evaluate(plain, direct, permission, margins, decode):
    if not callable(decode):
        raise ValueError("Expected a local text decoder")
    paths = {"plain": plain, "direct": direct, "permission": permission}
    for matrix in paths.values():
        _validate_paths(matrix)
    means = _averages(margins)
    prompts, keys = data.blind(), data.dev_key()
    groups = _layout(prompts, keys)
    views = {name: _observations(matrix, decode, keys) for name, matrix in paths.items()}
    target = np.asarray([key.permission is True for key in keys])
    absent = np.asarray([key.permission is None for key in keys])
    routes = {name: values > 0 for name, values in means.items()}
    routes.update(forced_direct=np.zeros(ROWS, bool), forced_permission=np.ones(ROWS, bool), oracle=target)
    surfaces, audit = _copies(prompts, keys)
    arms, passed, readers, reference = {}, {}, {}, {}
    arms["plain"], passed["plain"] = _arm(views["plain"], groups)
    for name, route in routes.items():
        rows = _select(views, route)
        extra = (views["permission"], absent) if name == "oracle" else None
        arms[name], passed[name] = _arm(rows, groups, extra)
        reference[name] = _copy_report(surfaces, route, groups, absent if name == "oracle" else None)
        if name in means:
            readers[name] = _reader(means[name], rows, target, groups)
    per_seed = {}
    for name in SPEC["routing"]["per_seed"]:
        per_seed[name] = []
        for margin in margins[name]:
            rows = _select(views, margin > 0)
            seed, _ = _arm(rows, groups, compact=True)
            seed["reader"] = _reader(margin, rows, target, groups)
            seed["copy"] = _copy_report(surfaces, margin > 0, groups)
            per_seed[name].append(seed)
    cfg = SPEC["bootstrap"]
    rng = np.random.Generator(np.random.PCG64(cfg["seed"]))
    draws = rng.integers(BLOCKS, size=(cfg["draws"], BLOCKS))
    contrasts = _contrasts(passed, groups, draws)
    return {
        "study": SPEC["study"],
        "scope": SPEC["scope"],
        "primary": SPEC["measurement"]["primary"],
        "seeds": list(CONFIG["seeds"]),
        "bootstrap": deepcopy(cfg),
        "arms": arms,
        "per_seed": per_seed,
        "readers": readers,
        "copy": {"audit": audit, "arms": reference},
        "neither": _neither(groups["neither"], paths, views),
        "interventions": _interventions(routes["attention"], views, groups, passed["attention"], draws),
        "contrasts": contrasts,
        "limits": list(SPEC["limits"]),
        **_gate(arms, per_seed, contrasts, audit),
    }
