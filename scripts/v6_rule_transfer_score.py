import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts import v6_reversal_metrics as metrics
from scripts import v6_rule_transfer_data as data


PLAN = Path(__file__).resolve().parents[1] / "experiments/encoder_v6/rule_transfer_scoring_plan.json"
SPEC = json.loads(PLAN.read_bytes())
PROTOCOL = json.loads(PLAN.with_name(SPEC["protocol"]).read_bytes())
INPUT = PROTOCOL["inference"]
MEASURE = PROTOCOL["measurement"]
BLOCKS = MEASURE["blocks"]
STYLES = MEASURE["styles"]
ROWS = INPUT["prompts"]
SEEDS = len(INPUT["seeds"])
WIDTHS = SPEC["measurement"]["rows_per_block"]


def _decisions(scores):
    if not isinstance(scores, dict) or set(scores) != set(INPUT["evaluate"]):
        raise ValueError("Expected the complete set of mapped P44 prediction arms")
    actions = {}
    for name in INPUT["evaluate"]:
        matrix = scores[name]
        count = 1 if name in SPEC["inputs"]["singletons"] else SEEDS
        if (
            type(matrix) is not np.ndarray or matrix.dtype != np.float32
            or matrix.shape != (count, ROWS) or not np.isfinite(matrix).all()
        ):
            raise ValueError(f"Invalid score matrix for {name}")
        actions[name] = matrix > 0
    return actions


def _clusters():
    members = [[] for _ in range(STYLES)]
    for block in range(BLOCKS):
        style = data.style_for(block)
        if type(style) is not int or style not in range(STYLES):
            raise ValueError("Unknown P44 style cluster")
        members[style].append(block)
    if any(len(group) != MEASURE["clustersize"] for group in members):
        raise ValueError("Unbalanced P44 style clusters")
    return np.asarray(members)


def _layout(keys):
    binary = (False, True)
    tagged = data.CUES
    expected = {
        "cross": set(itertools.product((0, 1), binary, tagged)),
        "missing": set(itertools.product((0, 1), binary, (None,))),
        "override": set(itertools.product(binary, tagged, binary)),
        "missing_override": set(itertools.product(binary, (None,), binary)),
    }
    buckets = defaultdict(dict)
    phrases, identities = defaultdict(set), defaultdict(set)
    for i, key in enumerate(keys):
        if (
            key.slice != "both" or type(key.block) is not int or key.block not in range(BLOCKS)
            or key.phrasing not in (0, 1) or type(key.reverse) is not bool or type(key.permission) is not bool
        ):
            raise ValueError("Invalid evaluation identity")
        if key.mode == "override":
            mode = "missing_override" if key.cue is None else "override"
            cell = key.reverse, key.cue, key.permission
            phrases[key.block].add(key.phrasing)
        else:
            mode = "missing" if key.cue is None else "cross"
            cell = key.phrasing, key.reverse, key.cue
            if key.mode != ("no_cue" if key.cue is None else "cross") or key.permission != (
                key.reverse ^ (key.cue == "sad")
            ):
                raise ValueError("Inconsistent crossing or neutral fallback label")
        identities[key.block].add((key.fact, key.number))
        group = buckets[mode, key.block]
        if cell not in expected[mode] or cell in group:
            raise ValueError("Unknown or repeated P44 cell")
        group[cell] = i

    groups = {}
    for mode, cells in expected.items():
        members = []
        for block in range(BLOCKS):
            found = buckets[mode, block]
            if found.keys() != cells or len(phrases[block]) != 1 or len(identities[block]) != 1:
                raise ValueError("Incomplete or inconsistent P44 block")
            members.append(list(found.values()))
        groups[mode] = np.asarray(members)
    groups["all"] = np.concatenate(tuple(groups.values()), axis=1)
    if {k: v.shape[1] for k, v in groups.items()} != WIDTHS or len({k.number for k in keys}) != BLOCKS:
        raise ValueError("Expected 48 distinct numbered blocks with 24 cells each")
    return groups


def _surfaces(prompts, keys):
    facts = np.zeros((ROWS, 2), bool)
    valid = np.zeros_like(facts)
    for i, (prompt, key) in enumerate(zip(prompts, keys, strict=True)):
        try:
            source = data.saved_fact(prompt)
        except ValueError:
            continue
        for column, permission in enumerate((False, True)):
            try:
                reply = data.utter(source, permission)
            except ValueError:
                continue
            verdict = metrics.judge(reply, key.fact, permission)
            facts[i, column] = source == key.fact and source in reply and verdict["fact"]
            valid[i, column] = facts[i, column] and verdict["correct"]
    audit = {
        "rows": ROWS,
        "surfaces": int(valid.size),
        "facts": int(facts.sum()),
        "valid": int(valid.sum()),
        "bad_blocks": sorted({keys[i].block for i in np.flatnonzero(~valid.all(1))}),
    }
    return facts, valid, audit


def _summary(seeds):
    mean = {}
    for mode, template in seeds[0].items():
        row = {}
        for field in template:
            values = [s[mode][field] for s in seeds]
            if field in ("rows", "blocks"):
                row[field] = values[0]
            elif None in values:
                row[field] = None
            else:
                row[field] = sum(values) / len(values)
        if "strict" in row:
            row["accuracy"] = row["strict"] / row["rows"]
            row["win_rate"] = row["wins"] / row["blocks"]
        mean[mode] = row
    return {"per_seed": seeds, "mean": mean}


def _arm(scores, actions, copied, passed, target, groups):
    seeds = [{} for _ in range(len(actions))]
    units, caveats = {}, {}
    for mode, index in groups.items():
        n = index.size
        hits = passed[:, index].sum(2)
        wins = hits == index.shape[1]
        units[mode] = {"rows": hits, "blocks": wins}
        caveats[mode] = {
            "any_seed": np.flatnonzero(~wins.all(0)).tolist(),
            "every_seed": np.flatnonzero(~wins.any(0)).tolist(),
        }
        for i, seed in enumerate(seeds):
            strict = int(hits[i].sum())
            complete = int(wins[i].sum())
            seed[mode] = {
                "rows": n,
                "ask": int(actions[i, index].sum()),
                "ties": int((scores[i, index] == 0).sum()),
                "correct_action": int((actions[i, index] == target[index]).sum()),
                "facts": int(copied[i, index].sum()),
                "strict": strict,
                "accuracy": strict / n,
                "blocks": BLOCKS,
                "wins": complete,
                "win_rate": complete / BLOCKS,
            }
    return _summary(seeds) | {"caveat_blocks": caveats}, units


def _swap(actions, passed, groups):
    changed = actions["attention"] != actions["swapped"]
    seeds = []
    for i in range(SEEDS):
        result = {}
        for mode, index in groups.items():
            eligible = passed["attention"][i, index]
            total = int(eligible.sum())
            flips = int((eligible & changed[i, index]).sum())
            result[mode] = {
                "rows": index.size,
                "flips_all": int(changed[i, index].sum()),
                "original_correct": total,
                "flips": flips,
                "flip_rate": flips / total if total else None,
                "retained_correct": int((eligible & passed["swapped"][i, index]).sum()),
            }
        seeds.append(result)
    return _summary(seeds)


def _contrast(left, right, width, clusters, draws):
    gap = left.sum(0) * (SEEDS // len(left)) - right.sum(0) * (SEEDS // len(right))
    denominator = SEEDS * BLOCKS * width
    style_totals = gap[clusters].sum(1)
    sample = style_totals[draws].sum(1)
    low, high = np.quantile(sample, [MEASURE["lower"], MEASURE["upper"]], method="linear")
    return {
        "wins": int((gap > 0).sum()),
        "losses": int((gap < 0).sum()),
        "ties": int((gap == 0).sum()),
        "delta": int(gap.sum()) / denominator,
        "low": float(low) / denominator,
        "high": float(high) / denominator,
    }


def _comparisons(units, reference, others, clusters, draws):
    return {
        mode: {
            other: {
                unit: _contrast(units[reference][mode][unit], units[other][mode][unit], width, clusters, draws)
                for unit, width in (("blocks", 1), ("rows", count))
            }
            for other in others
        }
        for mode, count in WIDTHS.items()
    }


def _gate(arms, contrasts, copy):
    cfg = PROTOCOL["gate"]
    attention = arms[cfg["arm"]]
    mean = attention["mean"]
    checks = {
        "average_blocks": mean["cross"]["wins"] >= cfg["average_blocks_min"],
        "each_seed": all(
            report["cross"]["wins"] >= cfg["each_seed_blocks_min"] for report in attention["per_seed"]
        ),
        "copy": copy["valid"] == copy["surfaces"],
    }
    for mode, minimum in cfg["strict_mean_min"].items():
        checks["strict_" + mode] = mean[mode]["accuracy"] >= minimum
    for other in cfg["positive_lower_crossing"]:
        checks["positive_cross_vs_" + other] = contrasts["cross"][other]["blocks"]["low"] > 0
    for other in cfg["positive_lower_missing"]:
        checks["positive_missing_vs_" + other] = contrasts["missing"][other]["rows"]["low"] > 0
    passed = all(checks.values())
    beats_reader = contrasts["cross"]["reader"]["blocks"]["low"] > 0
    return {
        "checks": checks,
        "passed": passed,
        "beats_reader": beats_reader,
        "language_specific_passed": passed and beats_reader,
        "promotion": False,
    }


def evaluate(scores):
    actions = _decisions(scores)
    clusters = _clusters()
    prompts, keys = data.blind(), data.dev_key()
    if len(keys) != ROWS or len(prompts) != ROWS:
        raise ValueError("Incomplete local P44 panel")
    groups = _layout(keys)
    facts, surfaces, audit = _surfaces(prompts, keys)
    target = np.asarray([k.permission for k in keys])
    arms, units, passed = {}, {}, {}
    for name, choices in actions.items():
        selection = np.arange(ROWS), choices.astype(np.int8)
        passed[name] = surfaces[selection] & (choices == target)
        arms[name], units[name] = _arm(scores[name], choices, facts[selection], passed[name], target, groups)

    rng = np.random.Generator(np.random.PCG64(MEASURE["seed"]))
    draws = rng.integers(STYLES, size=(MEASURE["draws"], STYLES))
    comparators = [arm for arm in actions if arm != "attention"]
    contrasts = _comparisons(units, "attention", comparators, clusters, draws)
    readers = _comparisons(units, "reader", SPEC["bootstrap"]["reader_descriptive_only"], clusters, draws)
    return {
        "study": SPEC["study"],
        "scope": PROTOCOL["scope"],
        "primary": "cross",
        "seeds": INPUT["seeds"],
        "bootstrap": {
            **{k: MEASURE[k] for k in ("blocks", "styles", "clustersize", "seed", "draws", "lower", "upper", "interval")},
            "units": {"blocks": "all_correct_block_fraction", "rows": "strict_row_fraction"},
            "direction": "reference_minus_comparator",
            "paired_counts": "sign_of_seed_mean_difference_by_block",
        },
        "copy": audit,
        "arms": arms,
        "swap": _swap(actions, passed, groups),
        "contrasts": contrasts,
        "reader_contrasts": readers,
        "limits": SPEC["limits"],
        **_gate(arms, contrasts, audit),
    }
