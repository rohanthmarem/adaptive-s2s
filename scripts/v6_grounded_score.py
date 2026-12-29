import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts import v6_grounded_data as data
from scripts import v6_reversal_metrics as metrics


PLAN = Path(__file__).resolve().parents[1] / "experiments/encoder_v6/grounded_scoring_plan.json"
SPEC = json.loads(PLAN.read_bytes())
SEEDS = SPEC["inputs"]["seeds"]
ROWS = SPEC["inputs"]["rows"]
SLICES = SPEC["measurement"]["slices"]
PRIMARY = SPEC["measurement"]["primary"]
BLOCKS = SPEC["measurement"]["groups"]
MODES = {"cross": "cross", "override": "override", "no_cue": "no_tag"}


def _decisions(scores):
    if not isinstance(scores, dict) or set(scores) != set(SEEDS):
        raise ValueError("Expected all nine sealed prediction arms")
    decisions = {}
    for name, count in SEEDS.items():
        matrix = scores[name]
        if (
            type(matrix) is not np.ndarray or matrix.dtype != np.float32
            or matrix.shape != (count, ROWS) or not np.isfinite(matrix).all()
        ):
            raise ValueError(f"Invalid prediction matrix for {name}")
        decisions[name] = matrix > 0
    return decisions


def _layout(keys):
    buckets = defaultdict(list)
    for i, key in enumerate(keys):
        if key.mode not in MODES or key.slice not in SLICES or key.block not in range(BLOCKS):
            raise ValueError("Unknown evaluation cell")
        buckets[key.slice, key.block, MODES[key.mode]].append(i)
    groups, slices = {}, {}
    binary = (False, True)
    cross = set(itertools.product((0, 1), binary, data.CUES))
    absent = set(itertools.product((0, 1), binary, (None,)))
    overrides = set(itertools.product(binary, data.CUES, binary))
    for name in SLICES:
        groups[name] = []
        modes = {mode: [] for mode in MODES.values()}
        for block in range(BLOCKS):
            for mode in modes:
                indices = buckets[name, block, mode]
                items = [keys[i] for i in indices]
                if not items and mode != "cross":
                    continue
                if mode == "override":
                    found = {(k.reverse, k.cue, k.permission) for k in items}
                    expected = overrides
                    if len({k.phrasing for k in items}) != 1:
                        raise ValueError("Unmatched override wording")
                else:
                    found = {(k.phrasing, k.reverse, k.cue) for k in items}
                    expected = cross if mode == "cross" else absent
                if found != expected or len(items) != len(expected):
                    raise ValueError("Incomplete or duplicated counterfactual group")
                modes[mode].extend(indices)
                if mode == "cross":
                    groups[name].append(indices)
        if {kind: len(rows) for kind, rows in modes.items()} != SPEC["measurement"]["rows_per_slice"]:
            raise ValueError("Incomplete development slice")
        slices[name] = {mode: np.asarray(rows) for mode, rows in modes.items()}
    pooled = {mode: np.concatenate([s[mode] for s in slices.values()]) for mode in MODES.values()}
    return pooled | {"all": np.arange(ROWS), "slices": slices}, groups


def _render(prompts, keys):
    facts = np.zeros((ROWS, 2), bool)
    strict = np.zeros_like(facts)
    for i, (prompt, key) in enumerate(zip(prompts, keys, strict=True)):
        try:
            source = data.saved_fact(prompt)
        except ValueError:
            continue
        for action, ask in enumerate((False, True)):
            try:
                reply = data.utter(source, ask)
            except ValueError:
                continue
            verdict = metrics.judge(reply, key.fact, key.permission)
            facts[i, action] = source == key.fact and source in reply and verdict["fact"]
            strict[i, action] = facts[i, action] and verdict["correct"] and ask == key.permission
    return facts, strict


def _summaries(layout, measure):
    return {
        name: _summaries(value, measure) if isinstance(value, dict) else measure(value)
        for name, value in layout.items()
    }


def _mean(values):
    if isinstance(values[0], dict):
        return {key: _mean([v[key] for v in values]) for key in values[0]}
    return None if None in values else sum(values) / len(values)


def _arm(actions, facts, passed, targets, layout, groups):
    wins = {name: passed[:, indices].all(axis=2) for name, indices in groups.items()}
    seeds = []
    for i in range(len(actions)):
        def measure(rows):
            return {
                "rows": len(rows),
                "ask": int(actions[i, rows].sum()),
                "correct_action": int((actions[i, rows] == targets[rows]).sum()),
                "facts": int(facts[i, rows].sum()),
                "strict": int(passed[i, rows].sum()),
                "accuracy": float(passed[i, rows].mean()),
            }

        result = _summaries(layout, measure)
        for name in SLICES:
            result["slices"][name].update(groups=BLOCKS, wins=int(wins[name][i].sum()))
        seeds.append(result)
    thirds = {name: flags.sum(0) * (3 // len(actions)) for name, flags in wins.items()}
    return {"per_seed": seeds, "mean": _mean(seeds)}, thirds


def _swap(actions, passed, layout):
    changed = actions["attention"] != actions["swapped"]
    seeds = []
    for i in range(len(changed)):
        def measure(rows):
            eligible = passed["attention"][i, rows]
            n = int(eligible.sum())
            flips = int((eligible & changed[i, rows]).sum())
            return {
                "rows": len(rows),
                "flips_all": int(changed[i, rows].sum()),
                "original_correct": n,
                "flips": flips,
                "flip_rate": flips / n if n else None,
                "retained_correct": int((eligible & passed["swapped"][i, rows]).sum()),
            }

        seeds.append(_summaries(layout, measure))
    return {"per_seed": seeds, "mean": _mean(seeds)}


def _contrast(left, right, draws):
    gap = left - right
    low, high = np.quantile(gap[draws].sum(1), [0.025, 0.975], method="linear")
    return {
        "wins": int((gap > 0).sum()),
        "losses": int((gap < 0).sum()),
        "ties": int((gap == 0).sum()),
        "delta": int(gap.sum()) / 3,
        "low": float(low) / 3,
        "high": float(high) / 3,
    }


def _comparisons(thirds):
    cfg = SPEC["bootstrap"]
    rng = np.random.Generator(np.random.PCG64(cfg["seed"]))
    draws = rng.integers(BLOCKS, size=(cfg["draws"], BLOCKS))
    contrasts = {
        name: {
            arm: _contrast(thirds["attention"][name], values[name], draws)
            for arm, values in thirds.items() if arm != "attention"
        }
        for name in SLICES
    }
    drops = {
        arm: {
            f"{left}_minus_{right}": _contrast(values[left], values[right], draws)
            for left, right in cfg["slice_drops"]
        }
        for arm, values in thirds.items()
    }
    return contrasts, drops


def _gate(arms, primary):
    thresholds = SPEC["gate"]
    attention = arms["attention"]
    mean = attention["mean"]
    checks = {
        "mean_wins": mean["slices"][PRIMARY]["wins"] >= thresholds["minimum_mean_wins"],
        "each_seed": all(
            seed["slices"][PRIMARY]["wins"] >= thresholds["minimum_each_seed_wins"]
            for seed in attention["per_seed"]
        ),
        "override": mean["override"]["accuracy"] >= thresholds["minimum_override_mean_strict_accuracy_all_slices"],
        "no_tag": mean["no_tag"]["accuracy"] >= thresholds["minimum_no_tag_mean_strict_accuracy_all_slices"],
        "copy": all(arm["mean"]["all"]["facts"] == ROWS for arm in arms.values()),
    }
    for name in thresholds["positive_lower_vs"]:
        checks["positive_vs_" + name] = primary[name]["low"] > 0
    passed = all(checks.values())
    beats_mean = primary["mean"]["low"] > 0
    return {
        "checks": checks,
        "passed": passed,
        "beats_mean": beats_mean,
        "stricter_passed": passed and beats_mean,
    }


def evaluate(scores):
    actions = _decisions(scores)
    prompts, keys = data.blind(), data.dev_key()
    if len(prompts) != ROWS or len(keys) != ROWS:
        raise ValueError("Incomplete local evaluation set")
    layout, groups = _layout(keys)
    copied, strict = _render(prompts, keys)
    targets = np.array([key.permission for key in keys], bool)
    arms, passed, thirds = {}, {}, {}
    for name, choices in actions.items():
        indices = np.arange(ROWS), choices.astype(np.int8)
        passed[name] = strict[indices]
        arms[name], thirds[name] = _arm(choices, copied[indices], passed[name], targets, layout, groups)
    contrasts, drops = _comparisons(thirds)
    return {
        "study": SPEC["study"],
        "scope": SPEC["scope"],
        "promotion": SPEC["promotion"],
        "primary": PRIMARY,
        "bootstrap": {
            "blocks": BLOCKS,
            "draws": SPEC["bootstrap"]["draws"],
            "seed": SPEC["bootstrap"]["seed"],
            "interval": SPEC["bootstrap"]["interval"],
            "units": "mean_strict_group_wins_out_of_12",
        },
        "arms": arms,
        "swap": _swap(actions, passed, layout),
        "contrasts": contrasts,
        "drops": drops,
        **_gate(arms, contrasts[PRIMARY]),
    }
