import hashlib
import json
from pathlib import Path

import numpy as np

from scripts import v6_choice_report as speech
from scripts import v6_grounded_score as grounded
from scripts import v6_rule_transfer_score as transfer
from scripts import v6_scope_inputs as scope


PLAN = scope.PLAN.with_name("scope_evaluation_plan.json")
SPEC = json.loads(PLAN.read_bytes())
PREVIOUS = {
    "attention": "p43_attention", "mean": "p43_mean", "shuffled": "p43_shuffled",
    "reader": "p44_reader", "reader_shuffled": "p44_reader_shuffled", "base": "base",
}
REFERENCE = PREVIOUS["attention"]
ARCHIVES = {"p43": "grounded", "p44": "rule_transfer", "p45": "choice"}


def _validate(margins):
    if not isinstance(margins, dict) or margins.keys() != SPEC["rows"].keys():
        raise ValueError("Expected all four frozen panels")
    for panel, size in SPEC["rows"].items():
        arms = margins[panel]
        if not isinstance(arms, dict) or arms.keys() != SPEC["arms"].keys():
            raise ValueError(f"Missing or unexpected {panel} reader")
        for name, seeds in SPEC["arms"].items():
            a = arms[name]
            if (
                type(a) is not np.ndarray or a.dtype != np.float32
                or a.shape != (seeds, size) or not np.isfinite(a).all()
            ):
                raise ValueError(f"Invalid {panel} {name} margins")


def _frozen():
    scope.sha(PLAN)
    archives = {PLAN.with_name(name + "_validation.json"): k for k, name in ARCHIVES.items()}
    saved = {}
    for name, expected in SPEC["git_blobs"].items():
        path = Path(name)
        raw = path.read_bytes()
        if hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != expected:
            raise ValueError(f"Changed frozen file {name}")
        if path in archives:
            saved[archives[path]] = json.loads(raw)
    if saved.keys() != ARCHIVES.keys():
        raise ValueError("Unpinned validation report")
    return saved


def _match(actual, expected, label):
    if actual != expected:
        raise ValueError(f"Frozen aggregate mismatch for {label}")


def _gate(criteria):
    return {"passed": all(criteria.values()), "criteria": criteria}


def _paired(current, prior, width):
    gap = np.asarray(current) - np.asarray(prior)
    return {
        "wins": int((gap > 0).sum()), "losses": int((gap < 0).sum()),
        "ties": int((gap == 0).sum()), "delta": float(gap.sum() / (gap.size * width)),
    }


def _topics(scores, valid, grid, target):
    actions = (scores.mean(0, dtype=np.float32) > 0).astype(np.int8)
    selected = np.where(valid[np.arange(len(actions)), actions], actions, -1)[grid]
    tagged = selected[..., :2]
    views = {
        "oracle": tagged, "raw_no_tag": selected[..., 2:3], "ingress_neutral": selected[..., :1],
        "words_swapped": tagged[:, :, ::-1], "swapped": tagged[..., ::-1],
    }
    return {name: (value == target).all(axis=(2, 3)).sum(1).tolist() for name, value in views.items()}


def _scope(scores):
    cfg = SPEC["p48"]
    prompts, keys = scope.data.blind(), scope.data.dev_key()
    grid = scope._grid(keys, prompts)[:, :16]
    target = np.array([k.permission for k in keys])[grid[..., :2]]
    valid = scope._copy(prompts, keys)
    arms = {}
    for name, values in scores.items():
        grade = scope.evaluate(values)
        mean = grade["ensemble"]
        topics = _topics(values, valid, grid, target)
        for view, counts in topics.items():
            _match(sum(counts), mean[view]["strict4"]["wins"], f"P48 {name} {view}")
        arms[name] = {
            "oracle": mean["oracle"], "fallback": mean["fallback"],
            "ties": mean["ties"], "invalid": mean["invalid"],
            "strict4_by_topic": topics["oracle"],
            "per_seed": {
                key: [s["oracle"][key]["wins"] for s in grade["per_seed"]] for key in cfg["per_seed"]
            },
            "controls": {
                k: {m: mean[k][m] for m in ("strict4", "checkerboard", "joint8")} for k in cfg["controls"]
            },
        }
        if name == "attention":
            control_topics = {k: topics[k] for k in cfg["controls"]}
            audit = grade["copy"]
    current = arms["attention"]
    oracle = current["oracle"]
    others = {k: arms[k]["strict4_by_topic"] for k in cfg["comparators"]} | control_topics
    paired = {k: _paired(current["strict4_by_topic"], other, 16) for k, other in others.items()}
    gate = cfg["gate"]
    checks = {
        "strict4": min(oracle["strict4"]["wins"], *current["per_seed"]["strict4"])
        >= gate["ensemble_and_each_seed_strict4_min_of_128"],
        "joint8": oracle["joint8"]["wins"] >= gate["ensemble_joint8_min_of_64"],
        "exception": oracle["exception"]["rate"] >= gate["exception_row_fraction_min"],
        "copy": audit["valid"] == audit["surfaces"],
        "topics": paired[REFERENCE]["wins"] >= gate["topic_pairs_strictly_ahead_of_p43_attention_min_of_8"],
        **{"above_" + k: v["delta"] > 0 for k, v in paired.items()},
    }
    return {"copy": audit, "arms": arms, "paired": paired}, _gate(checks)


def _counts(values, width):
    counts = values.sum(axis=1).tolist()
    n = values.shape[1] * width
    mean = sum(counts) / len(counts)
    return {"n": n, "per_seed": counts, "mean": mean, "rate": mean / n}


def _retention(events, primary, secondary):
    arms = {name: {} for name in events}
    paired = {}
    for mode, baseline in events[REFERENCE].items():
        width = baseline.shape[2]
        units = {"rows": width, "blocks": 1}
        totals = {}
        for name, modes in events.items():
            hits = modes[mode].sum(axis=2)
            tallies = {"rows": hits, "blocks": hits == width}
            arms[name][mode] = {k: _counts(v, units[k]) for k, v in tallies.items()}
            totals[name] = {k: v.sum(0) * (3 // len(v)) for k, v in tallies.items()}
        paired[mode] = {
            k: _paired(totals["attention"][k], totals[REFERENCE][k], 3 * unit)
            for k, unit in units.items()
        }
    checks = {
        "primary_blocks": paired[primary]["blocks"]["delta"] >= 0,
        **{k + "_rows": paired[k]["rows"]["delta"] >= 0 for k in (primary, *secondary)},
    }
    return {"primary": primary, "arms": arms, "paired_vs_p43_attention": paired}, _gate(checks)


def _p43(scores, saved):
    prompts, keys = grounded.data.blind(), grounded.data.dev_key()
    layout, groups = grounded._layout(keys)
    copied, strict = grounded._render(prompts, keys)
    targets = np.asarray([k.permission for k in keys])
    indices = {k: np.asarray(v) for k, v in groups.items()}
    for name, group, size in (("raw_missing", "no_tag", (4, 16)), ("override", "override", (2, 32))):
        rows = layout[group]
        blocks = sorted({keys[i].block for i in rows})
        indices[name] = np.array([[i for i in rows if keys[i].block == b] for b in blocks])
        if indices[name].shape != size:
            raise ValueError("Unexpected P43 repeated control blocks")
    events = {}
    expected = {PREVIOUS[k]: k for k in SPEC["replay"]["p43"]}
    for name, values in scores.items():
        actions = values > 0
        choice = np.arange(len(keys)), actions.astype(np.int8)
        passed = strict[choice]
        if name in expected:
            old = expected[name]
            result, _ = grounded._arm(actions, copied[choice], passed, targets, layout, groups)
            _match(result, saved["result"]["arms"][old], f"P43 {old}")
        events[name] = {k: passed[:, rows] for k, rows in indices.items()}
    return _retention(events, "both", ("raw_missing", "override"))


def _p44(scores, saved):
    prompts, keys = transfer.data.blind(), transfer.data.dev_key()
    groups = transfer._layout(keys)
    copied, valid, audit = transfer._surfaces(prompts, keys)
    _match(audit, saved["result"]["copy"], "P44 copy")
    targets = np.asarray([k.permission for k in keys])
    fix = scope.transfer.lookup(prompts)["fallback"]
    if not np.array_equal(targets[fix], targets):
        raise ValueError("Neutral twins do not preserve missing targets")
    expected = {v: k for k, v in PREVIOUS.items()}
    absent = {REFERENCE: "learned_absence", "p44_reader": "reader_absence"}
    events = {}
    for name, values in scores.items():
        events[name] = {}
        for mode, matrix, previous in (("ingress", values[:, fix], expected), ("raw", values, absent)):
            actions = matrix > 0
            choice = np.arange(len(keys)), actions.astype(np.int8)
            passed = valid[choice] & (actions == targets)
            if name in previous:
                old = previous[name]
                result, _ = transfer._arm(matrix, actions, copied[choice], passed, targets, groups)
                _match(result, saved["result"]["arms"][old], f"P44 {old}")
            if mode == "ingress":
                for k in ("cross", "override"):
                    events[name][k] = passed[:, groups[k]]
            for k in ("missing", "missing_override"):
                events[name][mode + "_" + k] = passed[:, groups[k]]
    return _retention(events, "cross", ("override", "ingress_missing", "ingress_missing_override"))


def _p45(scores, saved):
    routes, modal, identity = speech.read_inputs()
    _match(identity, saved["speech"], "P45 speech")
    prior = {k: scores[PREVIOUS[k]] for k in SPEC["replay"]["p45"]}
    previous = speech.grade(prior, routes, modal)
    for key, value in previous.items():
        _match(value, saved[key], f"P45 {key}")
    grade = speech.grade(scores, routes, modal)
    result = grade["result"]
    observed = result["scorers"]["attention"]["encoders"]["gated"]
    arms = {}
    for name, report in result["scorers"].items():
        gated = report["encoders"]["gated"]
        arms[name] = {
            "oracle": report["reference"]["oracle"]["metrics"],
            "gated": gated["observed"]["metrics"],
            "gated_abstained": gated["observed"]["abstained"],
            "strict4_by_encoder": {
                k: v["observed"]["metrics"]["strict4"]["rate"] for k, v in report["encoders"].items()
            },
            "fallback": {k: v["all"] for k, v in report["fallback"].items()},
        }
    comparisons = grade["paired"]
    checks = grade["gate"]["checks"] | {
        "above_p43_attention": comparisons["scorers"][REFERENCE]["strict4"]["low"] > 0,
    }
    return {
        "actors": result["actors"], "copy": result["copy"], "arms": arms,
        "routes": {k: v["all"] for k, v in result["routes"].items()},
        "speech_selection": identity["selection"], "listener_check": grade["listener_check"],
        "intervals": observed["intervals"], "contrasts": observed["contrasts"],
        "paired": comparisons, "original_gate": grade["gate"],
    }, _gate(checks)


def evaluate(margins):
    _validate(margins)
    saved = _frozen()
    result = {
        "study": SPEC["study"], "promotion": False, "seeds": list(SPEC["seeds"]),
        "checks": {}, "replay": {}, "limits": list(SPEC["limits"]),
    }
    for panel, scorer in (("p43", _p43), ("p44", _p44), ("p45", _p45)):
        result[panel], result["checks"][panel] = scorer(margins[panel], saved[panel])
        result["replay"][panel] = list(SPEC["replay"][panel])
    result["p48"], result["checks"]["p48"] = _scope(margins["p48"])
    return result
