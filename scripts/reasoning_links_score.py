import argparse
import json
import sys
from collections import Counter
from itertools import product
from pathlib import Path

if __package__:
    from scripts import reasoning_binding_score as base
    from scripts import reasoning_binding_wire as wire
    from scripts import reasoning_links_wire as links
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import reasoning_binding_score as base
    import reasoning_binding_wire as wire
    import reasoning_links_wire as links

check = wire.check


def diagnostic(groups, index, arm):
    result = Counter(dict.fromkeys(("wrong_slot", "wrong_current", "gate_threshold", "slot_threshold",
                                    "both_thresholds", "survived"), 0))
    for group in groups.values():
        if group[0]["kind"] != "inverse":
            continue
        for variant, cue in product((0, 1), (-1, 1)):
            pair = [r for r in group if r["variant"] == variant and r["cue"] == cue]

            def correct(suffix):
                return all(index[r["id"], arm + suffix] == base.expected(r) for r in pair)

            slot, raw, selected = (correct(k) for k in ("_slot", "_raw", ""))
            gate_only, slot_only = correct("_gate_only"), correct("_slot_only")
            check((not raw or slot) and (not (gate_only or slot_only) or raw)
                  and selected == (gate_only and slot_only), "diagnostic_order")
            if not slot:
                result["wrong_slot"] += 1
            elif not raw:
                result["wrong_current"] += 1
            elif selected:
                result["survived"] += 1
            elif slot_only:
                result["gate_threshold"] += 1
            elif gate_only:
                result["slot_threshold"] += 1
            else:
                result["both_thresholds"] += 1
    return dict(result)


def ablation_check(rows, index):
    pairs = {}
    for r in rows:
        pairs.setdefault(wire.context(r), {})[r["cue"]] = r["id"]
    for pair in pairs.values():
        check(index[pair[-1], "mute"] == index[pair[1], "mute"], "mute_depends_on_pace")
        for sign in (-1, 1):
            check(index[pair[sign], "reversed"] == index[pair[-sign], "links"], "reverse_alignment")
    return len(pairs)


def grade(plan, split, rows, keys, predictions):
    check(split in ("dev", "held"), "grade_partition")
    index = wire.prediction_index(rows, predictions, plan["arms"])
    _, _, groups, families = links.split_key(rows, keys, split, plan)
    checks = ablation_check(rows, index)
    neutral = {k: v for k, v in groups.items() if v[0]["kind"] != "override"}
    reports, solved = {}, {}
    for arm in plan["arms"]:
        eligible = neutral if arm.endswith("_slot") else groups
        report, passed = base.totals(eligible, index, arm)
        counts = Counter(families[g] for g in passed)
        report["families"] = {k: counts[k] for k in plan["families"]}
        report["neutral_only"] = arm.endswith("_slot")
        reports[arm], solved[arm] = report, passed
    failure_path = {a: diagnostic(groups, index, a) for a in ("links", "binding")}
    primary = reports["links"]
    caps = plan["outcomes"][split]
    n = plan["splits"][split]["inverse"]
    paired = {}
    for control in ("binding", "unlinked", "nearest"):
        contrast = base.paired(solved["links"], solved[control])
        contrast["concordant_fail"] = n - len(solved["links"] | solved[control])
        paired[control] = contrast
    before_thresholds = {s: {c: base.paired(solved["links_" + s], solved[c + "_" + s])
                             for c in ("binding", "unlinked")} for s in ("slot", "raw")}
    gates = {k: primary["solved"][k] >= caps[k] for k in wire.KINDS}
    gates["families"] = min(primary["families"].values()) >= caps["family"]
    for name in ("unsupported_accepted", "override_via_preference", "missed_stop"):
        gates[name] = primary["counts"][name] == 0
    for name in ("mute", "latest"):
        gates[name + "_invariance"] = not solved[name]
    for arm in ("links", "links_raw", "links_slot"):
        counts = reports[arm]["counts"]
        check(counts["fixed_cue_trials"] == 4 * n, "pairs")
        gates[arm + "_fixed_swap"] = counts["fixed_cue_both_correct"] >= 3 * n

    def better(control):
        contrast = paired[control]
        return contrast["net"] >= caps["min_wins_net"] and contrast["two_sided_p"] <= caps.get("p_max", 1.)

    gates["beats_binding"] = better("binding")
    passed = all(gates.values())
    return dict(split=split, study=plan["study"], prompt_pin=wire.pin(rows), prediction_pin=wire.pin(predictions),
                key_pin=wire.pin(keys), protocol_pin=wire.pin(plan), arms=reports, paired=paired, passed=passed,
                gates=gates, fixed_cue_failure_path=failure_path, beats_unlinked=passed and better("unlinked"),
                pre_threshold_pairs=before_thresholds, pace_ablation_checks=checks)


def checked(path, digest):
    check(wire.DIGEST.fullmatch(digest) and path.is_file() and not path.is_symlink()
          and path.stat().st_size <= 2 ** 22, "file")
    data = path.read_bytes()
    check(wire.sha(data) == digest, "digest")
    return data


def grade_external(args):
    lock = wire.parse(checked(args.lock, args.lock_sha256))
    check(lock["split"] == "held" and lock["complete"] is True, "unlocked")
    plan = wire.parse(checked(args.protocol, lock["protocol"]))
    check(wire.sha(Path(__file__).read_bytes()) == lock["score"] and
          wire.sha(Path(wire.__file__).read_bytes()) == lock["wire"] and
          wire.sha(Path(base.__file__).read_bytes()) == lock["base_score"] and
          wire.sha(Path(links.__file__).read_bytes()) == lock["link_wire"], "evaluator_drift")
    rows = wire.lines(checked(args.public, lock["public"]))
    predictions = wire.lines(checked(args.predictions, lock["predictions"]))
    wire.public_index(rows, plan["splits"]["held"])
    wire.prediction_index(rows, predictions, plan["arms"])
    keys = wire.lines(checked(args.key, lock["key"]))
    result = grade(plan, "held", rows, keys, predictions)
    result["mechanism_supported"] = result["beats_unlinked"] and lock["dev_won_control"] is True
    return result


def main():
    parser = argparse.ArgumentParser()
    for name in ("public", "key", "protocol", "predictions", "lock"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--lock-sha256", required=True)
    try:
        result = grade_external(parser.parse_args())
    except Exception as exc:
        print(json.dumps({"ok": False, "code": str(exc) if isinstance(exc, wire.Rejected) else type(exc).__name__}))
        return 1
    print(json.dumps(result, allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
