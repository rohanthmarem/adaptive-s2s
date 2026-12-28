from collections import Counter

from scripts import reasoning_binding_score as base
from scripts import reasoning_binding_wire as wire
from scripts import reasoning_records_wire as records

check = wire.check
ABSTAIN = ("abstain", "abstain")


def ablations(public, index):
    signs = records.shuffle(public)
    rows = {}
    for row in public:
        rows.setdefault(wire.context(row), {})[row["cue"]] = row["id"]
    for pair in rows.values():
        for arm in ("mute", "uniform"):
            check(index[pair[-1], arm] == index[pair[1], arm], "pace_leak")
        for cue, ident in pair.items():
            check(index[ident, "reversed"] == index[pair[-cue], "records"], "reverse_alignment")
            check(index[ident, "shuffle"] == index[pair[cue * signs[ident]], "records"], "shuffle_alignment")
            move = index[ident, "records"]
            check(index[ident, "absent"] == (move if move[1] == "text" else ABSTAIN), "missing_cue")
    return len(rows)


def memory(report, plan):
    c, explicit = report["counts"], report["by_kind"]["override"]
    n = c["accepted"] - explicit["accepted"]
    wrong = c["wrong_accepted"] - explicit["wrong_accepted"]
    supported = c["supported"] - c["overrides"]
    return records.selective(n, n - wrong, supported, c["unsupported_accepted"], plan)


def ranking(plan, labels, index, ranks):
    names = plan["comparisons"]
    check(type(ranks) is dict and set(ranks) == set(labels), "risk_rows")
    check(all(type(row) is dict and set(row) == set(names) for row in ranks.values()), "risk_columns")
    ranked = {}
    eligible = {ident for ident, label in labels.items() if label["kind"] != "override"}
    for arm in names:
        scored = []
        for ident, row in ranks.items():
            value = row[arm]
            if value is None:
                continue
            check(type(value) in (int, float) and 0 <= value <= 1, "rank_value")
            if ident in eligible:
                raw = index[ident, arm + "_raw"]
                check(raw[1] == "preference", "rank_eligibility")
                scored.append((-value, ident, raw != base.expected(labels[ident])))
        ranked[arm] = sorted(scored)
    curves = {}
    for arm in names[1:]:
        head = ranked["records"]
        comparator = ranked[arm]
        points = []
        for coverage in plan["calibration"]["risk_budgets"]:
            target = int(coverage * len(eligible))
            k = min(target, len(head), len(comparator))
            points.append(dict(target=target, compared=k, eligible=len(eligible),
                               errors=sum(v[2] for v in head[:k]), reference_errors=sum(v[2] for v in comparator[:k])))
        curves[arm] = points
    return curves


def paths(groups, index):
    counts = Counter()
    for rows in groups.values():
        if rows[0]["kind"] != "inverse":
            continue
        for v in (0, 1):
            for cue in (-1, 1):
                pair = [r for r in rows if r["cue"] == cue and r["variant"] == v]
                def both(arm):
                    return all(index[r["id"], arm] == base.expected(r) for r in pair)

                if not both("records_slot"):
                    reason = "slot"
                elif not both("records_raw"):
                    reason = "current"
                elif both("records"):
                    reason = "passed"
                elif both("records_gate_only"):
                    reason = "risk"
                elif both("records_slot_only"):
                    reason = "gate"
                else:
                    reason = "both"
                counts[reason] += 1
    return dict(counts)


def grade(plan, public, keys, predictions, ranks):
    index = wire.prediction_index(public, predictions, plan["arms"])
    _, labels, groups, families = records.split_key(public, keys, "dev", plan)
    checks = ablations(public, index)
    matched = ranking(plan, labels, index, ranks)
    neutral = {k: g for k, g in groups.items() if g[0]["kind"] != "override"}
    reports, passed = {}, {}
    for arm in plan["arms"]:
        report, solved = base.totals(neutral if arm.endswith("_slot") else groups, index, arm)
        counts = Counter(families[k] for k in solved)
        report["families"] = {k: counts[k] for k in plan["families"]}
        reports[arm], passed[arm] = report, solved
    pairs = {k: base.paired(passed["records"], passed[k]) for k in plan["comparisons"][1:]}
    raw_pairs = {k: base.paired(passed["records_raw"], passed[k + "_raw"]) for k in plan["comparisons"][1:]}
    measures = {k: memory(v, plan) for k, v in reports.items() if not k.endswith("_slot")}
    primary = reports["records"]
    limits = plan["outcomes"]
    required = limits["dev"]
    gates = {k: primary["solved"][k] >= required[k] for k in limits["group_gates"] if k in wire.KINDS}
    gates["family"] = min(primary["families"].values()) >= required["family"]
    gates["memory"] = measures["records"]["passed"]
    for k in ("unsupported_accepted", "missed_stop", "override_via_preference"):
        gates[k] = primary["counts"][k] == 0
    for k in ("records", "absent"):
        tally = reports[k]["by_kind"]["override"]
        gates[k + "_explicit"] = tally["correct"] == tally["rows"]
    for k in ("mute", "lexical", "latest", "uniform", "absent"):
        gates[k + "_shortcut"] = not passed[k]
    for k in limits["raw_required"]:
        tally = reports[k]["counts"]
        check(tally["fixed_cue_trials"] == 4 * plan["splits"]["dev"]["inverse"], "pair_coverage")
        gates[k + "_fixed"] = tally["fixed_cue_both_correct"] >= limits["fixed_pair_fraction"] * tally["fixed_cue_trials"]
    for k in ("replay", "links", "unlinked"):
        gates["beats_" + k] = pairs[k]["net"] >= required["min_wins_net"]
    raw = reports["records_raw"]["counts"]["fixed_cue_both_correct"]
    mechanism = {k: pairs[k]["net"] > 0 for k in ("opposite", "placebo")}
    for k in ("replay", "placebo"):
        delta = raw - reports[k + "_raw"]["counts"]["fixed_cue_both_correct"]
        mechanism[k + "_raw"] = delta >= limits["min_raw_net_over_replay"]
    return dict(arms=reports, paired=pairs, raw_paired=raw_pairs, memory=measures, matched_coverage=matched,
                diagnostic=paths(groups, index), cue_checks=checks, gates=gates, passed=all(gates.values()),
                contrast=mechanism, contrast_passed=all(mechanism.values()), prediction_pin=wire.pin(predictions),
                risk_pin=wire.pin(ranks), development_key_pin=wire.pin(keys))


def combined(report, metrics, plan):
    candidate = metrics["selection"]["records"]
    tests = {"behavior": report["passed"], "calibrated": candidate["passed"] and candidate["explicit_ok"],
             "parameters": metrics["fit"]["parameters"]["records"] <= plan["records"]["max_parameters"],
             "read_p95": metrics["cached"]["records"]["p95"] <= plan["runtime"]["cached_absolute_p95_max_ms"],
             "paired_p95": metrics["delta_ms"]["links"]["p95"] <= plan["runtime"]["cached_delta_p95_max_ms"]}
    audit = metrics["audit"]["records"]
    interventions = audit["counterfactual_edit_correct"] >= plan["audit"]["intervention_floor"]
    controls = audit["irrelevant_edit_correct"] >= plan["audit"]["decoy_floor"]
    return dict(gates=tests, passed=all(tests.values()), intervention=interventions, decoy=controls,
                mechanism_supported=all(tests.values()) and report["contrast_passed"] and interventions and controls)
