from collections import Counter, defaultdict
from itertools import product
from statistics import fmean

from scripts.reasoning_gain_store import check
from scripts.reasoning_reply_sets_blind import ACTIONS, HYPOTHESES, POLICY, join
from scripts.reasoning_reply_sets_data import CODES, verify_group


ARMS = ("hard_acoustic", "full_pair_swap", "forced_exact", "forced_projected", "text_bypass")
LEVELS = ("distinct_valid", "both_supported", "distinct_action", "both_specific", "strict")
EPS = 1e-6


def _slots(a, b):
    forced = tuple(CODES.index(r["label"]) if r["label"] in CODES else None for r in (a, b))
    return {
        "hard_acoustic": (a["code"], b["code"]),
        "full_pair_swap": (b["code"], a["code"]),
        "forced_exact": None if None in forced else forced,
        "forced_projected": tuple(0 if k is None else k for k in forced),
        "text_bypass": (4, 4),
    }


def _pair(left, right, a, b):
    x, y = left["grade"], right["grade"]
    valid = left["valid"] and right["valid"]
    conflict = left["conflict"] or right["conflict"]
    facts = x["facts"] == y["facts"] == "supported"
    known = valid and not conflict and x["action"] in ACTIONS and y["action"] in ACTIONS
    same_text = left["text"] == right["text"]
    distinct = left["text"].strip() != right["text"].strip()
    same_act = x["action"] == y["action"]
    own = (x["fit"][a], y["fit"][b])
    other = (x["fit"][b], y["fit"][a])
    uncertain = None in (*own, *other)
    tie = any(own_fit is not None and own_fit == other_fit for own_fit, other_fit in zip(own, other, strict=True))
    supported = valid and facts and not conflict
    different = supported and distinct and known and not same_act
    useful = supported and own == (2, 2)
    return {
        "valid": valid, "conflict": conflict, "fact_failure": valid and not facts,
        "fact_uncertain": "uncertain" in (x["facts"], y["facts"]),
        "action_unknown": x["action"] not in ACTIONS or y["action"] not in ACTIONS,
        "same_text": same_text, "same_action": known and same_act,
        "changed_action": known and not same_act, "tie": tie, "unknown_fit": uncertain,
        "distinct_valid": valid and distinct, "both_supported": supported and distinct,
        "distinct_action": different, "both_specific": different and useful,
        "strict": different and useful and not uncertain and not tie,
        "invariant_action": useful and known and same_act,
        "invariant_exact": useful and known and same_act and same_text,
    }


def _overlap(rows, refs, a, b):
    from scripts.v6_translate_metrics import chrf

    def margin(row, own, alternate):
        return 100 * (chrf(row["text"], refs[own]) - chrf(row["text"], refs[alternate]))

    gaps = [margin(row, a, b) if row["valid"] else None for row in rows]
    output = {}
    for i, j in product(range(5), repeat=2):
        x, y = gaps[i], gaps[j]
        valid = x is not None and y is not None
        output[i, j] = {
            "both": valid and x > EPS and y < -EPS,
            "tie": valid and (abs(x) <= EPS or abs(y) <= EPS),
            "valid": valid,
        }
    return output


def _coverage(table, n):
    candidates = [table[i, j] for i, j in product(range(n), repeat=2)]
    return {key: any(row[key] for row in candidates) for key in LEVELS}


def _macro(rows, group, metric):
    values = defaultdict(list)
    for row in rows:
        values[row[group]].append(metric(row))
    return {"groups": len(values), "mean": fmean(fmean(x) for x in values.values()) if values else None}


def _arm(rows, name):
    available = [r for r in rows if r["arms"][name] is not None]
    contrasts = [r for r in rows if r["policy"] == "contrast"]
    fixed = [r for r in rows if r["policy"] == "invariant"]

    def hit(row):
        result = row["arms"][name]
        return bool(result and result["strict"])

    def total(cohort, key):
        return sum(bool(r["arms"][name] and r["arms"][name][key]) for r in cohort)

    return {
        "unavailable": len(rows) - len(available),
        "all_pairs": {k: total(rows, k) for k in (
            "valid", "same_text", "same_action", "fact_failure", "fact_uncertain",
            "conflict", "tie", "unknown_fit", "action_unknown",
        )},
        "contrast": {
            "n": len(contrasts), "hits": sum(map(hit, contrasts)),
            "unavailable": sum(r["arms"][name] is None for r in contrasts),
            "counts": {k: total(contrasts, k) for k in (
                *LEVELS, "valid", "tie", "unknown_fit", "conflict", "fact_failure", "action_unknown",
            )},
            "macro": {key: _macro(contrasts, key, hit) for key in ("scene", "actor", "cell")},
        },
        "invariant": {"n": len(fixed)} | {
            k: total(fixed, k) for k in (
                "valid", "invariant_action", "invariant_exact", "changed_action", "fact_failure", "conflict",
            )
        },
    }


def _best_shared(cells, weights):
    if not weights:
        return None
    terms = []
    for cell, count in weights.items():
        _, a, b = cell
        good = {slot for slot, item in cells[cell]["table"].items() if item["strict"] and max(slot) < 4}
        terms.append((HYPOTHESES.index(a), HYPOTHESES.index(b), good, count))
    return max(
        sum(count for i, j, good, count in terms if (mapping[i], mapping[j]) in good)
        for mapping in product(range(4), repeat=len(HYPOTHESES))
    )


def _diagnose(rows, cells):
    contrasts = [r for r in rows if r["policy"] == "contrast"]
    outcome = Counter()
    comparisons = defaultdict(Counter)
    for r in contrasts:
        hard = r["arms"]["hard_acoustic"]["strict"]
        forced = r["arms"]["forced_exact"]
        for name, other in r["arms"].items():
            if name != "hard_acoustic":
                key = "unavailable" if other is None else (
                    "both" if hard and other["strict"] else "hard_only" if hard else
                    "other_only" if other["strict"] else "neither"
                )
                comparisons[name][key] += 1
        if hard:
            outcome["routed_success"] += 1
        elif not r["four"]["strict"]:
            miss = next(k for k in LEVELS if not r["four"][k])
            outcome["missing_" + miss] += 1
        elif forced is None:
            outcome["available_no_exact_code"] += 1
        elif not forced["strict"]:
            outcome["available_exact_failed"] += 1
        else:
            outcome["exact_success_lost_by_router"] += 1
    check(sum(outcome.values()) == len(contrasts), "Miss accounting")
    weights = Counter(r["cell"] for r in contrasts)
    summary = {
        "contrast_n": len(contrasts),
        "route_collisions": sum(r["collision"] for r in contrasts),
        "outcomes": dict(outcome),
        "hard_vs": {name: dict(c) for name, c in comparisons.items()},
        "optimistic_train_best_shared_codes": _best_shared(cells, weights),
    }
    for family in ("four", "five"):
        summary[family] = {
            "raw_distinct_valid_all": sum(r[family]["distinct_valid"] for r in rows),
            "graded_contrast_ceiling": {k: sum(r[family][k] for r in contrasts) for k in LEVELS},
        }
    return summary


def _references(rows):
    arms = {}
    for name in ARMS:
        results = [r["lexical"][r["slots"][name]] for r in rows if r["slots"][name] is not None]
        arms[name] = {"unavailable": len(rows) - len(results)} | {
            key: sum(result[key] for result in results) for key in ("valid", "both", "tie")
        }
    return {
        "arms": arms, "n": len(rows),
        "oracle_both": {
            n: sum(any(v["both"] for k, v in row["lexical"].items() if max(k) < n) for row in rows)
            for n in (4, 5)
        },
    }


def summarize(panel, pairs, policies, candidates, references, guard):
    cells = {}
    rows = []
    selections = {}
    reuse = 0
    for first, second in pairs:
        guard()
        x, y = panel["clips"][first], panel["clips"][second]
        if y["label"] == "neutral" or (x["label"] != "neutral" and y["label"] < x["label"]):
            first, second = second, first
            x, y = y, x
        i, a, b = x["scene"], x["label"], y["label"]
        check(
            first != second and i == y["scene"] and x["actor"] == y["actor"] and a != b
            and all(type(r["code"]) is int and 0 <= r["code"] < 4 for r in (x, y)),
            "Pair identity",
        )
        cell = (i, a, b)
        slots = _slots(x, y)
        for take, code in zip((first, second), slots["hard_acoustic"], strict=True):
            reuse += int(take in selections)
            check(selections.setdefault(take, (i, code)) == (i, code), "Repeated take drift")
        if cell not in cells:
            table = {
                (u, v): _pair(candidates[i][u], candidates[i][v], a, b)
                for u, v in product(range(5), repeat=2)
            }
            cells[cell] = {
                "table": table, "policy": policies[i]["|".join(sorted((a, b)))],
                "four": _coverage(table, 4), "five": _coverage(table, 5),
                "lexical": _overlap(candidates[i], panel["scenes"][i]["references"], a, b) if references else None,
            }
        context = cells[cell]
        arms = {key: context["table"][slot] if slot is not None else None for key, slot in slots.items()}
        check(
            not arms["text_bypass"]["strict"] and not (
                arms["full_pair_swap"]["strict"] and arms["hard_acoustic"]["strict"]
            ),
            "Impossible strict pairing",
        )
        rows.append({
            "cell": cell, "scene": i, "actor": x["actor"], "slots": slots, "arms": arms,
            "collision": x["code"] == y["code"], **context,
        })
    report = {
        "n": len(rows), "situations": len({r["scene"] for r in rows}), "actors": len({r["actor"] for r in rows}),
        "distinct_takes": len(selections), "identical_take_reuses": reuse, "unique_situation_pairs": len(cells),
        "policy_counts": {k: sum(r["policy"] == k for r in rows) for k in POLICY},
        "unique_policy_counts": {k: sum(cell["policy"] == k for cell in cells.values()) for k in POLICY},
        "arms": {arm: _arm(rows, arm) for arm in ARMS},
        "bounds_and_misses": _diagnose(rows, cells),
    }
    if references:
        report["authored_reference_chrf_only"] = _references(rows)
    return report


def score(panel, generated, validated, references, guard):
    for i, (scene, group) in enumerate(zip(panel["scenes"], generated, strict=True)):
        verify_group(group, i, scene["prompt"])
    policies, candidates, audit = join(panel["secret"], generated, validated)
    raw = [item for row in generated for item in row["replies"]]
    return {
        "assessment_kind": validated["reviewer"]["kind"], "exploratory_only": True,
        "independent_replication": False, "reliability": audit,
        "generated_slots": len(raw), "invalid": sum(not item["valid"] for item in raw),
        "capped": sum(item["capped"] for item in raw), "malformed": sum(item["malformed"] for item in raw),
        "primary": summarize(panel, panel["primary"], policies, candidates, references, guard),
        "secondary": summarize(panel, panel["secondary"], policies, candidates, references, guard),
    }
