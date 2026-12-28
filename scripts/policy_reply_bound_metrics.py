from collections import Counter

from scripts import policy_reply_lora_metrics as comparisons
from scripts import policy_reply_scale as history
from scripts import policy_reply_scale_metrics as checks
from scripts import policy_reply_score as frozen
from scripts import policy_reply_small_metrics as previous
from scripts.policy_reply_bound import ANALYSIS, ARMS
from scripts.policy_reply_mask import PHASES, PLAN, fingerprint, require, validate_codes, validate_panel

SOURCES = ("original", "scale", "large", "small", "novel", "screened")


def exposure(panel, replies, carried, origins):
    reused = {fingerprint(k): origins[k] for k in carried}
    require(
        len(reused) == len(carried) and set(reused.values()) <= set(SOURCES[:4]),
        "Unknown prior grade source",
    )
    identities, cases, coverage = checks.exposure(panel, replies, set(reused))

    def counts(keys):
        totals = Counter(reused.get(k, identities[k]["origin"]) for k in keys)
        require(set(totals) <= set(SOURCES), "Unknown exposure")
        return {name: totals[name] for name in SOURCES}

    for arm, keys in cases.items():
        coverage[arm]["grading_source"] = counts(keys)
        coverage[arm]["distinct_by_source"] = counts(set(keys))
    logical = sum(row["n"] for row in coverage.values())
    require(logical == ANALYSIS["logical_outputs"], "Lost output")
    return identities, cases, {
        "coverage": coverage,
        "logical_outputs": logical,
        "distinct_tuples": len(identities),
        "distinct_by_source": counts(identities),
    }


def overlap(left, right, panel):
    exact = [x == y for x, y in zip(left["texts"], right["texts"], strict=True)]
    same = [
        frozen.words(x) == frozen.words(y) for x, y in zip(left["texts"], right["texts"], strict=True)
    ]
    cap = [x != y for x, y in zip(left["limited"], right["limited"], strict=True)]
    result = {
        "n": len(exact),
        "exact_text": sum(exact),
        "exact_and_limit": sum(a and not b for a, b in zip(exact, cap, strict=True)),
        "limit_changes": sum(cap),
        "same_words": sum(same),
    }
    for group, field in checks.PANELS.items():
        result[group] = [
            sum(2 - int(same[i]) - int(same[j]) == count for i, j in panel[field])
            for count in range(3)
        ]
        require(sum(result[group]) == len(panel[field]), "Incomplete pair overlap")
    return result


def contrasts(panel, replies, groups, independent, identities, cases, units, draws):
    results = {}
    for arm, controls in ANALYSIS["contrasts"].items():
        for control in controls:
            left, right = groups[arm], groups[control]
            a, b = independent[arm], independent[control]
            matched = {
                group: comparisons.compare_rows(
                    left[group], right[group], a[group], b[group], keys, draws,
                )
                for group, keys in previous.FIELDS.items()
            }
            for group in checks.PANELS:
                matrix = previous.transitions(a[group], b[group])
                matched[group]["signed_transitions_left_rows_right_columns_minus_zero_plus"] = matrix
            matched["without_script"] = {}
            for script, strata in units["script"].items():
                drop = set(strata["primary"])
                keep = [
                    [row for i, row in enumerate(item["primary"]) if i not in drop]
                    for item in (left, right, a, b)
                ]
                matched["without_script"][script] = comparisons.compare_rows(
                    *keep, ("signed", "both_usable"), draws,
                )
            parts = checks.exposure_contributions(
                left["primary"], right["primary"], identities,
                {"paired": cases[arm], "other": cases[control]}, "other",
            )
            require(
                sum(row["n"] for row in parts.values()) == matched["primary"]["n"]
                and sum(row["signed_difference_sum"] for row in parts.values())
                / matched["primary"]["n"] == matched["primary"]["signed"]["delta"],
                "Exposure partition drift",
            )
            matched["exposure"] = parts
            matched["overlap"] = overlap(replies[arm], replies[control], panel)
            results[f"{arm}_vs_{control}"] = matched
    return results


def score(evidence, fresh):
    panel, replies, training = (evidence.data[k] for k in ("test", "replies", "train"))
    validate_panel(panel, PLAN["cohort"]["test"])
    settings = ANALYSIS["pointwise_actor_bootstrap"]
    require(
        set(replies) == set(ARMS) and evidence.past.keys() == evidence.origins.keys()
        and all(settings[k] == frozen.PANEL[k] for k in settings),
        "Unexpected panel, grade sources or bootstrap",
    )
    novel, carried = history.partition(evidence.data, evidence.past)
    require(fresh.keys() == set(novel), "Missing, unused or repeated grades")
    grades = carried | fresh
    for i, phase in enumerate(PHASES):
        validate_codes(grades, phase, {key: codes[i] for key, codes in grades.items()})
    identities, cases, report = exposure(panel, replies, carried, evidence.origins)
    units = previous.strata(panel)
    train = {frozen.words(t) for t in training}
    spans = {span for row in train for span in frozen.runs(row)}
    groups, independent, summaries, verified = {}, {}, {}, {}
    for arm in ARMS:
        rows, recount, totals, confirmed = previous.arm_rows(
            panel, replies[arm], grades, training, train, spans,
        )
        totals["strata"] = previous.stratified(rows, units)
        groups[arm], independent[arm] = rows, recount
        summaries[arm], verified[arm] = totals, confirmed
    effects = contrasts(
        panel, replies, groups, independent, identities, cases, units, settings["draws"],
    )
    replay = {}
    for arm, before in ANALYSIS["replay"].items():
        reference = evidence.reference[before]
        original, repeated, _, _ = previous.arm_rows(
            panel, reference, evidence.past, training, train, spans,
        )
        replay[arm] = overlap(replies[arm], reference, panel) | {
            "vs_p18": {
                group: comparisons.compare_rows(
                    groups[arm][group], original[group], independent[arm][group], repeated[group],
                    fields, settings["draws"],
                )
                for group, fields in (
                    ("unique", ("substantive", "usable", "any_fact", "overread")),
                    ("primary", ("signed", "both_usable")),
                )
            },
        }
    return {
        **report,
        **settings,
        "arms": summaries,
        "replay": replay,
        "independent_recount": verified,
        "comparisons": effects,
        "promotion": False,
    }
