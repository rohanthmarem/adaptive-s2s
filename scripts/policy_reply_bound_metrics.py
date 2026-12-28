from collections import Counter, defaultdict
from statistics import fmean

from scripts import policy_reply_lora_metrics as comparisons
from scripts import policy_reply_scale as history
from scripts import policy_reply_scale_metrics as checks
from scripts import policy_reply_score as frozen
from scripts import policy_reply_small_metrics as previous
from scripts.policy_reply_bound import ANALYSIS, ARMS
from scripts.policy_reply_mask import (
    LABELS,
    PHASES,
    PLAN,
    display_key,
    fingerprint,
    require,
    screened,
    validate_codes,
    validate_panel,
)

SOURCES = ("original", "scale", "large", "small", "novel", "screened")
CLIP_FIELDS = (
    *previous.CLIP_FIELDS, "clean_action", "clean_question", "generic", "attuned",
    "usable_attuned", "repeated_context_words", "usable_without_repeats",
)
PAIR_FIELDS = (
    *previous.PAIR_FIELDS, "both_usable_distinct", "signed_both_substantive",
    "both_usable_without_repeats", "signed_without_repeats",
)
FIELDS = previous.FIELDS | {"unique": CLIP_FIELDS, **dict.fromkeys(checks.PANELS, PAIR_FIELDS)}


def clip_measures(clips, texts, grades, groups, recount):
    clusters = defaultdict(list)
    keys = []
    for clip, text, row in zip(clips, texts, groups["unique"], strict=True):
        clusters[row.script, frozen.words(text)].append(row.counts)
        keys.append((*display_key(clip, text)[:2], comparisons.tokens(text)))
    frequencies = Counter(keys)
    require(len(clusters) == len(frequencies), "Context or normalization mismatch")
    for clip, text, row, key, check in zip(
        clips, texts, groups["unique"], keys, recount["unique"], strict=True,
    ):
        counts = row.counts
        repeated = len(clusters[row.script, frozen.words(text)]) > 1
        counts.update(
            clean_action=counts["substantive"] and counts["useful_move"],
            clean_question=counts["substantive"] and counts["focused_question"],
            usable_attuned=counts["usable"] and counts["attuned"],
            repeated_context_words=repeated,
            usable_without_repeats=counts["usable"] and not repeated,
        )
        code, fits = ("N?", "?????") if screened(text) else grades[display_key(clip, text)]
        fit = fits[LABELS.index(clip["delivery"])]
        check.update(
            clean_action=code == "U0" and not check["limited"],
            clean_question=code == "Q0" and not check["limited"],
            generic=code[0] == "G",
            attuned=fit == "T",
            usable_attuned=fit == "T" and check["substantive"],
            repeated_context_words=frequencies[key] > 1,
            usable_without_repeats=frequencies[key] == 1 and check["usable"],
        )
        require(
            int(counts["clean_action"]) + int(counts["clean_question"]) == counts["substantive"],
            "Clean actions and questions did not partition progress",
        )
    return {
        "n": len(clusters),
        "largest_cluster": max(map(len, clusters.values())),
        **{
            field: fmean(fmean(row[field] for row in cluster) for cluster in clusters.values())
            for field in CLIP_FIELDS
        },
    }


def pair_measures(panel, groups, recount):
    for group, field in checks.PANELS.items():
        for (i, j), row, check in zip(panel[field], groups[group], recount[group], strict=True):
            left, right = (groups["unique"][idx].counts for idx in (i, j))
            repeated = left["repeated_context_words"] or right["repeated_context_words"]
            progress = left["substantive"] and right["substantive"]
            case = row.counts
            case.update(
                both_usable_distinct=case["both_usable"] and not case["same_words"],
                signed_both_substantive=case["signed"] if progress else 0,
                both_usable_without_repeats=case["both_usable"] and not repeated,
                signed_without_repeats=0 if repeated else case["signed"],
            )
            clips = [recount["unique"][idx] for idx in (i, j)]
            unique = all(not clip["repeated_context_words"] for clip in clips)
            check.update(
                both_usable_distinct=not check["same_words"] and all(c["usable"] for c in clips),
                signed_both_substantive=check["signed"] * all(c["substantive"] for c in clips),
                both_usable_without_repeats=all(c["usable_without_repeats"] for c in clips),
                signed_without_repeats=check["signed"] * unique,
            )


def measurements(panel, output, grades, training, train, spans, units):
    rows, recount, totals, _ = previous.arm_rows(panel, output, grades, training, train, spans)
    totals["equal_context_words"] = clip_measures(
        panel["clips"], output["texts"], grades, rows, recount,
    )
    pair_measures(panel, rows, recount)
    totals.update({name: frozen.totals(group) for name, group in rows.items()})
    totals["by_delivery"] = frozen.by(rows["unique"], "delivery")
    totals["strata"] = previous.stratified(rows, units)
    verified = checks.verify_rows(recount, rows, totals)
    require(
        all(totals[name]["n"] == count for name, count in ANALYSIS["panels"].items()),
        "Incomplete repeated-response analysis",
    )
    return rows, recount, totals, verified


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
        changes = Counter(2 - int(same[i]) - int(same[j]) for i, j in panel[field])
        result[group] = {
            "same_words_both": changes[0],
            "changed_words_one": changes[1],
            "changed_words_both": changes[2],
        }
        require(sum(result[group].values()) == len(panel[field]), "Incomplete pair overlap")
    return result


def reuse_breakdown(rows, keys, identities):
    fields = ("substantive", "usable", "usable_attuned", "any_fact", "overread", "limited")
    result = {}
    for origin in ("prior", "screened", "novel"):
        subset = [
            row.counts for row, key in zip(rows, keys, strict=True)
            if identities[key]["origin"] == origin
        ]
        result[origin] = {"n": len(subset), **{k: sum(d[k] for d in subset) for k in fields}}
    require(
        sum(item["n"] for item in result.values()) == len(rows)
        and all(sum(item[k] for item in result.values()) == sum(r.counts[k] for r in rows)
                for k in fields),
        "Grade-source contributions changed",
    )
    return result


def fidelity(panel, output, archived, current, earlier):
    agreement = overlap(output, archived, panel)
    protected = ("substantive", "usable", "any_fact", "overread", "unknown_content", "unknown_fit")
    matched = 0
    for i, (row, old) in enumerate(zip(current["unique"], earlier["unique"], strict=True)):
        if all(output[k][i] == archived[k][i] for k in ("texts", "limited")):
            require(all(row[k] == old[k] for k in protected), "Exact prior grade replay changed")
            matched += 1
    require(matched == agreement["exact_and_limit"], "Inconsistent exact replay count")
    return agreement | {"identical_semantic_replays": matched}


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
                for group, keys in FIELDS.items()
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
        rows, recount, totals, confirmed = measurements(
            panel, replies[arm], grades, training, train, spans, units,
        )
        totals["by_exposure"] = reuse_breakdown(rows["unique"], cases[arm], identities)
        groups[arm], independent[arm] = rows, recount
        summaries[arm], verified[arm] = totals, confirmed
    effects = contrasts(
        panel, replies, groups, independent, identities, cases, units, settings["draws"],
    )
    replay = {}
    for arm, before in ANALYSIS["replay"].items():
        reference = evidence.historical_outputs[before]
        original, repeated, _, _ = previous.arm_rows(
            panel, reference, evidence.past, training, train, spans,
        )
        replay[arm] = fidelity(panel, replies[arm], reference, independent[arm], repeated) | {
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
