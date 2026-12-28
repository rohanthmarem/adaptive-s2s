from collections import Counter

from scripts import policy_reply_lora_metrics as inherited
from scripts import policy_reply_scale as prior
from scripts import policy_reply_scale_metrics as checks
from scripts import policy_reply_score as frozen
from scripts.policy_reply_mask import PLAN, fingerprint, require, validate_panel
from scripts.policy_reply_small import RULES

ANALYSIS = RULES["analysis"]
ARMS = tuple(ANALYSIS["arms"])
BASE = "base_paired"
SOURCES = ("original", "scale", "large", "novel", "screened")
PAIR_FIELDS = (*inherited.PAIRS, "eligible_tie", "same_words", "unknown_fit", "limited")
CLIP_FIELDS = ("substantive", "appropriate", "usable", *ANALYSIS["risks"])
FIELDS = {
    "primary": PAIR_FIELDS,
    "expressive": PAIR_FIELDS,
    "unique": CLIP_FIELDS,
    "neutral": ("overread", "appropriate", "usable", "unknown_fit"),
    "expressive_clips": ("overread", "appropriate", "usable", "unknown_fit"),
}


def coverage(panel, replies, origins):
    reused = {fingerprint(key): source for key, source in origins.items()}
    require(
        len(reused) == len(origins) and set(reused.values()) <= set(SOURCES[:3]),
        "Unknown grading source",
    )
    identities, cases, arms = checks.exposure(panel, replies, set(reused))

    def source(key):
        return reused.get(key, identities[key]["origin"])

    def counts(keys):
        result = Counter(map(source, keys))
        require(sum(result.values()) == len(keys) and set(result) <= set(SOURCES), "Source gap")
        return {name: result[name] for name in SOURCES}

    for arm, keys in cases.items():
        arms[arm]["grading_source"] = counts(keys)
        arms[arm]["distinct_by_source"] = counts(set(keys))
        if arm == BASE:
            require(
                all(source(k) in ("original", "screened") for k in keys),
                "Baseline not covered by the original grades",
            )
    return identities, cases, {
        "logical_outputs": sum(record["n"] for record in arms.values()),
        "distinct_tuples": len(identities),
        "distinct_by_source": counts(identities),
        "coverage": arms,
    }


def arm_rows(panel, output, grades, training, train, spans, baseline=None):
    answers = list(frozen.responses(panel["clips"], output, grades, train, spans))
    groups, summary = frozen.summarize(panel, answers)
    if baseline is not None:
        require(summary == baseline, "Own original paired arm did not reproduce")
    recount, collisions, templates = inherited.independent(panel, output, grades, training)
    require(
        collisions == [reply.collision for reply in answers]
        and templates == [reply.template for reply in answers],
        "Collision or template disagreement",
    )
    for observation, reply, check in zip(groups["unique"], answers, recount["unique"], strict=True):
        observation.counts.update(
            flagged_question=reply.move == "Q" and reply.fact in "CFB",
            appropriate=reply.at(reply.delivery) in "TP",
        )
        check["appropriate"] = not (check["overread"] or check["mismatch"] or check["unknown_fit"])
        require(check["usable"] == (check["substantive"] and check["appropriate"]), "Usability")
    for group, field in checks.PANELS.items():
        for case, (i, j) in zip(recount[group], panel[field], strict=True):
            case["eligible_tie"] = case["eligible"] and not case["signed"]
            case["limited"] = any(output["limited"][k] for k in (i, j))
    totals = {name: frozen.totals(rows) for name, rows in groups.items()}
    verified = checks.verify_rows(recount, groups, totals)
    for group, n in ANALYSIS["panels"].items():
        stats = totals[group]
        require(n == stats["n"], "Incomplete panel")
        if group in checks.PANELS:
            require(
                stats["supported"] + stats["reversed"] + stats["zero"] == n
                and stats["signed"] == stats["supported"] - stats["reversed"]
                and stats["eligible"] == stats["eligible_tie"] + n - stats["zero"],
                "Pair direction accounting failed",
            )
        else:
            require(
                stats["appropriate"] + stats["unknown_fit"] + stats["overread"]
                + stats["mismatch"] == n,
                "Delivery fit accounting failed",
            )
    totals["by_delivery"] = frozen.by(groups["unique"], "delivery")
    totals["distinct_word_sequences"] = summary["distinct_word_sequences"]
    return groups, recount, totals, verified


def strata(panel):
    clips = panel["clips"]
    result = {}
    for feature, prefix, count in (
        ("speaker", "actor", ANALYSIS["actors"]),
        ("script_id", "script", ANALYSIS["scripts"]),
    ):
        levels = sorted({c[feature] for c in clips})
        require(len(levels) == count, "Unexpected matched units")
        result[prefix] = {}
        for index, value in enumerate(levels, 1):
            units = {"unique": [i for i, c in enumerate(clips) if c[feature] == value]}
            for group, field in checks.PANELS.items():
                units[group] = [
                    k for k, (i, _) in enumerate(panel[field]) if clips[i][feature] == value
                ]
            result[prefix][f"{prefix}_{index:02d}"] = units
        for group in ("unique", *checks.PANELS):
            indices = [i for entry in result[prefix].values() for i in entry[group]]
            require(sorted(indices) == list(range(ANALYSIS["panels"][group])), "Stratum gap")
    return result


def stratified(groups, unit_map):
    fields = {
        "unique": CLIP_FIELDS,
        "primary": ("supported", "reversed", "signed", "eligible", "both_usable"),
        "expressive": ("supported", "reversed", "signed", "eligible", "both_usable"),
    }
    result = {}
    for dimension, units in unit_map.items():
        result[dimension] = {}
        for name, indices in units.items():
            by_panel = {}
            for group, keys in fields.items():
                selected = [groups[group][i].counts for i in indices[group]]
                by_panel[group] = {
                    "n": len(selected),
                    **{key: sum(int(row[key]) for row in selected) for key in keys},
                }
            result[dimension][name] = by_panel
    return result


def transitions(a, b):
    counts = Counter((x["signed"], y["signed"]) for x, y in zip(a, b, strict=True))
    matrix = [[counts[x, y] for y in (-1, 0, 1)] for x in (-1, 0, 1)]
    require(sum(map(sum, matrix)) == len(a), "Unrecognized assignment")
    return matrix


def contrasts(groups, independent, identities, cases, unit_map, draws):
    result = {}
    for control in ANALYSIS["contrasts"]:
        left, right = groups["paired"], groups[control]
        a, b = independent["paired"], independent[control]
        matched = {
            name: inherited.compare_rows(
                left[name], right[name], a[name], b[name], keys, draws,
            )
            for name, keys in FIELDS.items()
        }
        for name in checks.PANELS:
            matched[name]["signed_transitions_paired_rows_control_columns_minus_zero_plus"] = (
                transitions(a[name], b[name])
            )
        if control in ANALYSIS["leave_one_script_out"]:
            excluded = {}
            for script, strata_ids in unit_map["script"].items():
                omit = set(strata_ids["primary"])
                rows = [
                    [row for i, row in enumerate(group["primary"]) if i not in omit]
                    for group in (left, right, a, b)
                ]
                excluded[script] = inherited.compare_rows(*rows, ("signed", "supported"), draws)
            matched["without_script"] = excluded
        parts = checks.exposure_contributions(
            left["primary"], right["primary"], identities, cases, control,
        )
        n = matched["primary"]["n"]
        require(
            sum(row["n"] for row in parts.values()) == n
            and sum(row["signed_difference_sum"] for row in parts.values()) / n
            == matched["primary"]["signed"]["delta"],
            "Exposure delta disagreement",
        )
        matched["exposure"] = parts
        result[f"paired_vs_{control}"] = matched
    return result


def score(data, grades, origins, baseline):
    panel, replies, training = data["test"], data["replies"], data["train"]
    validate_panel(panel, PLAN["cohort"]["test"])
    settings = ANALYSIS["pointwise_actor_bootstrap"]
    require(
        set(replies) == set(ARMS) and set(ANALYSIS["contrasts"]) == set(ARMS) - {"paired"}
        and all(frozen.PANEL[k] == v for k, v in settings.items())
        and isinstance(baseline, dict)
        and training == sorted(set(training))
        and len(training) == PLAN["cohort"]["train"]["replies"]
        and all(isinstance(t, str) and frozen.words(t) for t in training),
        "Unexpected study inputs or bootstrap",
    )
    keys, _ = prior.partition(data, {})
    require(origins.keys() <= grades.keys() == set(keys), "Missing, unused or ungraded tuple")
    identities, cases, report = coverage(panel, replies, origins)
    require(report["logical_outputs"] == ANALYSIS["logical_outputs"], "Incomplete outputs")
    unit_map = strata(panel)
    train = {frozen.words(t) for t in training}
    spans = {span for words in train for span in frozen.runs(words)}
    groups, independent, arms, totals = {}, {}, {}, {}
    for arm in ARMS:
        groups[arm], independent[arm], arms[arm], totals[arm] = arm_rows(
            panel, replies[arm], grades, training, train, spans,
            baseline if arm == BASE else None,
        )
        arms[arm]["strata"] = stratified(groups[arm], unit_map)
        if arm in ANALYSIS["text_invariant"]:
            for name in checks.PANELS:
                section = arms[arm][name]
                require(section["same_words"] == section["n"], "Text-only control varied")
    effects = contrasts(groups, independent, identities, cases, unit_map, settings["draws"])
    return {
        **report,
        "arms": arms,
        "independent_recount": totals,
        "comparisons": effects,
        **settings,
    }
