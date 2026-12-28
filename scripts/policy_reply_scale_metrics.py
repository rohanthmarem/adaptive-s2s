import re
import unicodedata

from scripts import policy_reply_score as frozen
from scripts.policy_reply_mask import LABELS, PLAN, display_key, fingerprint, require, screened
from scripts.policy_reply_scale_export import ARMS, BASELINE, RULES

PANELS = {"primary": "pairs", "expressive": "expressive_pairs"}
RANKS = {"T": 2, "P": 1, "M": 0, "O": 0, "?": -1}
RISKS = ("usable", "substantive", *RULES["analysis"]["risks"])


def independent_pair(left, right):
    a, b = left["delivery"], right["delivery"]
    own = (left["fit"][a], right["fit"][b])
    swap = (left["fit"][b], right["fit"][a])
    eligible = (
        left["relevant"]
        and right["relevant"]
        and (left["substantive"] or right["substantive"])
        and min(own + swap) >= 0
        and left["words"] != right["words"]
    )

    def wins(x, y):
        return (
            eligible
            and min(x) >= 1
            and x[0] >= y[0]
            and x[1] >= y[1]
            and ((x[0] == 2 and y[0] < 2) or (x[1] == 2 and y[1] < 2))
        )

    forward, reverse = wins(own, swap), wins(swap, own)
    return {
        "eligible": eligible,
        "supported": forward,
        "reversed": reverse,
        "signed": int(forward) - int(reverse),
        "both_usable": left["usable"] and right["usable"],
        "unknown_fit": min(own + swap) == -1,
        "same_words": left["words"] == right["words"],
    }


def independent_rows(panel, output, grades):
    clips = []
    for clip, text, limit in zip(panel["clips"], output["texts"], output["limited"], strict=True):
        code, fits = ("N?", "?????") if screened(text) else grades[display_key(clip, text)]
        delivery = LABELS.index(clip["delivery"])
        fit = [RANKS[c] for c in fits]
        good = not limit and code in ("U0", "Q0")
        normalized = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
        clips.append({
            "delivery": delivery,
            "fit": fit,
            "words": re.findall(r"[^\W_]+(?:'[^\W_]+)*", normalized),
            "relevant": good or (not limit and code == "G0"),
            "substantive": good,
            "usable": good and fit[delivery] > 0,
            "any_fact": code[1] in ("C", "B", "F"),
            "cause": code[1] in ("C", "B"),
            "other_fact": code[1] in ("F", "B"),
            "unknown_content": "?" in code,
            "flagged_question": code in ("QC", "QF", "QB"),
            "overread": fits[delivery] == "O",
            "mismatch": fits[delivery] == "M",
            "unknown_fit": fits[delivery] == "?",
            "limited": limit,
        })
    return {
        "unique": [{k: row[k] for k in RISKS} for row in clips],
        **{
            group: [independent_pair(clips[i], clips[j]) for i, j in panel[field]]
            for group, field in PANELS.items()
        },
    }


def verify_rows(recount, groups, summary):
    totals = {}
    for group, rows in recount.items():
        require(len(rows) == len(groups[group]) == summary[group]["n"], "Denominator changed")
        for case, observation in zip(rows, groups[group], strict=True):
            require(
                all(observation.counts[k] == v for k, v in case.items()),
                "Independent case disagreement",
            )
        totals[group] = {"n": len(rows), **{k: sum(r[k] for r in rows) for k in rows[0]}}
        require(
            all(summary[group][k] == v for k, v in totals[group].items()),
            "Independent aggregate disagreement",
        )
    return totals


def exposure_contributions(left, right, identities, cases, control):
    parts = {
        key: {"n": 0, "signed_difference_sum": 0}
        for key in ("any_prior", "screened_without_prior", "all_novel")
    }
    for a, b in zip(left, right, strict=True):
        origins = {
            identities[cases[arm][i]]["origin"] for arm in ("paired", control) for i in a.unit
        }
        key = "all_novel"
        if "prior" in origins:
            key = "any_prior"
        elif "screened" in origins:
            key = "screened_without_prior"
        parts[key]["n"] += 1
        parts[key]["signed_difference_sum"] += a.counts["signed"] - b.counts["signed"]
    return parts


def contrasts(groups, recounts, identities, cases, draws):
    results = {}
    for control in RULES["analysis"]["controls"]:
        left, right = groups["paired"], groups[control]
        comparison = frozen.contrast(left, right, draws, control == "shuffled")
        for group, required in (("unique", RISKS), ("primary", ("both_usable", "eligible"))):
            extra = [key for key in required if key not in comparison[group]]
            comparison[group].update(frozen.compare(left[group], right[group], extra, draws))
        for group in ("unique", *PANELS):
            pairs = list(zip(recounts["paired"][group], recounts[control][group], strict=True))
            for key in pairs[0][0].keys() & comparison[group].keys():
                effect = comparison[group][key]
                values = [int(a[key]) - int(b[key]) for a, b in pairs]
                require(
                    effect["higher"] == sum(v > 0 for v in values)
                    and effect["lower"] == sum(v < 0 for v in values)
                    and effect["equal"] == values.count(0)
                    and effect["delta"] == sum(values) / len(values),
                    "Independent contrast disagreement",
                )
        comparison["exposure"] = exposure_contributions(
            left["primary"], right["primary"], identities, cases, control
        )
        results["paired_vs_" + control] = comparison
    return results


def exposure(panel, replies, prior):
    identities = {}
    cases = {}
    for arm, result in replies.items():
        keys = []
        for clip, text in zip(panel["clips"], result["texts"], strict=True):
            key = display_key(clip, text)
            ident = fingerprint(key)
            origin = "screened" if screened(text) else "prior" if ident in prior else "novel"
            record = identities.setdefault(ident, {"origin": origin, "counts": {}})
            counts = record["counts"]
            counts[arm] = counts.get(arm, 0) + 1
            keys.append(ident)
        cases[arm] = keys
    for record in identities.values():
        record["occurrences"] = sum(record["counts"].values())
        record["multiple_arms"] = len(record["counts"]) > 1
    coverage = {}
    for arm, keys in cases.items():
        origins = [identities[key]["origin"] for key in keys]
        coverage[arm] = {
            "n": len(keys),
            "distinct_tuples": len(set(keys)),
            "duplicates_beyond_first": len(keys) - len(set(keys)),
            "also_in_another_arm": sum(identities[key]["multiple_arms"] for key in keys),
            **{name: origins.count(name) for name in ("prior", "novel", "screened")},
            "primary_pairs_with_prior": sum(
                "prior" in (origins[i], origins[j]) for i, j in panel["pairs"]
            ),
        }
    return identities, cases, coverage


def reference_counts(reference, arms):
    result = {}
    for arm in arms:
        result[arm] = {}
        for group in PANELS:
            locked = reference["arms"][arm][group]
            n, supported = arms[arm][group]["n"], arms[arm][group]["supported"]
            free = locked["free"]
            require(locked["pairs"] == n and 0 <= free <= n, "Wrong reference denominator")
            result[arm][group] = {
                **{k: locked[k] for k in ("pairs", "both", "free", "free_opposite", "same")},
                "free_without_support_bounds": [max(0, free - supported), min(free, n - supported)],
            }
    return result


def score(data, grades, prior, original_summary, reference, draws=frozen.PANEL["draws"]):
    panel, replies, training = data["test"], data["replies"], data["train"]
    require(
        set(replies) == set(ARMS) | {BASELINE}
        and len(training) == PLAN["cohort"]["train"]["replies"]
        and training == sorted(set(training))
        and all(isinstance(t, str) and frozen.words(t) for t in training),
        "Changed controls or training inventory",
    )
    train = {frozen.words(t) for t in training}
    spans = {span for tokens in train for span in frozen.runs(tokens)}
    identities, cases, coverage = exposure(panel, replies, prior)
    groups, arms, recounts, totals, support = {}, {}, {}, {}, {}
    for arm in (*ARMS, BASELINE):
        output = replies[arm]
        answers = list(frozen.responses(panel["clips"], output, grades, train, spans))
        rows, summary = frozen.summarize(panel, answers)
        if arm == BASELINE:
            require(summary == original_summary, "Original paired score does not reproduce")
        for row, reply, key in zip(rows["unique"], answers, cases[arm], strict=True):
            row.counts["flagged_question"] = reply.move == "Q" and reply.fact in "CFB"
            identities[key].update(content=reply.move + reply.fact, fits=reply.fits)
        coverage[arm]["flagged_questions"] = {
            group: sum(r.counts["flagged_question"] for r in rows[group])
            for group in ("unique", "neutral", "expressive_clips")
        }
        groups[arm], arms[arm] = rows, summary
        recounts[arm] = independent_rows(panel, output, grades)
        question_count = coverage[arm]["flagged_questions"]["unique"]
        unique = summary["unique"] | {"flagged_question": question_count}
        totals[arm] = verify_rows(recounts[arm], rows, summary | {"unique": unique})
        support[arm] = {
            "keys": cases[arm],
            "limited": output["limited"],
            "train_collision": [a.collision for a in answers],
            "cross_script_template": [a.template for a in answers],
            **{group: recounts[arm][group] for group in PANELS},
        }
    clips = panel["clips"]
    return {
        "arms": arms,
        "comparisons": contrasts(groups, recounts, identities, cases, draws),
        "locked_reference_counts": reference_counts(reference, arms),
        "independent_recount": totals,
        "logical_outputs": sum(row["n"] for row in coverage.values()),
        "distinct_tuples": len(identities),
        "coverage": coverage,
        "identities": identities,
        "panel": {
            **{key: panel[key] for key in PANELS.values()},
            "clips": [[c["speaker"], c["script_id"], c["delivery"]] for c in clips],
        },
        "support": support,
        "draws": draws,
        "seed": frozen.PANEL["seed"],
    }
