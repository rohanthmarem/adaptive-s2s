import re
import unicodedata
from collections import defaultdict

from scripts import policy_reply_scale_metrics as checks
from scripts import policy_reply_score as frozen
from scripts.policy_reply_lora_export import FROZEN, RULES
from scripts.policy_reply_mask import PLAN, display_key, require, screened

ANALYSIS = RULES["analysis"]
ARMS = tuple(ANALYSIS["arms"])
PAIRS = (
    "signed", "supported", "reversed", "both_usable", "eligible",
    "signed_without_collision", "signed_without_templates",
)
FIELDS = {
    "primary": PAIRS,
    "expressive": PAIRS,
    "unique": (*checks.RISKS, "echo"),
    "neutral": ("overread", "usable"),
    "expressive_clips": ("overread", "usable"),
}


def tokens(text):
    normalized = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return tuple(re.findall(r"[^\W_]+(?:'[^\W_]+)*", normalized))


def independent(panel, output, grades, training):
    counts = checks.independent_rows(panel, output, grades)
    inventory = {tokens(value) for value in training}
    spans = {row[i:i + 6] for row in inventory for i in range(len(row) - 5)}
    contexts = defaultdict(set)
    normalized = [tokens(text) for text in output["texts"]]
    for clip, row in zip(panel["clips"], normalized, strict=True):
        contexts[row].add(clip["script_id"])
    collisions = [
        row in inventory or any(row[i:i + 6] in spans for i in range(len(row) - 5))
        for row in normalized
    ]
    templates = [bool(row) and len(contexts[row]) > 1 for row in normalized]
    for clip, text, row in zip(panel["clips"], output["texts"], counts["unique"], strict=True):
        row["echo"] = not screened(text) and grades[display_key(clip, text)][0][0] == "E"
        group = "neutral" if clip["delivery"] == "neutral" else "expressive_clips"
        counts.setdefault(group, []).append(row)
    for name, field in checks.PANELS.items():
        for row, (i, j) in zip(counts[name], panel[field], strict=True):
            clean = 0 if collisions[i] or collisions[j] else row["signed"]
            row["signed_without_collision"] = clean
            row["signed_without_templates"] = 0 if templates[i] or templates[j] else clean
    return counts, collisions, templates


def compare_rows(left, right, a, b, keys, draws):
    result = frozen.compare(left, right, keys, draws)
    require(len(a) == len(b) == result["n"], "Contrast denominator mismatch")
    for key in keys:
        deltas = [int(x[key]) - int(y[key]) for x, y in zip(a, b, strict=True)]
        effect = result[key]
        require(
            effect["higher"] == sum(v > 0 for v in deltas)
            and effect["lower"] == sum(v < 0 for v in deltas)
            and effect["equal"] == deltas.count(0)
            and effect["delta"] == sum(deltas) / len(deltas),
            "Independent effect mismatch",
        )
    return result


def contrasts(groups, counts, identities, cases, draws):
    effects = {}
    for arm, controls in ANALYSIS["contrasts"].items():
        for control in controls:
            name = f"{arm}_vs_{control}"
            left, right = groups[arm], groups[control]
            a, b = counts[arm], counts[control]
            result = {
                group: compare_rows(left[group], right[group], a[group], b[group], keys, draws)
                for group, keys in FIELDS.items()
            }
            if name in ANALYSIS["leave_one_script_out"]:
                held = {}
                for script in sorted({r.script for r in left["primary"]}):
                    keep = [i for i, r in enumerate(left["primary"]) if r.script != script]
                    rows = [[group["primary"][i] for i in keep] for group in (left, right, a, b)]
                    held[script] = compare_rows(*rows, ("signed", "supported"), draws)
                result["without_script"] = held
            exposure = checks.exposure_contributions(
                left["primary"], right["primary"], identities,
                {"paired": cases[arm], "control": cases[control]}, "control",
            )
            n = result["primary"]["n"]
            require(
                sum(v["n"] for v in exposure.values()) == n
                and sum(v["signed_difference_sum"] for v in exposure.values()) / n
                == result["primary"]["signed"]["delta"],
                "Exposure decomposition failed",
            )
            result["exposure"] = exposure
            effects[name] = result
    return effects


def compile_arms(panel, replies, grades, prior, baseline, training):
    train = {frozen.words(text) for text in training}
    spans = {span for row in train for span in frozen.runs(row)}
    identities, cases, coverage = checks.exposure(panel, replies, prior)
    groups, summaries, recounts, totals, support = {}, {}, {}, {}, {}
    for arm in ARMS:
        output = replies[arm]
        answers = list(frozen.responses(panel["clips"], output, grades, train, spans))
        rows, summary = frozen.summarize(panel, answers)
        if arm in FROZEN:
            require(
                summary == baseline[arm] and not coverage[arm]["novel"],
                "Frozen grade drift or omitted prior tuple",
            )
        for row, reply, key in zip(rows["unique"], answers, cases[arm], strict=True):
            row.counts["flagged_question"] = reply.move == "Q" and reply.fact in "CFB"
            identities[key].update(content=reply.move + reply.fact, fits=reply.fits)
        for group in ("unique", "neutral", "expressive_clips"):
            summary[group]["flagged_question"] = sum(
                r.counts["flagged_question"] for r in rows[group]
            )
        if arm in RULES["release"]["text_invariant"]:
            require(
                all(summary[k]["same_words"] == summary[k]["n"] for k in checks.PANELS),
                "Nonconstant text intervention",
            )
        recount, collisions, templates = independent(panel, output, grades, training)
        require(
            collisions == [reply.collision for reply in answers]
            and templates == [reply.template for reply in answers],
            "Collision sensitivity mismatch",
        )
        totals[arm] = checks.verify_rows(recount, rows, summary)
        groups[arm], summaries[arm], recounts[arm] = rows, summary, recount
        support[arm] = {
            "keys": cases[arm],
            "limited": output["limited"],
            "train_collision": collisions,
            "cross_script_template": templates,
            **{k: recount[k] for k in checks.PANELS},
        }
    return groups, recounts, identities, cases, {
        "arms": summaries,
        "independent_recount": totals,
        "logical_outputs": sum(row["n"] for row in coverage.values()),
        "distinct_tuples": len(identities),
        "coverage": coverage,
        "identities": identities,
        "support": support,
    }


def score(data, grades, prior, baseline, reference):
    panel, replies, training = data["test"], data["replies"], data["train"]
    settings = ANALYSIS["pointwise_actor_bootstrap"]
    require(
        set(replies) == set(ARMS) and set(baseline) == set(FROZEN)
        and training == sorted(set(training))
        and len(training) == PLAN["cohort"]["train"]["replies"]
        and all(isinstance(t, str) and frozen.words(t) for t in training)
        and all(frozen.PANEL[k] == v for k, v in settings.items()),
        "Changed training inventory, arm set or actor bootstrap",
    )
    groups, counts, identities, cases, report = compile_arms(
        panel, replies, grades, prior, baseline, training,
    )
    require(
        report["logical_outputs"] == ANALYSIS["logical_outputs"]
        and all(
            record[k]["n"] == n for record in report["arms"].values()
            for k, n in ANALYSIS["panels"].items()
        ),
        "Changed registered denominator",
    )
    return {
        **report,
        "comparisons": contrasts(groups, counts, identities, cases, settings["draws"]),
        "locked_reference_counts": checks.reference_counts(reference, report["arms"]),
        **settings,
    }
