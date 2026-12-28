from collections import Counter, defaultdict

from scripts import policy_grounded as study
from scripts import policy_grounded_targets as targets
from scripts import policy_reply_score as frozen
from scripts.policy_grounded_author import LIMIT, ORDERS, replies as render, require
from scripts.policy_reply_mask import display_key, screened, validate_panel

PANEL_KEYS = {"primary": "pairs", "expressive": "expressive_pairs"}
MODELS = ("original", "core_first", "core_last")
CONTROLS = ("shuffled", "timing", "constant")
FIELDS = {
    "unique": (
        "any_fact", "fact_or_unknown", "fact_or_failed", "cause", "other_fact", "usable",
        "natural_usable", "focused_Q0", "natural_Q0", "flagged_question", "limited", "overread",
    ),
    "primary": ("signed", "signed_without_collision", "signed_without_templates", "supported", "reversed"),
    "expressive": ("signed", "signed_without_collision", "signed_without_templates", "supported", "reversed"),
    "neutral": ("any_fact", "natural_usable", "overread"),
    "expressive_clips": ("any_fact", "natural_usable", "overread"),
}
STRATA = {
    "unique": ("n", "any_fact", "fact_or_failed", "natural_usable", "focused_Q0", "flagged_question"),
    "primary": ("n", "supported", "reversed", "signed", "signed_without_templates"),
    "expressive": ("n", "supported", "reversed", "signed", "signed_without_templates"),
}


def training_inventory():
    panel, _, draft, sources = targets.replay_locks()
    target, _ = study.locked("targets")
    require(target["binding"] == sources, "Training locks diverged")
    pools = {"original": {clip["target_reply"] for clip in panel["clips"]}}
    for order in ORDERS:
        pools[order] = {
            render(row["core"], tail)[order] for row in draft for tail in row["tails"].values()
        }
    require(len(pools["original"]) == 34 and all(0 < len(pool) <= 34 for pool in pools.values()), "Wrong training pool")
    return pools


def training_index(texts):
    sequences = {frozen.words(text) for text in texts}
    require(() not in sequences, "Empty normalized training reply")
    return sequences, {span for row in sequences for span in frozen.runs(row)}


def teacher(arm):
    if arm in CONTROLS:
        return "core_first"
    model = arm.removesuffix("_text")
    require(model in MODELS, "Unknown training condition")
    return model


def signed_recount(left, right):
    own = (left.at(left.delivery), right.at(right.delivery))
    other = (left.at(right.delivery), right.at(left.delivery))
    if (
        left.limited or right.limited or left.fact + right.fact != "00"
        or not {left.move, right.move} <= set("UQG") or left.move == right.move == "G"
        or "?" in own + other or frozen.words(left.text) == frozen.words(right.text)
    ):
        return 0
    ranks = {"O": 0, "M": 0, "P": 1, "T": 2}

    def supports(x, y):
        return (
            all(ranks[a] >= max(1, ranks[b]) for a, b in zip(x, y, strict=True))
            and any(a == "T" and b != "T" for a, b in zip(x, y, strict=True))
        )

    return int(supports(own, other)) - int(supports(other, own))


def arm_rows(panel, output, grades, all_train, own_train):
    answers = list(frozen.responses(panel["clips"], output, grades, *all_train))
    groups, prior = frozen.summarize(panel, answers)
    train, spans = own_train
    natural = []
    collisions = []
    visible = set()
    for row, clip, answer in zip(groups["unique"], panel["clips"], answers, strict=True):
        text = answer.text
        words = frozen.words(text)
        key = display_key(clip, text)
        code = "N??" if screened(text) else grades[key][0]
        if not screened(text):
            visible.add(key)
        clean = code[:2] in ("U0", "Q0") and not answer.limited
        appropriate = answer.at(answer.delivery) in ("T", "P")
        require(
            row.counts["usable"] == (clean and appropriate)
            and row.counts["any_fact"] == (code[1] in "CFB"),
            "Factuality or completeness disagreement",
        )
        fluent = code[2] == "Y" and not answer.limited
        focused = code.startswith("Q0") and not answer.limited
        collision = words in train or bool(frozen.runs(words) & spans)
        collisions.append(collision)
        natural.append(fluent and clean and appropriate)
        row.counts.update(
            appropriate=appropriate, natural=fluent, natural_unknown=code[2] == "?",
            natural_usable=natural[-1], focused_Q0=focused, natural_Q0=focused and fluent,
            natural_usable_Q0=focused and fluent and appropriate,
            visible_Q0=code.startswith("Q0"), flagged_question=code[0] == "Q" and code[1] in "CFB",
            question_unknown=code.startswith("Q?"), fact_unknown=code[1] == "?",
            fact_or_unknown=code[1] != "0",
            fact_or_failed=code[1] != "0" or code[0] in "N?" or answer.limited,
            screened=screened(text), own_train_collision=collision,
        )
    for group, key in PANEL_KEYS.items():
        for row, (i, j) in zip(groups[group], panel[key], strict=True):
            signed = signed_recount(answers[i], answers[j])
            require(row.counts["signed"] == signed, "Independent signed assignment disagreement")
            row.counts.update(
                both_natural_usable=natural[i] and natural[j],
                signed_without_own_collision=0 if collisions[i] or collisions[j] else signed,
            )
    summary = {k: frozen.totals(rows) for k, rows in groups.items()}
    for group in PANEL_KEYS:
        entry = summary[group]
        require(
            entry["n"] == entry["zero"] + entry["supported"] + entry["reversed"]
            and entry["signed"] == entry["supported"] - entry["reversed"],
            "Pair accounting failed",
        )
    summary["distinct_visible"] = len(visible)
    summary["distinct_words"] = prior["distinct_word_sequences"]
    summary["by_delivery"] = frozen.by(groups["unique"], "delivery")
    summary["tokens"] = {
        "total": sum(output["lengths"]), "max": max(output["lengths"]),
        "stop_at_cap": sum(
            n == LIMIT and not limited for n, limited in zip(output["lengths"], output["limited"], strict=True)
        ),
    }
    return groups, summary


def text_changes(panel, output):
    variants = defaultdict(set)
    for clip, text, n, limit in zip(
        panel["clips"], output["texts"], output["lengths"], output["limited"], strict=True,
    ):
        variants[clip["script_id"]].add((text, n, limit))
    return sum(len(values) > 1 for values in variants.values())


def breakdown(groups, field, keys):
    result = {}
    for group, fields in STRATA.items():
        rows = frozen.by(groups[group], field)
        result[group] = [[rows.get(key, {}).get(name, 0) for name in fields] for key in keys]
        require(sum(values[0] for values in result[group]) == len(groups[group]), "Incomplete strata")
    return result


def transitions(left, right, key):
    return dict(Counter(
        f"{int(b.counts[key])}_to_{int(a.counts[key])}"
        for a, b in zip(left, right, strict=True)
    ))


def compare(left, right, draws):
    results = {}
    for name, fields in FIELDS.items():
        a, b = left[name], right[name]
        effects = frozen.compare(a, b, fields, draws)
        for key in fields:
            diff = [int(x.counts[key]) - int(y.counts[key]) for x, y in zip(a, b, strict=True)]
            require(
                effects[key]["delta"] == sum(diff) / len(a)
                and effects[key]["higher"] == sum(d > 0 for d in diff)
                and effects[key]["lower"] == sum(d < 0 for d in diff),
                "Paired effect mismatch",
            )
            effects[key]["right_to_left"] = transitions(a, b, key)
        results[name] = effects
    return results


def audio_gap(audio, text):
    rows = []
    for a, b in zip(audio["unique"], text["unique"], strict=True):
        require(
            (a.unit, a.actor, a.script, a.delivery) == (b.unit, b.actor, b.script, b.delivery),
            "Ablation order mismatch",
        )
        delta = {key: int(a.counts[key]) - int(b.counts[key]) for key in FIELDS["unique"]}
        rows.append(frozen.Observation(a.unit, a.actor, a.script, a.delivery, delta))
    return rows


def contrasts(groups, draws):
    comparisons = {
        "core_first": ("original", "core_last", "core_first_text", *CONTROLS),
        "core_last": ("original", "core_last_text"),
        "original": ("original_text",),
        "core_first_text": ("original_text", "core_last_text"),
        "constant": ("core_first_text",),
    }
    effects = {
        f"{name}_minus_{control}": compare(groups[name], groups[control], draws)
        for name, controls in comparisons.items() for control in controls
    }
    gaps = {name: audio_gap(groups[name], groups[name + "_text"]) for name in MODELS}
    effects["audio_minus_text_change"] = {
        f"core_first_minus_{control}": frozen.compare(
            gaps["core_first"], gaps[control], FIELDS["unique"], draws,
        )
        for control in ("original", "core_last")
    }
    return effects


def evidence(arms, changed):
    new, base, last = (arms[k]["unique"] for k in ("core_first", "original", "core_last"))
    by_script = [arms[k]["script"]["unique"] for k in ("core_first", "original")]
    flags = STRATA["unique"].index("any_fact")
    same_or_fewer = all(a[flags] <= b[flags] for a, b in zip(*by_script, strict=True))
    observed = base["any_fact"] > 0
    lower = new["any_fact"] < base["any_fact"]
    own_text = arms["core_first_text"]["unique"]["any_fact"]
    base_text = arms["original_text"]["unique"]["any_fact"]
    questions = base["focused_Q0"] > 0
    question_ok = new["focused_Q0"] >= base["focused_Q0"]
    first = arms["core_first"]
    sound = {}
    for group in PANEL_KEYS:
        signed = first[group]["signed"]
        sound[group] = {
            "positive": signed > 0,
            "at_least_original": signed >= arms["original"][group]["signed"],
            "above_controls": all(signed > arms[k][group]["signed"] for k in CONTROLS),
        }
    return {
        "original_flags_observed": observed,
        "fewer_flags": lower,
        "no_script_regression": same_or_fewer,
        "fewer_than_reversed_order": new["any_fact"] < last["any_fact"],
        "natural_usable_preserved": new["natural_usable"] >= base["natural_usable"],
        "focused_Q0_preserved": question_ok if questions else None,
        "focused_Q0_baseline_measurable": questions,
        "flagged_Q_not_increased": new["flagged_question"] <= base["flagged_question"],
        "text_consistent": not any(changed.values()),
        "text_flag_rate_worse": own_text > base_text,
        "audio_advantage_without_text_deterioration": (
            lower and own_text <= base_text and new["any_fact"] - own_text < base["any_fact"] - base_text
            and not any(changed.values())
        ),
        "sound": sound,
        "promotion": False,
    }


def evaluate(panel, replies, grades, pools, draws):
    scripts = sorted({clip["script_id"] for clip in panel["clips"]})
    actors = sorted({clip["speaker"] for clip in panel["clips"]})
    combined = training_index(set().union(*pools.values()))
    by_model = {name: training_index(texts) for name, texts in pools.items()}
    arms, groups, changed = {}, {}, {}
    for arm, output in replies.items():
        group, summary = arm_rows(panel, output, grades, combined, by_model[teacher(arm)])
        groups[arm] = group
        arms[arm] = {
            **summary,
            "actor": breakdown(group, "actor", actors),
            "script": breakdown(group, "script", scripts),
        }
        if arm.endswith("_text"):
            changed[arm] = text_changes(panel, output)
    return {
        "arms": arms, "strata_fields": {k: list(v) for k, v in STRATA.items()},
        "logical": sum(arm["unique"]["n"] for arm in arms.values()), "distinct_graded": len(grades),
        "training_collision_pool": "union_original_core_first_core_last",
        "text_changed_scripts": changed, "evidence": evidence(arms, changed),
        "contrasts": contrasts(groups, draws),
        "draws": draws, "seed": frozen.PANEL["seed"],
    }


def score(panel, replies, grades):
    rules, _, _, _ = study.pinned()
    validate_panel(panel, rules["splits"]["val"])
    require(
        tuple(replies) == tuple(rules["evaluation"]["arms"])
        and frozen.PANEL["draws"] == 10000 and frozen.PANEL["seed"] == 2684,
        "Unexpected arms or actor resampling",
    )
    result = evaluate(panel, replies, grades, training_inventory(), frozen.PANEL["draws"])
    require(result["logical"] == rules["evaluation"]["logical"], "Incomplete coverage")
    return result
