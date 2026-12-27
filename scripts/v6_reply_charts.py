from math import isclose

if __package__:
    from .v6_perception_charts import entry, panel
else:
    from v6_perception_charts import entry, panel


MODELS = {
    "paired": "10M · paired",
    "shuffled": "10M · shuffled",
    "timing": "Timing + cues",
    "ce": "10M · CE only",
    "fixed": "10M · 8 slots",
    "continued": "18M · continued",
    "wide": "72M · paired",
    "wide_shuffled": "72M · shuffled",
    "text": "Words only",
    "init": "Untrained",
    "constant": "10M · constant",
    "wide_constant": "72M · constant",
}
SCRIPTS = {"cremad_DFA": 19, "cremad_IWW": 23, "cremad_TIE": 29}
CONTROLS = {"shuffled", "timing", "wide_shuffled", "text", "init", "constant", "wide_constant"}


def verify(row, n):
    fields = (
        "both",
        "opposite",
        "direction",
        "residual",
        "hits",
        "first_hit",
        "second_hit",
        "free",
        "free_opposite",
        "free_direction",
        "same",
    )
    if row["pairs"] != n or not 1 <= row["actors"] <= min(18, n):
        raise ValueError("Unexpected reply denominator")
    for name in fields:
        if type(row[name]) is not int or not 0 <= row[name] <= (2 * n if name == "hits" else n):
            raise ValueError("Invalid pair count")
    if not (
        row["both"] <= row["direction"] <= n - row["opposite"]
        and row["free"] <= row["free_direction"] <= n - row["free_opposite"]
        and row["hits"] == row["first_hit"] + row["second_hit"]
        and 2 * row["both"] <= row["hits"] <= n + row["both"] - row["opposite"]
    ):
        raise ValueError("Inconsistent crossed preference counts")


def audit(doc):
    arms = doc["arms"]
    if set(arms) != set(MODELS):
        raise ValueError("Missing held reply condition")
    for arm in arms.values():
        unique = arm["unique"]
        if (
            unique["clips"] != 110
            or not 0 <= unique["at_limit"] <= 110
            or arm["primary"]["actors"] != 18
        ):
            raise ValueError("Unexpected clip total")
        verify(arm["primary"], 71)
        verify(arm["expressive"], 44)
        if SCRIPTS.keys() != arm["script"].keys():
            raise ValueError("Changed held scripts")
        for key, n in SCRIPTS.items():
            verify(arm["script"][key], n)
        for key, n in (("equal_count", 22), ("quieter", 14)):
            verify(arm["timing"][key], n)
        for key in (
            "both",
            "free",
            "direction",
            "residual",
            "free_opposite",
            "same",
            "free_direction",
        ):
            if sum(row[key] for row in arm["script"].values()) != arm["primary"][key]:
                raise ValueError("Disaggregated counts disagree with total")
    for name, condition in doc["comparisons"].items():
        left, right = name.split("_vs_")
        for key, info in condition["primary"].items():
            if key in ("actors", "pairs"):
                if info != (18 if key == "actors" else 71):
                    raise ValueError("Wrong paired comparison denominator")
                continue
            count = arms[left]["primary"][key] - arms[right]["primary"][key]
            if (
                not isclose(count / 71, info["delta"], abs_tol=1e-12)
                or count != info["wins"] - info["losses"]
            ):
                raise ValueError("Contrast disagrees with measured outcomes")


def english(doc):
    audit(doc)
    rows = [[] for _ in range(5)]
    for key, title in MODELS.items():
        arm = doc["arms"][key]
        a = arm["primary"]
        b = arm["unique"]
        views = (
            ([a["both"] / 71, a["direction"] / 71, a["residual"] / 71], "71 pairs"),
            ([a["free"] / 71, a["free_direction"] / 71], "71 pairs"),
            (
                [a["free_opposite"] / 71, a["same"] / 71, b["at_limit"] / 110],
                "71 pairs · 110 clips",
            ),
            ([arm["script"][k]["both"] / n for k, n in SCRIPTS.items()], "19 · 23 · 29 pairs"),
            (
                [
                    arm["expressive"]["both"] / 44,
                    arm["timing"]["equal_count"]["both"] / 22,
                    arm["timing"]["quieter"]["both"] / 14,
                ],
                "44 · 22 · 14 pairs",
            ),
        )
        for group, (values, detail) in zip(rows, views, strict=True):
            group.append(entry(key, title, values, detail, key in CONTROLS))
    specs = (
        (
            "english_rank",
            "Rank replies",
            ["Both right", "Pair assignment", "After text subtraction"],
        ),
        ("english_free", "Generated replies", ["Both closer", "Pair assignment"]),
        (
            "english_reverse",
            "Generation errors",
            ["Both reversed ↓", "Same reply ↓", "Token limit ↓"],
        ),
        ("english_prompts", "By script", ["Jacket", "Wonder", "Exactly"]),
        ("english_pairs", "By recording", ["Both expressive", "Equal slots", "Quieter expressive"]),
    )
    return [
        panel(key, title, data, metrics, reference="shuffled")
        for (key, title, metrics), data in zip(specs, rows, strict=True)
    ]


CLIP_COUNTS = dict(zip(SCRIPTS, [31, 36, 43], strict=True))


def crosscheck(counts, parts, sizes, fields):
    if (
        set(parts) != set(sizes)
        or counts["n"] != sum(sizes.values())
        or counts["actors"] != 18
        or any(parts[key]["n"] != size for key, size in sizes.items())
    ):
        raise ValueError("Wrong masked review population")
    for field in fields:
        numbers = [(r[field], r["n"]) for r in [counts, *parts.values()]]
        if any(type(k) is not int or not 0 <= k <= n for k, n in numbers) or counts[field] != sum(
            r[field] for r in parts.values()
        ):
            raise ValueError("Masked script totals disagree")


def masked(doc, english_results):
    audit(english_results)
    if (
        doc["logical_outputs"] != len(MODELS) * 110
        or doc["unique_graded"] != 844
        or doc["draws"] != 10000
        or set(doc["arms"]) != set(MODELS)
    ):
        raise ValueError("Masked reply review changed")
    rows = [[] for _ in range(4)]
    for key, label in MODELS.items():
        source = english_results["arms"][key]
        arm = doc["arms"][key]
        clips = arm["unique"]
        pairs = arm["primary"]
        by_script = arm["unique_by_script"]
        crosscheck(
            clips,
            by_script,
            CLIP_COUNTS,
            (
                "limited",
                "empty",
                "usable",
                "substantive",
                "focused_question",
                "any_fact",
                "generic",
                "irrelevant",
                "echo",
            ),
        )
        crosscheck(
            pairs,
            arm["by_script"],
            SCRIPTS,
            ("eligible", "same_words", "hard_hit", "supported", "reversed", "eligible_tie", "zero"),
        )
        if (
            source["unique"]["at_limit"] != clips["limited"]
            or source["unique"]["empty"] != clips["empty"]
            or source["primary"]["same"] != pairs["same_words"]
            or source["unique"]["distinct_words_sequences"] != arm["distinct_word_sequences"]
            or pairs["eligible"] != pairs["supported"] + pairs["reversed"] + pairs["eligible_tie"]
            or pairs["zero"] + pairs["supported"] + pairs["reversed"] != 71
        ):
            raise ValueError("Review is misaligned with the generated replies")
        views = (
            (
                [clips[k] / 110 for k in ("usable", "substantive", "focused_question")],
                "110 replies",
            ),
            (
                [clips[k] / 110 for k in ("any_fact", "generic", "irrelevant", "echo")],
                "110 replies",
            ),
            ([pairs[k] / 71 for k in ("eligible", "supported", "hard_hit")], "71 pairs"),
            ([by_script[k]["usable"] / n for k, n in CLIP_COUNTS.items()], "31 · 36 · 43 replies"),
        )
        for group, (values, detail) in zip(rows, views, strict=True):
            group.append(entry(key, label, values, detail, key in CONTROLS))
    for control in ("shuffled", "timing"):
        summary = doc["comparisons"]["paired_vs_" + control]["unique"]
        for field in ("any_fact", "usable"):
            delta = doc["arms"]["paired"]["unique"][field] - doc["arms"][control]["unique"][field]
            item = summary[field]
            if (
                item["higher"] - item["lower"] != delta
                or item["equal"] + item["higher"] + item["lower"] != 110
                or not isclose(item["delta"], delta / 110, abs_tol=1e-9)
            ):
                raise ValueError("Review effect disagrees with masked grades")
    specs = (
        ("english_use", "Masked usefulness", ["Usable", "Substantive", "Focused question"]),
        (
            "english_ground",
            "Grounding errors",
            ["Fact or premise ↓", "Generic ↓", "Irrelevant ↓", "Echo ↓"],
        ),
        ("english_supported", "Delivery fit", ["Eligible", "Supported", "Strict hit"]),
        ("english_usable_scripts", "Usable by script", ["Jacket", "Wonder", "Exactly"]),
    )
    return [
        panel(key, label, values, metrics, reference="shuffled")
        for (key, label, metrics), values in zip(specs, rows, strict=True)
    ]
