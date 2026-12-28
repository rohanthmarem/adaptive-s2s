from __future__ import annotations

if __package__:
    from .v6_followup_charts import read, verify
    from .v6_perception_charts import entry, panel
else:
    from v6_followup_charts import read, verify
    from v6_perception_charts import entry, panel


DELIVERY = "../policy/delivery/score"
GRID = "../policy/grid/score"
GUIDANCE = "../policy/guidance/score"
SOURCES = (
    "mcae_plan",
    "mcae_labels",
    "mcae_test",
    "listener_shift_plan",
    "listener_shift_predictions",
    "listener_shift_test",
    "paired_depth_predictions",
    "paired_depth_test",
    "firm_predictions",
    "firm_requested",
    "firm_test",
    "delivery_predictions",
    "delivery_posteriors",
    "delivery_requested",
    "delivery_test",
    "delivery_pool_grid",
    "delivery_pool_plan",
    "delivery_pool_posteriors",
    "delivery_pool_test",
    "delivery_guidance_plan",
    "delivery_guidance_predictions",
    "delivery_guidance_test",
    DELIVERY,
    GRID,
    GUIDANCE,
)
SHARED = "wide.shared.12"
SMALL = "continued.all.32677"
WIDE = "wide.all.32677"
MIXED = "mixed.matched.32677"
GROWN = "mixed.grown.32677"
ACOUSTIC = "pitch_level_clock"
LISTENERS = {
    SMALL: "18M",
    WIDE: "72M",
    MIXED: "10M · mixed",
    GROWN: "39M · mixed",
    "listener_fixed": "10M · original",
}
ORIGINS = {name + ".pooled": label for name, label in LISTENERS.items()} | {
    ACOUSTIC + ".original": "Pitch, level and timing",
    "requested": "Requested tone",
    "swapped": "Swapped",
}
MODES = {"existing": "Initial", "direct": "New prompt", "steered": "Prompt + guidance"}


def transfer(root):
    original = read(root, "mcae_test")
    verify(root, "mcae_plan", original["design"])
    verify(root, "mcae_labels", original["labels"])
    shifted = read(root, "listener_shift_test")
    verify(root, "listener_shift_plan", shifted["analysis"])
    verify(root, "listener_shift_predictions", shifted["predictions"])
    labels = {
        SHARED: "72M · all 12 layers",
        "wide.shared.8": "72M · first 8 layers",
        "wide.final.12": "72M · final loss only",
        "continued.shared.12": "18M · all 12 layers",
        "mixed.matched": "10M · mixed",
        "mixed.grown": "39M · mixed",
    }
    controls = {
        "listener_fixed": "10M · original",
        "pitch_rms_duration_dev_linear": "Pitch, level and duration",
        "development_prior_domain_balanced": "Development prior",
    }
    actors = original["equal_actor"]
    if len(original["actors"]) != 6 or len(set(original["actors"])) != 6:
        raise ValueError("Mandarin actor roster")
    rows = [
        entry(
            k,
            label,
            [
                actors[k][m]
                for m in ("majority_accuracy", "listener_pair_both", "listener_pair_direction")
            ],
            control=k in controls,
        )
        for k, label in (labels | controls).items()
    ]
    plots = [
        panel(
            "mc_actor",
            "Mandarin votes",
            rows,
            ["Majority ↑", "Both correct ↑", "Relative order ↑"],
            reference="continued.shared.12",
        )
    ]
    for dataset, key, title in (
        ("mcae", "mc_offset", "Mandarin offset"),
        ("subesco", "bn_offset", "Bengali offset"),
    ):
        cohort = shifted["models"][dataset]
        rows = []
        for k, label in labels.items():
            before = cohort[k]["none"]
            after = cohort[k]["n64"]
            if (
                dataset == "mcae"
                and abs(before["majority_accuracy"] - actors[k]["majority_accuracy"]) > 1e-9
            ):
                raise ValueError("Calibration changed the original score")
            rows.append(
                entry(
                    k,
                    label,
                    [z[m] for m in ("majority_accuracy", "pair_both") for z in (before, after)],
                )
            )
        plots.append(
            panel(
                key,
                title,
                rows,
                [
                    "Original majority ↑",
                    "Adjusted majority ↑",
                    "Original pair ↑",
                    "Adjusted pair ↑",
                ],
                reference=SHARED,
            )
        )
    return plots


def depth(root):
    result = read(root, "paired_depth_test")
    verify(root, "paired_depth_predictions", result["forecasts"])
    rows = []
    for key, title in {
        "mixed.matched": "10M · mixed",
        "mixed.grown": "39M · starting point",
        "flat.plain": "39M · single",
        "flat.paired": "39M · paired",
        "deep.plain": "76M · single",
        "deep.paired": "76M · paired",
    }.items():
        summary = result["means"][key]
        rows.append(
            entry(
                key,
                title,
                [
                    summary[c]["binary_ce" if c == "emodb" else "listener_ce"]
                    for c in ("equal_domain", "cremad", "ravdess", "italian", "emodb")
                ],
            )
        )
    return panel(
        "growth_depth",
        "Extra layers",
        rows,
        ["Mean of 3 ↓", "CREMA-D ↓", "RAVDESS ↓", "Italian ↓", "German · binary ↓"],
        "loss",
        "mixed.grown",
    )


def personal(root):
    test = read(root, "firm_test")
    for key in ("firm_predictions", "firm_requested"):
        verify(root, key, test["locks"][f"experiments/encoder_v6/{key}.json"])
    if test["free_generation_evaluated"] or test["speaker_independent"]:
        raise ValueError("Personal scope changed")
    result = []
    for source, key, title, names in (
        (
            "tone",
            "personal_tone",
            "Certainty",
            {
                "guided_medium232": "10M",
                "continued": "18M",
                "wide": "72M",
                "v5": "v5",
                "contour": "Contour",
                "pitch_level_clock": "Pitch, level and timing",
                "wide_randomized": "72M · shuffled",
            },
        ),
        (
            "replies",
            "personal_code",
            "Reply choice",
            {
                "codebook_guided_medium232_hard": "10M · hard",
                "codebook_guided_medium232_soft": "10M · soft",
                "codebook_continued_hard": "18M · hard",
                "codebook_wide_hard": "72M · hard",
                "codebook_wide_soft": "72M · soft",
                "codebook_contour_soft": "Contour · soft",
                "codebook_requested": "Requested tone",
                "codebook_shuffled_requested": "Shuffled table",
                "small": "10M · 320 ms",
                "wide": "72M · 320 ms",
                "small_clock": "Timing control",
                "text": "Words only",
            },
        ),
    ):
        rows = []
        for k, label in names.items():
            arm = test[source]["full"]["arms"][k]
            if arm["pairs"] != 16 or arm["scripts"] != 8:
                raise ValueError("Personal panel changed")
            rows.append(
                entry(
                    k,
                    label,
                    [
                        arm["both"] / 16,
                        arm["direction"] / 16,
                        arm["individual"] / 32,
                        arm["reversed"] / 16,
                    ],
                )
            )
        result.append(
            panel(
                key,
                title,
                rows,
                ["Both right ↑", "Relative order ↑", "Single clip ↑", "Reversed ↓"],
                reference=next(iter(names)),
            )
        )
    return result


def pair_views(sources, names):
    rows = []
    for k, label in names.items():
        r = sources[k]
        a, b = r["pairs"], r["clips"]
        if a["n"] != 220 or b["n"] != 440 or a["signed"] != a["supported"] - a["reversed"]:
            raise ValueError("Masked review denominator")
        rows.append(
            entry(
                k,
                label,
                [
                    a["both_usable"] / 220,
                    a["supported"] / 220,
                    a["reversed"] / 220,
                    b["usable"] / 440,
                ],
            )
        )
    return rows


RATINGS = ["Both usable ↑", "Tone supported ↑", "Tone reversed ↓", "Usable clips ↑"]


def bound(root, key):
    result = read(root, "delivery_" + key)
    for name, expected in result["locks"].items():
        verify(root, "delivery_" + name, expected)
    return result


def delivery(root):
    result = bound(root, "test")
    grade = read(root, DELIVERY)
    verify(root, "delivery_test", grade["binding"]["evidence"]["locks"]["test"])
    names = LISTENERS | {
        "hard_wide": "72M · hard",
        ACOUSTIC: "Pitch, level and timing",
        "randomized_wide": "72M · shuffled",
        "text": "Words only",
        "uniform": "Uniform code",
        "oracle": "Requested tone",
    }
    rows = []
    for k, label in names.items():
        arm = result["arms"][k]
        if arm["pairs"] != 220:
            raise ValueError("Delivery pairs")
        rows.append(
            entry(k, label, [arm[m] / 220 for m in ("both", "free", "joint", "free_reverse")])
        )
    return [
        panel(
            "delivery_rank",
            "Reply contrast",
            rows,
            ["Both preferred ↑", "Both closer ↑", "Relative order ↑", "Both closer to opposite ↓"],
            reference=SMALL,
        ),
        panel(
            "delivery_use",
            "Initial review",
            pair_views(
                grade["arms"],
                {k: v for k, v in names.items() if k not in (MIXED, GROWN, "listener_fixed")},
            ),
            RATINGS,
            reference=SMALL,
        ),
    ]


def pooling(root):
    doc = bound(root, "pool_test")
    grade = read(root, GRID)
    verify(root, "delivery_pool_grid", grade["binding"]["pool_grid"])
    verify(root, DELIVERY, grade["binding"]["evidence"]["prior_score"])
    recog = []
    answers = []
    for k, label in LISTENERS.items():
        first, new = [doc["recognition"][k + "." + tag] for tag in ("original", "pooled")]
        if first["n"] != 440 or new["n"] != 440:
            raise ValueError("Unequal clip counts")
        recog.append(
            entry(
                k,
                label,
                [first["both"] / 220, new["both"] / 220, first["hits"] / 440, new["hits"] / 440],
            )
        )
        base, pool = [doc["arms"][k + "." + tag] for tag in ("original", "pooled")]
        answers.append(
            entry(
                k,
                label,
                [base["both"] / 220, pool["both"] / 220, base["free"] / 220, pool["free"] / 220],
            )
        )
    names = {
        k + ".pooled": label + " · pooled"
        for k, label in LISTENERS.items()
        if k != "listener_fixed"
    } | {
        WIDE + ".original": "72M · original",
        WIDE + ".reassigned": "72M · reassigned",
        ACOUSTIC + ".original": "Pitch, level and timing",
        "oracle": "Requested tone",
    }
    return [
        panel(
            "pooled_listen",
            "Tone readout",
            recog,
            ["Original pair ↑", "Pooled pair ↑", "Original clip ↑", "Pooled clip ↑"],
            reference=WIDE,
        ),
        panel(
            "pooled_lm",
            "Paired replies",
            answers,
            [
                "Original preference ↑",
                "Pooled preference ↑",
                "Original wording ↑",
                "Pooled wording ↑",
            ],
            reference=WIDE,
        ),
        panel(
            "pooled_review",
            "Pooled review",
            pair_views(grade["arms"], names),
            RATINGS,
            reference=WIDE + ".original",
        ),
    ]


def guidance(root):
    automatic = bound(root, "guidance_test")
    review = read(root, GUIDANCE)
    for key in ("guidance_test", "guidance_predictions"):
        verify(root, "delivery_" + key, review["binding"][key])
    main = SMALL + ".pooled"
    arms = review["arms"]
    words = []
    useful = []
    for k, label in ORIGINS.items():
        arm_keys = [mode + "." + k for mode in MODES]
        if any(automatic["arms"][s]["pairs"] != 220 for s in arm_keys):
            raise ValueError("Guidance contrasts")
        words.append(entry(k, label, [automatic["arms"][s]["free"] / 220 for s in arm_keys]))
        useful.append(entry(k, label, [arms[s]["pairs"]["both_usable"] / 220 for s in arm_keys]))
    tests = {
        mode + "." + k: f"{ORIGINS[k]} · {name}"
        for k in (main, WIDE + ".pooled", "requested")
        for mode, name in MODES.items()
    }
    tests.update(
        {"text": "Words · new prompt", "plain": "Words · initial", "uniform": "Uniform code"}
    )
    risk = []
    for k, label in tests.items():
        r = arms[k]["clips"]
        risk.append(
            entry(
                k,
                label,
                [r[v] / 440 for v in ("usable", "any_fact", "overread", "irrelevant", "limited")],
            )
        )
    selective = pair_views(arms, tests)
    for row in selective:
        row["values"] = row["values"][1:3]
        row["intervals"] = [None, None]
    source = "existing." + main
    return [
        panel("guided_words", "Wording", words, list(MODES.values()), reference=main),
        panel("guided_use", "Both usable", useful, list(MODES.values()), reference=main),
        panel(
            "guided_risk",
            "Grounding",
            risk,
            ["Usable ↑", "Unsupported fact ↓", "Overread ↓", "Irrelevant ↓", "Clipped ↓"],
            reference=source,
        ),
        panel(
            "guided_select",
            "Selective use",
            selective,
            ["Tone supported ↑", "Tone reversed ↓"],
            reference=source,
        ),
    ]


def panels(root):
    if (
        not (root / "delivery_guidance_test.json").exists()
        or not (root / f"{GUIDANCE}.json").exists()
    ):
        return []
    return [
        *transfer(root),
        depth(root),
        *personal(root),
        *delivery(root),
        *pooling(root),
        *guidance(root),
    ]
