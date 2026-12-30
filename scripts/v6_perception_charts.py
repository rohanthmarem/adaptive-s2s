import math


def entry(key, title, values, detail="", control=False, *, signed=False):
    if any(not math.isfinite(x) or (not signed and x < 0) for x in values):
        raise ValueError("Invalid perception score")
    return {
        "id": key,
        "label": title,
        "values": values,
        "control": control,
        "detail": detail,
        "intervals": [None] * len(values),
    }


def panel(key, title, rows, metrics, unit="percent", reference="v5"):
    if not rows or any(len(r["values"]) != len(metrics) for r in rows):
        raise ValueError("Missing measurement")
    if unit == "percent" and any(x > 1 for r in rows for x in r["values"]):
        raise ValueError("Invalid fraction")
    return {
        "id": key,
        "label": title,
        "rows": rows,
        "metrics": metrics,
        "unit": unit,
        "baseline": reference,
    }


def italian_panels(doc, plan):
    test = doc["population"]["test"]
    archive = doc["population"]["archive"]
    titles = {
        "v5": "v5",
        "guided_medium232_29": "10M · guided",
        "guided_medium232": "10M · refit",
        "joint": "18M · joint",
    }
    if (
        (test["n"], test["actors"], archive["n"], archive["actors"])
        != (1334, 88, 6902, 431)
        or doc["classes"] != plan["classes"]
        or set(titles) != set(test["arms"])
        or set(titles) != set(archive["arms"])
        or test["plurality_counts"] != [209, 153, 130, 164, 256, 206, 216]
    ):
        raise ValueError("Changed Italian test cohort")

    def outcomes(batch):
        result = []
        for key, label in titles.items():
            scores = batch["arms"][key]
            for target in ("expressed", "plurality"):
                matrix = scores[target + "_confusion"]
                if (
                    scores["n"] != batch["n"]
                    or any(len(r) != 7 for r in matrix)
                    or [sum(r) for r in matrix] != batch[target + "_counts"]
                    or not math.isclose(
                        sum(r[i] for i, r in enumerate(matrix)) / batch["n"],
                        scores["accuracy_" + target],
                    )
                ):
                    raise ValueError("Different prediction counts")
            result.append(
                entry(
                    key,
                    label,
                    [
                        scores[field]
                        for field in (
                            "accuracy_plurality",
                            "accuracy_expressed",
                            "top1_rater_agreement",
                            "uar_plurality",
                            "uar_expressed",
                        )
                    ],
                    f"{batch['n']:,} clips · {batch['actors']} actors",
                    key == "v5",
                )
            )
        return result

    loss = []
    subsets = []
    surprise = []
    recall = []
    for key, label in titles.items():
        scores = test["arms"][key]
        parts = [scores[k] for k in ("consensus", "untied", "disagreement")]
        if [r["n"] for r in parts] != [361, 1192, 281] or scores[
            "plurality_ties"
        ] != 142:
            raise ValueError("Changed agreement groups")
        loss.append(
            entry(
                key,
                label,
                [scores["cross_entropy"], scores["brier"]],
                control=key == "v5",
            )
        )
        subsets.append(
            entry(
                key,
                label,
                [r["accuracy_plurality"] for r in parts],
                control=key == "v5",
            )
        )
        matrix = scores["plurality_confusion"]
        recall.append(
            entry(
                key,
                label,
                [r[i] / sum(r) for i, r in enumerate(matrix)],
                control=key == "v5",
            )
        )
        surprise.append(
            entry(
                key,
                label,
                [n / sum(matrix[-1]) for n in matrix[-1]],
                "216 plurality surprise utterances",
                key == "v5",
            )
        )
    loss.append(
        entry(
            "uniform",
            "Uniform",
            [test["uniform_cross_entropy"], test["uniform_brier"]],
            control=True,
        )
    )
    labels = [s.capitalize() for s in doc["classes"]]
    paper = plan["reference"]
    references = []
    for key, display in [
        ("expressed", "Actor"),
        ("plurality", "Plurality"),
        ("distribution", "Votes"),
    ]:
        name, score, sd = paper["UAR"][key]
        references.append(
            entry(
                "paper_" + key,
                name.replace(" Dense", "") + " · " + display,
                [score],
                f"Table {paper['table']} · five seeds · SD {sd * 100:.1f} pp",
                True,
            )
        )
    measures = ["Plurality", "Actor prompt", "Per vote", "Plurality UAR", "Actor UAR"]
    return [
        panel("ita_zero", "Italian transfer", outcomes(test), measures),
        panel("ita_loss", "Vote loss", loss, ["Log loss ↓", "Brier ↓"], "loss"),
        panel(
            "ita_consensus",
            "Agreement",
            subsets,
            ["Unanimous", "No ties", "Disagreement"],
        ),
        panel("ita_labels", "Recall", recall, labels),
        panel(
            "ita_surprise",
            "Surprise",
            surprise,
            ["Called " + s.lower() for s in labels],
        ),
        panel("ita_paper", "Paper · IV", references, ["Recall · UAR"]),
        panel("ita_archive", "Full archive", outcomes(archive), measures),
    ]


def ratings_panels(doc):
    base = "guided_medium232.legacy"
    reference = doc["ratings"]["validity"]
    if (
        reference["clips"],
        reference["votes"],
        reference["strict_majority"],
        reference["disagreed"],
    ) != (300, 3000, 208, 23):
        raise ValueError("Changed listener cohort")
    main = doc["paired"]["guided_medium232.fixed-" + base]
    if (
        main["ce"]["groups"],
        main["ce"]["sign_patterns"],
        main["raw"]["n"],
        main["majority"]["n"],
        main["cremad"]["listener_ce"]["n"],
        main["cremad"]["listener"]["n"],
    ) != (5, 32, 300, 208, 1476, 991):
        raise ValueError("Missing listener denominators")
    loss = []
    top = []
    repeats = []
    guard = []
    for prefix, size in [("guided_medium232", "10M"), ("joint", "18M")]:
        if doc["arms"][prefix + ".search"] != doc["arms"][prefix + ".fixed"]:
            raise ValueError("Missing treatment for distinct search result")
        for arm, tag in [
            ("legacy", "legacy"),
            ("calibration", "recalibrated"),
            ("fixed", "votes"),
        ]:
            name = prefix + "." + arm
            label = size + " · " + tag
            r = doc["arms"][name]
            if (
                sum(r["predicted"]) != 300
                or sum(n for _, n in r["majority_recall"]) != 208
            ):
                raise ValueError("Different listener predictions")
            loss.append(
                entry(
                    name,
                    label,
                    [r["ce"], r["brier"], r["expected_brier"]],
                    control=arm == "legacy",
                )
            )
            top.append(
                entry(
                    name,
                    label,
                    [r["majority"], r["raw"], r["against_prompt"], r["actor"]],
                    f"{round(208 * r['majority'])}/208 majority · {round(3000 * r['raw']):,}/3,000 votes",
                    arm == "legacy",
                )
            )
            repeats.append(
                entry(
                    name,
                    label,
                    [r["Time1_ce"], r["Time2_ce"]],
                    "289 first · 292 repeat",
                    arm == "legacy",
                )
            )
            guard.append(
                entry(
                    name,
                    label,
                    [r["cremad"]["listener"], r["cremad"]["unrestricted"]],
                    control=arm == "legacy",
                )
            )
    controls = [
        entry(k, label, [doc["controls"][k]["ce"]], control=True)
        for k, label in [
            ("uniform", "Uniform"),
            ("train_prior", "Training prior"),
            ("intended_smoothing_oracle", "Given intent · smoothed"),
            ("train_confusion_given_intended_oracle", "Given intent · votes"),
        ]
    ]
    controls.extend(
        entry(r["id"], r["label"], r["values"][:1])
        for r in loss
        if r["id"].endswith(".fixed")
    )
    return [
        panel(
            "rav_heard_loss",
            "Listener loss",
            loss,
            ["Log loss ↓", "Brier ↓", "Expected Brier ↓"],
            "loss",
            base,
        ),
        panel(
            "rav_heard_top",
            "Agreement",
            top,
            ["Majority", "All votes", "Against intent", "Intent"],
            reference=base,
        ),
        panel(
            "rav_heard_repeat",
            "Retest",
            repeats,
            ["Time 1 ↓", "Time 2 ↓"],
            "loss",
            base,
        ),
        panel(
            "rav_heard_control",
            "Controls",
            controls,
            ["Log loss ↓"],
            "loss",
            "train_confusion_given_intended_oracle",
        ),
        panel(
            "rav_heard_crema",
            "CREMA-D",
            guard,
            ["Majority", "Intended · 8-way"],
            reference=base,
        ),
    ]
