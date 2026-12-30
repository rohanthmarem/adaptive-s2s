from math import isclose

if __package__:
    from .v6_followup_charts import read, verify
    from .v6_perception_charts import entry, panel
else:
    from v6_followup_charts import read, verify
    from v6_perception_charts import entry, panel


SUITES = {
    "Finding the instruction": ("p50_lookup", "p50_alias"),
    "Question or statement": (
        "p54_acts",
        "p70_oof",
        "p81_original",
        "p81_transfer",
        "p81_natural",
        "p81_oracles",
    ),
    "Tone and exceptions": (
        "p57_cue",
        "p59_cue",
        "p79_original",
        "p79_novel",
        "p79_transfer",
    ),
    "Evidence in replies": ("p73_copy", "p77_missing", "p73_d38", "p82_transfer"),
    "Listening and replying": ("p80_style", "aeq_hear", "aeq_reply"),
}

REPORTS = {
    "p61": (
        "contrast_choice_score",
        "09ebc9d8c7b5cf477a5a365de88394ce1436d583463b64e0d8d9fb65bad6401e",
    ),
    "p82": (
        "grounding_transfer_score",
        "1c589d8bf7abb11b0d2b4b9264a5cfbb1f6d93beaa9e04b90b0514820bcc8810",
    ),
    "p50": (
        "topic_binding_validation",
        "3ac3d20c1046655bbdfa71a41fe3595e4eb076da7307218165f2d15c171d98cd",
    ),
    "p53": (
        "scope_router_p50",
        "8c842c29576c6e9f3500c2806ecb1ee8a680aa3728c24bc281980b50d89e4606",
    ),
    "p54": (
        "acts_score",
        "5b136c414ead0286929d6e19b29636fb244b86db182b68511d365bad9ff8d933",
    ),
    "p57c": (
        "acts_cue_score",
        "03c8b352112c88d5af51eb80a98dc37d526d0f7d7ec7f8c7f46c64ffa2ef3bcb",
    ),
    "p57": (
        "factor_choice_score",
        "c3a2dc43edd1e07a02434f3fa48fd014dce7d6af80786a797b97fc6423455b2d",
    ),
    "p58": (
        "local_choice_score",
        "8f7a32ec6de41a1545de22bdf028639634cbd586586dde7ae19601575b89aab9",
    ),
    "p59": (
        "fresh_transfer_score",
        "934ea6c0891cc82d8b2a0a8682b265f286d42dbfcd2808bda450cdb4262520f1",
    ),
    "p60": (
        "conditioned_act_score",
        "236740d40e86327a9de20af6f1d3b7376d64afbad11737a779350cd58dbc403e",
    ),
    "p62": (
        "act_transfer_score",
        "9bf59c84fa4bf7c52055205899eea5e55aee0eb18db7f26153eb07a3f70eb90f",
    ),
    "p63": (
        "copy_reply_score",
        "4ec8d36a5831d42f38927605e4fb9d9b8c2624d18a7277177bd58a6789289d45",
    ),
    "p68": (
        "update_choice_score",
        "32814e24b28f31cda2d16d0e6be50c42696ff45c5b58c224d969876ef0a8e37b",
    ),
    "p70": (
        "semantic_act_fit",
        "d06ac1a77a71981d056ae3e14655509457bd2b27d1031932fad1afbd562292e3",
    ),
    "p71": (
        "update_transfer_score",
        "ac21807b78434b92220d5b012ee18590ec0afd311ac4ce2cff90332f3574ed7c",
    ),
    "p73": (
        "span_reply_score",
        "2f3b39b5266c9eb8f9d6b166fed5f2dffae958096fa7fe80beb6775325531350",
    ),
    "p74": (
        "semantic_transfer_score",
        "a68c278855ca316f440a1c15f98b131b1f96a8a0152bfe353aebde03d5f26422",
    ),
    "p76": (
        "scope_choice_score",
        "f52b711725ab8db8e494efeb3018f566a1fbdfddcd624eb108475d2c9b5a8085",
    ),
    "p77": (
        "evidence_gate_score",
        "b6771f0d7b8fbd54201e1b32ce16f2767efbdaa8aad1ea51fbe8e742946b3a18",
    ),
    "p78": (
        "support_act_score",
        "15b1908345d396fd08465aedc0263e7da69691a458818bf2fe7a12e9aa8cdaa3",
    ),
    "p79": (
        "apply_policy_score",
        "dd99601c528daff8898769a11eefa4a1a585291675c5a46cc4572edf43ae8ee1",
    ),
    "p80": (
        "style_keys_score",
        "b8e8548ba38e0fb080ac55c84f14356e69fb7e05b958a4f1ff61aec4132387ff",
    ),
    "p81": (
        "intent_retrieval_score",
        "8530b3ec4b6b918c670a8e6dea29903f9be6d5dc14b3c9b54018ff90d665e395",
    ),
    "aeqc": (
        "aeq_acoustic_test",
        "57fd195f873120060af3e2fe0905ddce065adbfdfdb5eebb728ac490ba8801bd",
    ),
    "aeqr": (
        "aeq_test",
        "df45cd3b712c9bf41940951c66d9fa3b91fbc1f5dab494199304c18621c0eec9",
    ),
    "p53r": (
        "scope_router_validation",
        "2341590d0a4187d29692c9e41e02fe6d043be9b38b36c8404a7313d3c6ac9960",
    ),
}


def fraction(count, n):
    if type(count) is not int or not 0 <= count <= n or n <= 0:
        raise ValueError("Invalid success count")
    return count / n


def measured(item, n, hits="correct"):
    if item.get("n", item.get("total")) != n:
        raise ValueError("Unexpected population size")
    value = fraction(item[hits], n)
    if not isclose(item.get("mean", item.get("rate", value)), value, abs_tol=1e-12):
        raise ValueError("Inconsistent success fraction")
    return value


def checked(left, right):
    if left != right:
        raise ValueError("Inconsistent frozen comparison")
    return left


def topic_charts(d):
    matched = d["p50"]["result"]["panels"]
    learned = d["p53r"]["result"]
    link = d["p53"]
    checked(link["p50"], d["p50"]["predictions"])
    checked(link["p53"], d["p53r"]["predictions"])
    checked(link["scope_result"], REPORTS["p53r"][1])
    groups = {}
    for name, source in (("original", "p48"), ("alias", "alias"), ("decoy", "decoy")):
        arms = matched[f"{name}_matched"]["arms"]
        groups[name] = {
            "full": matched[f"{name}_full"]["arms"]["attention"],
            "matched": arms["attention"],
            "routed": learned[source]["arms"]["routed"],
            "reader": arms["reader"],
            "wrong": matched[f"{name}_wrong"]["arms"]["attention"],
            "shuffled": arms["shuffled"],
        }
        delta = link["routed_minus"][source]["matched"]["attention"]["strict4"]
        observed = groups[name]["routed"]["oracle"]["strict4"]["wins"]
        checked(
            observed - arms["attention"]["oracle"]["strict4"]["wins"],
            delta["delta"] * 128,
        )

    primary, shifted = [], []
    for key, title in {
        "full": "P50 · Full history",
        "matched": "P50 · Topic filter",
        "routed": "P53 · Learned routing",
        "reader": "Reader · Topic filter",
        "wrong": "Wrong topic filter",
        "shuffled": "Shuffled cues",
    }.items():
        item = groups["original"][key]["oracle"]
        values = [
            measured(item[m], n, "wins")
            for m, n in (("strict4", 128), ("joint8", 64), ("exception8", 16))
        ]
        changes = [
            measured(groups[k][key]["oracle"]["strict4"], 128, "wins")
            for k in ("alias", "decoy")
        ]
        for rows, rates in ((primary, values), (shifted, changes)):
            rows.append(
                entry(
                    key,
                    title,
                    rates,
                    "8 topic pairs · cue supplied",
                    key in ("wrong", "shuffled"),
                )
            )
    return [
        panel(
            "p50_lookup",
            "P50 · Topic selection",
            primary,
            ["All four · 128", "All eight · 64", "Exceptions · 16"],
            reference="full",
        ),
        panel(
            "p50_alias",
            "P50 · Changed wording",
            shifted,
            ["Alias · 128", "Denial · 128"],
            reference="full",
        ),
    ]


def question_charts(d):
    first = d["p54"]["results"]["full"]["metrics"]
    later = d["p60"]["results"]["panels"]["full"]["metrics"]
    fields = ("strict4", "both_polarities_strict8", "override_accuracy")
    data = []
    for name, title, source in (
        ("hard", "P54C · Hard cue", first),
        ("continuous", "P54C · Continuous", first),
        ("parsed_full", "P54C · Rule parser", first),
        ("marginal", "P60 · Act conditioned", later),
        ("no_audio", "P60 · No audio", later),
        ("cyclic_posterior", "P60 · Rotated acts", later),
        ("true_act", "P60 · Supplied act", later),
    ):
        values = [
            measured(source[name][f], n)
            for f, n in zip(fields, (2688, 2688, 16128), strict=True)
        ]
        data.append(
            entry(
                name,
                title,
                values,
                "168 actor slots · 4 phrases",
                name in ("no_audio", "cyclic_posterior", "true_act"),
            )
        )

    oof = []
    for name, title in (
        ("p60", "P60 · Refit"),
        ("lexical", "Lexical"),
        ("semantic", "NLI features"),
        ("original_only", "Original examples"),
        ("additive", "Additive"),
    ):
        item = d["p70"]["training_only"]["arms"][name]
        oof.append(
            entry(
                name,
                title,
                [measured(item, 15984)],
                f"66 training folds · log loss {item['log_loss']:.3f}",
            )
        )
    return [
        panel(
            "p54_acts",
            "P54C to P60 · Recorded acts",
            data,
            ["All four · 2,688", "All eight · 2,688", "Override · 16,128"],
            reference="continuous",
        ),
        panel(
            "p70_oof",
            "P70 · Training folds",
            oof,
            ["Correct · 15,984"],
            reference="lexical",
        ),
    ]


def status_panel(d, name, title):
    target = d["p81"]["results"]["panels"][name]["selections"]["full"]
    earlier = d["p78"]["results"]["panels"][name]["selections"]["full"]["metrics"]
    baseline = d["p74"]["results"]["panels"][name]["full"]["arms"]["semantic"][
        "marginal"
    ]
    checked(target["metrics"]["P74B"], earlier["P74B"])
    checked(target["metrics"]["P74B"]["strict4"], baseline["strict4"])
    block = 2688 if name == "original" else 10752
    units = (block, block, block if name == "original" else 21504, block * 6)
    fields = ("strict4", "strict8", "joint", "override")
    series = []
    for key, label in (
        ("P74B", "P74B · Semantic"),
        ("P78", "P78 · Support model"),
        ("factor", "P81 · Retrieval"),
        ("shuffled", "P81 · Shuffled roles"),
        ("swap_S_Q", "P81 · Exchanged acts"),
        ("no_audio", "P81 · No audio"),
        ("oracle_text", "P81 · Supplied text decisions"),
        ("true_act", "P81 · Supplied act"),
    ):
        scores = earlier["factor"] if key == "P78" else target["metrics"][key]
        values = [measured(scores[f], n) for f, n in zip(fields, units, strict=True)]
        row = entry(
            key,
            label,
            values,
            f"{target['actors']} actor slots",
            key not in ("P74B", "P78", "factor"),
        )
        if key in ("P74B", "shuffled"):
            contrasts = [target["paired"][f][key] for f in fields]
            row["paired"] = [[-c["interval"][1], -c["interval"][0]] for c in contrasts]
            row["detail"] += (
                f" · all states vs retrieval, {contrasts[2]['losses']:,} gains and {contrasts[2]['wins']:,} losses"
            )
        series.append(row)

    base = target["metrics"]["P60"]
    label = "P60"
    if name == "transfer":
        prior = d["p62"]["results"]["panels"]["full"]["arms"]["marginal"]
        checked(prior["strict4"], base["strict4"])
        checked(prior["override_accuracy"], base["override"])
        label = "P62"
    values = [measured(base[f], n) for f, n in zip(fields, units, strict=True)]
    series.insert(
        0,
        entry(
            label,
            "P62 · P60 transferred" if label == "P62" else "P60 · Act conditioned",
            values,
            "Reused recordings",
        ),
    )
    names = [
        f"{label} · {n:,}"
        for label, n in zip(
            ("All four", "All eight", "All states", "Override"), units, strict=True
        )
    ]
    return panel(f"p81_{name}", title, series, names, reference="factor")


def oracle_panel(d):
    data = d["p81"]["results"]["panels"]["natural"]["text"]
    checked(data["texts"], 1536)
    rows = []
    for name, label in (
        ("P74B", "P74B · Semantic"),
        ("factor", "P81 · Retrieval"),
        ("oracle_override", "Supplied override"),
        ("oracle_polarity", "Supplied polarity"),
        ("oracle_support", "Supplied facts"),
        ("oracle_mode", "Supplied rule"),
        ("oracle_all", "All decisions supplied"),
    ):
        metric = data["known_act"][name]
        rows.append(
            entry(
                name,
                label,
                [fraction(metric["all_three"], 1536)],
                "One vote per history",
                name.startswith("oracle_"),
            )
        )
    return panel(
        "p81_oracles",
        "P81 · With the speech act supplied",
        rows,
        ["Three actions · 1,536"],
        reference="factor",
    )


def cue_charts(d):
    cue, transfer = d["p57c"], d["p59"]["groups"]["all"]
    first, extended = [], []
    for key, label in (
        ("matched", "297M"),
        ("small", "10M"),
        ("wide", "178M"),
        ("shuffled", "Shuffled cues"),
    ):
        older = cue["arms"][key]
        newer = transfer["arms"][key]["acoustic"]
        first.append(
            entry(
                key,
                label,
                [
                    fraction(older["strict_pairs"], checked(cue["pairs"], 36)),
                    fraction(older["correct"], checked(cue["clips"], 72)),
                ],
                "18 actors",
                key == "shuffled",
            )
        )
        extended.append(
            entry(
                key,
                label,
                [
                    measured(newer["both"], 96, "hits"),
                    measured(newer["accuracy"], 192, "hits"),
                ],
                "24 actors · both takes",
                key == "shuffled",
            )
        )
    first.append(
        entry(
            "hard",
            "Earlier hard cue",
            [
                fraction(cue["arms"]["hard"]["strict_pairs"], 36),
                fraction(cue["arms"]["hard"]["correct"], 72),
            ],
        )
    )
    return [
        panel(
            "p57_cue",
            "P57 · Neutral or sad",
            first,
            ["Both · 36", "Clips · 72"],
            reference="hard",
        ),
        panel(
            "p59_cue",
            "P59 · Expanded RAVDESS",
            extended,
            ["Both · 96", "Clips · 192"],
            reference="wide",
        ),
    ]


def exception_panel(d, name, key, title):
    ratio = 4 if name == "novel" else 1
    specs = (
        ("strict4", "All four", 288),
        ("joint8", "All eight", 144),
        ("exception4", "Exceptions", 72),
        ("fixed", "Fixed", 576),
    )
    rows = []
    for arm, tag, label in (
        ("p49_absolute", "P49", "Original"),
        ("matched", "P57", "Factored"),
    ):
        metrics = d["p57"]["panels"][name]["arms"][arm]["metrics"]
        rows.append(
            entry(
                tag,
                f"{tag} · {label}",
                [measured(metrics[f], ratio * n, "hits") for f, _, n in specs],
            )
        )
    for tag, label in (
        ("P58", "Local choice"),
        ("P61", "Contrastive"),
        ("P68", "Shared update"),
        ("P76", "Scoped choice"),
        ("P79", "Scoped update"),
    ):
        record = d[tag.lower()]["panels"][name]
        hits = record["arms"]["matched"]["hits"]
        values = [
            fraction(hits[f], checked(record["denominators"][f], n * ratio))
            for f, _, n in specs
        ]
        rows.append(
            entry(tag, f"{tag} · {label}", values, "18 actors · reused recordings")
        )
    return panel(
        key,
        title,
        rows,
        [f"{label} · {ratio * n:,}" for _, label, n in specs],
        reference="P58",
    )


def history_panel(d):
    older = d["p59"]["groups"]["all"]["arms"]["matched"]["metrics"]
    latest = d["p79"]["panels"]["P59"]["groups"]["all"]["arms"]
    for key, prior in (
        ("P58", older),
        ("P68", d["p71"]["groups"]["P68"]["all"]["arms"]["matched"]["metrics"]),
        (
            "P76",
            d["p76"]["panels"]["P59"]["groups"]["all"]["arms"]["matched"]["metrics"],
        ),
    ):
        checked(prior["joint8"], latest[key]["metrics"]["joint8"])
    rows = []
    for name, title in {
        "P58": "P58 · Local choice",
        "P61": "P61 · Contrastive",
        "P68": "P68 · Shared update",
        "P76": "P76 · Scoped choice",
        "matched": "P79 · Scoped update",
        "lexical": "P79 · Lexical",
        "no_nli": "P79 · No NLI",
        "p49_only": "P79 · P49 only",
        "shuffled": "P79 · Shuffled audio",
        "oracle": "P79 · Supplied cue",
        "oracle_support": "P79 · Supplied evidence",
    }.items():
        metrics = latest[name]["metrics"]
        values = [
            measured(metrics[f], n, "hits")
            for f, n in (
                ("joint8", 5760),
                ("exception_joint8", 3840),
                ("core_joint8", 1920),
                ("override", 15360),
                ("fixed", 7680),
            )
        ]
        rows.append(
            entry(
                name,
                title,
                values,
                "24 actors · 480 histories",
                name in ("shuffled", "oracle", "oracle_support"),
            )
        )
    return panel(
        "p79_transfer",
        "P79 · New histories",
        rows,
        [
            "All eight · 5,760",
            "Exceptions · 3,840",
            "Core · 1,920",
            "Override · 15,360",
            "Fixed · 7,680",
        ],
        reference="P58",
    )


def facts(rows, key, label, metrics, n, control=False):
    checked(metrics["rows"], n)
    values = [fraction(metrics[f], n) for f in ("strict", "action", "fact", "stopped")]
    detail = f"{metrics['distractor']} distractors · {metrics['hallucination']} unsupported · {metrics['capped']} capped"
    rows.append(entry(key, label, values, detail, control))


def evidence_charts(d):
    extraction = d["p73"]["result"]["p46"]
    prior = d["p63"]["result"]["p46"]["arms"]["contrast"]["groups"]["saved"]
    checked(
        prior["strict"], extraction["arms"]["p63_contrast"]["groups"]["saved"]["strict"]
    )
    evidence = d["p77"]["result"]["text"]["totals"]
    copied, absent, repeated = [], [], []
    for key, title in (
        ("p46", "P46 · Action hint"),
        ("p63_ce", "P63 · Copy"),
        ("p63_contrast", "P63 · Contrastive"),
        ("no_gap", "P73 · Contiguous"),
        ("span", "P73 · One gap"),
        ("swap", "P73 · Swap"),
    ):
        facts(
            copied,
            key,
            title,
            extraction["arms"][key]["groups"]["saved"],
            384,
            key == "swap",
        )
    for key, title in (
        ("p73", "P73 · Span"),
        ("true", "P77 · Evidence"),
        ("permuted", "P77 · Permuted"),
    ):
        facts(absent, key, title, evidence[key]["neither"], 128, key == "permuted")
        if key != "p73":
            facts(copied, key, title, evidence[key]["saved"], 384, key == "permuted")
    for key, title in (("d38", "D38 · Step pointer"), ("span", "P73 · Span")):
        scores = [
            fraction(extraction["d38"][s][key]["saved"], 48) for s in ("seen", "extra")
        ]
        repeated.append(entry(key, title, scores, "4 topics per set"))
    metrics = ["Strict", "Action", "Fact", "Stopped"]
    return [
        panel(
            "p73_copy", "P73 · Stored facts", copied, metrics, reference="p63_contrast"
        ),
        panel(
            "p77_missing",
            "P77 · Neither fact supplied",
            absent,
            metrics,
            reference="p73",
        ),
        panel(
            "p73_d38",
            "P73 · Reused decode cases",
            repeated,
            ["Seen · 48", "Additional · 48"],
            reference="d38",
        ),
    ]


def grounding(d):
    result = d["p82"]["result"]
    metrics = (
        ("full_strict", 1728),
        ("strict_factual", 4608),
        ("strict_neither", 4608),
    )
    rows = []
    for key, label in (
        ("plain", "P73 · Span"),
        ("supported", "P77 · Evidence"),
        ("placebo", "Permuted gate"),
        ("supported_zero", "Zero action"),
        ("inverted", "Inverted action"),
        ("shuffled", "Shuffled actions"),
    ):
        values = [measured(result["endpoints"][key][f], n, "hits") for f, n in metrics]
        detail = "48 tasks · four wordings"
        if key in ("supported", "placebo"):
            counts = result["gates"][key]["false_permit"]
            detail += f" · {counts['hits']:,}/{counts['n']:,} false permits"
        rows.append(
            entry(key, label, values, detail, key not in ("plain", "supported"))
        )
    return panel(
        "p82_transfer",
        "P82 · Changed evidence",
        rows,
        ["All four · 1,728", "Fact · 4,608", "Neither · 4,608"],
        reference="plain",
    )


def style_panel(d):
    data = d["p80"]["audit"]
    rows = []
    for name, label in (
        ("soft", "Predicted style"),
        ("full", "Style + acoustic residual"),
        ("speed", "Speed"),
        ("emotion", "Emotion"),
        ("hard_emotion", "Hard emotion"),
        ("other_context", "Other context"),
        ("shuffled", "Shuffled input"),
        ("pair_swap", "Exchanged input"),
    ):
        stats = data["arms"][name]
        n = checked(stats["dyads"], 83)
        values = [
            fraction(stats["both"], n),
            fraction(stats["assignment"], n),
            fraction(stats["turns"], 2 * n),
        ]
        rows.append(
            entry(
                name,
                label,
                values,
                f"{stats['eligible']} eligible pairs · {stats['assignment_ties']} ties",
                name in ("other_context", "shuffled", "pair_swap"),
            )
        )
    contrast = data["inference"]["pointwise_full_minus_control"]["soft"]
    rows[1]["paired"] = [[contrast["low"], contrast["high"]], None, None]
    return panel(
        "p80_style",
        "P80 · StyleTalk reference choice",
        rows,
        ["Both · 83", "Assignment · 83", "Turns · 166"],
        reference="soft",
    )


def aeq_chart(report, hearing):
    subset = "acoustic" if hearing else "reply"
    arms = report[subset]["populations"]["same"]["arms"]
    fields = (
        ("routed_both", "raw_both", "relative_both")
        if hearing
        else ("likelihood_both", "overlap_both", "joint_both")
    )
    names = {
        "small": "10M",
        "wide": "178M",
        "gated": "297M",
        "late": "297M · Late",
        "pair": "24 layers",
    }
    if not hearing:
        names.update(
            true_cue="Requested cue", neutral_only="Always neutral", no_tone="No tone"
        )
    rows = []
    for name, label in names.items():
        items = [arms[name][k] for k in fields]
        values = [measured(m, 107, "successes") for m in items]
        row = entry(
            name,
            label,
            values,
            "107 same-voice pairs",
            name in ("true_cue", "no_tone", "neutral_only"),
        )
        row["intervals"] = [[x["low"], x["high"]] for x in items]
        rows.append(row)
    if hearing:
        return panel(
            "aeq_hear",
            "AEQ · Hearing both deliveries",
            rows,
            ["Routed labels", "Raw labels", "Two-way choice"],
            reference="wide",
        )
    return panel(
        "aeq_reply",
        "AEQ · Replying to both",
        rows,
        ["Likelihood", "Character overlap", "Both metrics"],
        reference="wide",
    )


def panels(root):
    data = {}
    for key, (name, digest) in REPORTS.items():
        verify(root, name, digest)
        data[key] = read(root, name)
    checked(data["aeqr"]["acoustic_test_sha256"], REPORTS["aeqc"][1])
    return [
        *topic_charts(data),
        *question_charts(data),
        status_panel(data, "original", "P81 · Original rules"),
        status_panel(data, "transfer", "P81 · Reworded rules"),
        status_panel(data, "natural", "P81 · Four writing styles"),
        oracle_panel(data),
        *cue_charts(data),
        exception_panel(data, "p45", "p79_original", "P79 · Original exceptions"),
        exception_panel(data, "novel", "p79_novel", "P79 · Reworded exceptions"),
        history_panel(data),
        *evidence_charts(data),
        grounding(data),
        style_panel(data),
        aeq_chart(data["aeqc"], True),
        aeq_chart(data["aeqr"], False),
    ]
