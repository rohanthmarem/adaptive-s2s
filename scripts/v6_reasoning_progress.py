import math

if __package__:
    from .v6_followup_charts import read, verify
    from .v6_perception_charts import entry, panel
else:
    from v6_followup_charts import read, verify
    from v6_perception_charts import entry, panel


SUITES = {
    "Fact recall": ("d36_saved", "d38_repeat", "d38_extra"),
    "Decode costs": ("d36_time", "d38_repeat_time", "d38_extra_time", "d37_preview"),
    "Rule selection": ("p48_scope", "p53_original", "p53_fresh", "p53_stress"),
    "Recorded cues": ("p48_actors", "p49_original", "p49_wording"),
    "Perceived intensity": ("p51c_pairs", "p52_five", "p52_controls"),
    "Rule references": ("p55_original", "p55_reuse", "p55_change"),
}
REPORTS = {
    "../decode/fact_pointer/result": "301b21dc6cf974e503e9f56db0eb74f41bf8b06d2f965a0493a7da5b31bf6559",
    "../decode/first_sentence/eligibility": "c5670792c57db53cd52c459f6e6494ac5eaf79b95aff055892cc831d1e737063",
    "../decode/step_pointer/result": "9619122f99022722564a51e3dfc4697cbc521a3a78f28e025c480972ddb1d172",
    "scope_validation": "7fc0c562de35503cd38102282006b1cdcd2ca2ed48af617de97cba172ab8a08b",
    "tone_memory_score": "7d00625ac1d8374c7c25d0acd3bc17a32a94db00131767cabbfb7dccabdd1b0d",
    "paired_strength_test": "5e0f08bdfc096eb38a6f3bbe93ede32f0589d27bb5d87c1b4c2b1090fb44e725",
    "strength_transfer_test": "5b069d8b58eb6200e8223d9b310479151f4b06ef5ff82c549a9d221423ad0038",
    "scope_router_validation": "2341590d0a4187d29692c9e41e02fe6d043be9b38b36c8404a7313d3c6ac9960",
    "scope_links_score": "34dd2b242130deca92499575b927c6eaabed99fd8debf48d7253c84fd040fd9f",
}


def rate(item, n, key="wins"):
    if item["n"] != n or not 0 <= item[key] <= n:
        raise ValueError("Changed denominator or hit count")
    value = item[key] / n
    if not math.isclose(item.get("rate", value), value, abs_tol=1e-12):
        raise ValueError("Rate disagrees with counts")
    return value


def bounds(item):
    return [item["low"], item["high"]]


def reversed_ci(interval):
    low, high = interval
    return [-high, -low]


def relative_to_reference(row, reference, contrasts, field="delta"):
    paired = []
    for value, base, contrast in zip(row["values"], reference["values"], contrasts, strict=True):
        if contrast is None:
            paired.append(None)
            continue
        if not math.isclose(base - value, contrast[field], abs_tol=1e-12):
            raise ValueError("Paired contrast disagrees with chart reference")
        paired.append(reversed_ci(bounds(contrast)))
    row["paired"] = paired


def generated(tag, title, data, decoding, original):
    labels = {
        "pointer": "D36 · Number" if original else "D38 · Number + step",
        "baseline": "P46 · Action hint" if original else "D36 · Number",
        "swap": "Number swapped",
        "flip": "Action reversed",
    }
    scores, costs = [], []
    delta = data["pointer_minus_baseline"]["saved"]
    if len(delta["block_deltas"]) != 4 or delta["rows"] != 48:
        raise ValueError("Expected four synthetic topic blocks")
    for key, label in labels.items():
        arm = data["arms"][key]
        saved, absent, cross = (arm[k] for k in ("saved", "neither", "cross"))
        speed = decoding[key]
        if (
            (saved["rows"], absent["rows"], cross["rows"], speed["rows"]) != (48, 16, 48, 64)
            or speed["generated_including_stop"] - speed["post_prefill_positions"] != 64
        ):
            raise ValueError("Changed generation cohort or token count")
        detail = f"4 topic blocks · {saved['strict']}/48 saved"
        if key == "pointer":
            detail += f" · {delta['gains']} gains · {delta['losses']} losses"
        scores.append(entry(key, label, [
            saved["strict"] / 48,
            saved["fact"] / 48,
            saved["action"] / 48,
            absent["strict"] / 16,
            cross["blocks_all_strict"] / 4,
        ], detail, key != "pointer"))
        times = [
            speed[stage][percentile] / 1e6
            for stage in ("response_ns", "first_token_ns")
            for percentile in ("p50", "p95")
        ]
        times.append(speed["mean_later_token_ns"] / 1e6)
        detail = f"T4 · 64 replies · {speed['generated_including_stop']} tokens incl. stops"
        costs.append(entry(key, label, times, detail, key != "pointer"))
    return [
        panel(
            tag + ("_saved" if original else ""), title + " · Synthetic replies", scores,
            ["Strict · 48 saved", "Fact · 48", "Action · 48", "Neither · 16", "All 12 · 4 blocks"],
            reference="baseline",
        ),
        panel(
            tag + "_time", title + " · T4 decode", costs,
            ["Reply p50 ↓", "Reply p95 ↓", "First token p50 ↓", "First token p95 ↓", "Later token mean ↓"],
            "ms", "baseline",
        ),
    ]


def decode(root, name, data):
    folder = name.rsplit("/", 1)[0]
    verify(root, folder + "/plan", data["protocol"])
    verify(root, folder + "/predictions", data["predictions"])
    predicted = read(root, folder + "/predictions")
    if (
        predicted["study"] != data["study"]
        or predicted["job"] != data["job"]
        or predicted["protocol"] != data["protocol"]
        or predicted["run"]["device"] != "Tesla T4"
    ):
        raise ValueError("Unmatched T4 timing receipt")
    verify(root, folder + "/inputs", predicted["inputs"])
    summary = predicted["summary"]
    if data["study"] == "D36":
        return generated("d36", "D36", data["assessment"], summary["decoding"], True)
    replay = data["D36_path_replay"]
    if replay["exact"] != 64 or replay["rows"] != 64 or replay["differences_including_padding"]:
        raise ValueError("Changed D36 replay on original topics")
    rows = []
    for key, tag, title in (
        ("seen", "d38_repeat", "D38 · Original 4"),
        ("extra", "d38_extra", "D38 · Additional 4"),
    ):
        rows.extend(generated(tag, title, data["strata"][key], summary["strata"][key]["decoding"], False))
    return rows


def preview(root, data):
    verify(root, "../decode/first_sentence/plan_v2", data["plan"])
    verify(root, "tone_attention_predictions", data["input"])
    m = data["summary"]
    usable, discarded = m["usable"], m["false_positives"]
    replies, proposals = m["replies"], m["predicted"]
    reasons = m["would_discard"]
    if (
        (m["situations"], replies, proposals) != (73, 292, 260)
        or m["timing_measured"] or m["audio_rendered"] or m["acoustic_evidence"]
        or m["predictions_sha256"] != data["input"] or m["arm"] != "context"
        or usable != m["matched"] or usable + discarded != proposals
        or sum(reasons.values()) != discarded
    ):
        raise ValueError("Inconsistent text preview counts")
    chart = panel(
        "d37_preview", "D37 · Text preview eligibility",
        [
            entry("usable", "Usable", [usable / replies, usable / proposals],
                  f"{usable}/{m['eligible_retrospective']} eligible · {m['usable_situations']}/73 situations"),
            entry("discard", "Discarded", [discarded / replies, discarded / proposals],
                  f"{reasons['repeated_trigram']} repeated · {reasons['incomplete']} incomplete · {reasons['blocked']} blocked", True),
        ],
        ["292 text replies", "260 proposals"], reference="usable",
    )
    return [chart]


SCOPE_ARMS = {
    "attention": "P48 · Attention",
    "mean": "P48 · Mean",
    "shuffled": "P48 · Shuffled",
    "reader": "P48 · Reader",
    "reader_shuffled": "P48 · Reader shuffled",
    "p43_attention": "P43 · Attention",
    "p43_mean": "P43 · Mean",
    "p43_shuffled": "P43 · Shuffled",
    "p44_reader": "P44 · Reader",
    "p44_reader_shuffled": "P44 · Reader shuffled",
    "base": "Base",
}
ROUTER_ARMS = {
    "routed": "Router",
    "outcome": "Outcome only",
    "polarity": "Polarity",
    "no_query": "No query",
    "uniform": "Uniform",
    "drop_query": "Query removed",
    "swap_values": "Values swapped",
    "cue_swap": "Cue swapped",
    "word_swap": "Words swapped",
    "no_tag": "No tag",
    "neutral": "Neutral",
}
CHOICES = (("strict4", "All four", 128), ("checkerboard", "Conflict", 64), ("joint8", "All eight", 64))
RECORDED = (
    ("strict4", "All four", 288),
    ("checkerboard", "Conflict", 144),
    ("joint8", "All eight", 144),
    ("reversal4", "Reversal", 144),
    ("licensed", "Licensed", 576),
    ("fixed", "Fixed", 576),
    ("exception4", "Exception", 72),
)


def columns(metrics, scale=1):
    return [f"{label} · {n * scale:,}" for _, label, n in metrics]


def seeds(counts):
    return ", ".join(map(str, counts))


def scope(root, data):
    verify(root, "scope_predictions", data["predictions"])
    synthetic = data["result"]["p48"]
    actors = data["result"]["p45"]
    if actors["actors"] != 18 or len(synthetic["arms"]["attention"]["per_seed"]["strict4"]) != 3:
        raise ValueError("Changed P48 evaluation")
    choices, recorded = [], []
    for key, label in SCOPE_ARMS.items():
        scores = synthetic["arms"][key]["oracle"]
        detail = f"8 topic pairs · {scores['all']['wins']}/640 choices"
        choices.append(entry(key, label, [rate(scores[k], n) for k, _, n in CHOICES], detail, key != "attention"))
        gated = actors["arms"][key]["gated"]
        detail = f"18 reused actors · all four by seed {seeds(gated['strict4']['per_seed'])}"
        row = entry(key, label, [rate(gated[k], n, "mean") for k, _, n in RECORDED], detail, key != "attention")
        if key == "attention":
            row["intervals"] = [bounds(actors["intervals"][k]) for k, _, _ in RECORDED]
        else:
            paired = actors["paired"]["scorers"][key]
            relative_to_reference(row, recorded[0], [paired[k] for k, _, _ in RECORDED])
        recorded.append(row)
    for key, label in (
        ("raw_no_tag", "No tag"),
        ("ingress_neutral", "Neutral"),
        ("swapped", "Cue swapped"),
        ("words_swapped", "Words swapped"),
    ):
        scores = synthetic["arms"]["attention"]["controls"][key]
        choices.append(entry(key, label, [rate(scores[k], n) for k, _, n in CHOICES], "8 topic pairs", True))
    return [
        panel("p48_scope", "P48 · Synthetic choices", choices, columns(CHOICES), reference="attention"),
        panel("p48_actors", "P48 · Recorded choices · Seed mean", recorded, columns(RECORDED), reference="attention"),
    ]


def router_panel(tag, title, names, datasets):
    rows, labels = [], []
    for prefix, _ in datasets:
        labels.extend(prefix + name for name in columns(CHOICES))
    for key, label in names.items():
        scores, intervals, contrasts, counts = [], [], [], []
        for prefix, data in datasets:
            arm = data["arms"][key]
            counts.append(prefix + seeds(arm["per_seed"]["strict4"]))
            for metric, _, n in CHOICES:
                ci = arm["intervals"][metric]
                if len(ci["per_pair"]) != 8 or ci["width"] * 8 != n:
                    raise ValueError("Expected eight complete topic pairs")
                scores.append(rate(arm["oracle"][metric], n))
                intervals.append(bounds(ci))
                if key != "routed":
                    contrasts.append(data["routed_minus"][key][metric])
        detail = "8 topic pairs · all four by seed " + " · ".join(counts)
        row = entry(key, label, scores, detail, key != "routed")
        row["intervals"] = intervals
        if key != "routed":
            relative_to_reference(row, rows[0], contrasts)
        rows.append(row)
    return panel(tag, title, rows, labels, reference="routed")


def router(root, data):
    verify(root, "scope_router_plan", data["protocol"])
    verify(root, "scope_router_predictions", data["predictions"])
    verify(root, "scope_predictions", data["p48_predictions"])
    d = data["result"]
    all_arms = ROUTER_ARMS | SCOPE_ARMS
    return [
        router_panel("p53_original", "P53 · Original synthetic choices", all_arms, [("", d["p48"])]),
        router_panel("p53_fresh", "P53 · New synthetic choices", all_arms, [("", d["fresh"])]),
        router_panel("p53_stress", "P53 · Synthetic controls", ROUTER_ARMS,
                     [("Alias · ", d["alias"]), ("Decoy · ", d["decoy"])]),
    ]


def memory(root, data):
    for key, name in (("plan", "plan"), ("protocol", "fit_plan"), ("fit", "fit"), ("predictions", "predictions")):
        verify(root, "tone_memory_" + name, data["source"][key])
    if (data["actors"], data["coverage"]["probes"], data["bootstrap"]["unit"]) != (18, 72, "actor"):
        raise ValueError("Changed P49 actor cohort")
    labels = {
        "absolute": "Continuous cue",
        "hard": "Hard cue",
        "shuffled": "Shuffled",
        "exchange": "Delivery swapped",
        "other_actor": "Other actor",
        "other_words": "Other words",
        "words_swapped": "Words swapped",
        "neutral": "Neutral",
        "constant": "Constant",
        "constant_fit": "Constant training",
        "prior_only": "Prior only",
        "off": "Disabled",
        "relative": "Relative cue",
        "foreign_relative": "Relative · Donor training",
        "relative_foreign": "Relative · Donor cue",
        "neutral_rule": "Neutral rule",
    }
    charts = []
    for name, tag, title, blocks in (
        ("p45", "p49_original", "P49 · Original wording", 1),
        ("novel", "p49_wording", "P49 · New wording", 4),
    ):
        cohort = data["panels"][name]
        if cohort["blocks"] != blocks:
            raise ValueError("Different P49 prior count")
        rows = []
        for key, label in labels.items():
            arm = cohort["arms"][key]
            values = [rate(arm["metrics"][k], n * blocks, "hits") for k, _, n in RECORDED]
            detail = f"18 reused actors · 72 recordings · {arm['metrics']['strict4']['hits']}/{288 * blocks} quartets"
            row = entry(key, label, values, detail, key != "absolute")
            row["intervals"] = [bounds(arm["actor_intervals"][k]) for k, _, _ in RECORDED]
            if key in cohort["absolute_minus"]:
                contrasts = cohort["absolute_minus"][key]
                relative_to_reference(row, rows[0], [contrasts[k] for k, _, _ in RECORDED], "estimate")
            rows.append(row)
        charts.append(panel(tag, title + " · Recorded choices", rows, columns(RECORDED, blocks), reference="absolute"))
    return charts


PROSODY = {
    "ordered": "Ordered prosody",
    "energy": "Energy",
    "global": "Global statistics",
    "sorted": "Sorted",
    "shuffled": "Shuffled",
    "shift": "Time shift",
    "foreign": "Other actor",
    "acted": "Acted supervision",
    "literal": "Requested level",
    "first": "First take",
    "second": "Second take",
}


def concordance(item, pairs, field):
    ties = item["human_ties"] + item["model_ties"] - item["both_tied"]
    score = (item["wins"] + 0.5 * ties) / pairs
    if item["wins"] + item["losses"] + ties != pairs or not math.isclose(score, item[field]):
        raise ValueError("Different matched take or tie counts")
    return item[field]


def take_pairs(root, data):
    verify(root, "paired_strength_plan", data["sources"]["plan"])
    verify(root, "paired_strength_predictions", data["ancestors"]["predict"])
    verify(root, "perceived_strength_fit", data["ancestors"]["fit"])
    metrics = data["result"]["metrics"]
    distinct = data["result"]["distinct"]
    for name, pairs, actors in (("all", 720, 24), ("legacy", 150, 5)):
        cohort = metrics[name]["support"]
        if (cohort["pairs"], cohort["speakers"], cohort["ratings"]) != (pairs, actors, 20 * pairs):
            raise ValueError("Different matched take cohort")
    if distinct["pairs"] != 719:
        raise ValueError("Different duplicate sensitivity analysis")
    rows = []
    for key, label in PROSODY.items():
        all_pairs = metrics["all"]["arms"][key]
        reused = metrics["legacy"]["arms"][key]
        scores = [
            concordance(all_pairs, 720, "concordance"),
            distinct["arms"][key]["concordance"],
            concordance(reused, 150, "concordance"),
        ]
        detail = f"½ credit per tie · human ties {all_pairs['human_ties']}/720 · {reused['human_ties']}/150"
        row = entry(key, label, scores, detail, key != "ordered")
        row["intervals"] = [all_pairs["ci95"], None, reused["ci95"]]
        if key != "ordered":
            row["paired"] = [reversed_ci(all_pairs["paired_ci95"]), None, reversed_ci(reused["paired_ci95"])]
        rows.append(row)
    chart = panel(
        "p51c_pairs", "P51C · Take concordance", rows,
        ["720 pairs · 24 actors", "719 distinct pairs", "150 pairs · 5 reused actors"], reference="ordered",
    )
    return [chart]


def transfer(root, data):
    verify(root, "strength_transfer_plan", data["sources"]["plan"])
    verify(root, "strength_transfer_predictions", data["ancestors"]["predict"])
    verify(root, "strength_transfer_fit", data["ancestors"]["fit"])
    results = data["result"]["metrics"]
    support = results["human"]
    if (
        (support["pairs"], support["speakers"], results["permutations"]) != (150, 5, 32)
        or results["primary"] != "gated_20-minus-ordered"
    ):
        raise ValueError("Different five-actor comparison")
    arms, contrasts = results["arms"], results["contrasts"]
    primary = contrasts[results["primary"]]
    detail = "5 reused actors · 150 pairs · ½ credit per tie"
    bundles = {
        "gated": "Gated",
        "small": "Small",
        "wide": "Wide",
        "late": "Late",
        "raw": "Raw",
        "pair": "Pair",
        "earlier": "Earlier",
        "acted_tail": "Acted",
        "aligned_tail": "Aligned",
        "wave_only": "Waveform only",
        "chunk_only": "Chunks only",
        "deep_only": "Deep only",
    }
    views = []
    for key, label in bundles.items():
        scores = [arms[f"{key}_{width}"] for width in (20, 8, 160)]
        report = contrasts[key + "_20-minus-ordered"]
        note = f"5 reused actors · 150 pairs · width 20 · {report['actor_wins']}/5 wins · p={report['p_two_sided']}"
        row = entry(key, label, [concordance(s, 150, "mean") for s in scores], note, key != "gated")
        row["intervals"] = [s["ci95"] for s in scores]
        row["paired"] = [report["ci95"], None, None]
        views.append(row)
    ordered = arms["ordered"]
    baseline = entry("ordered", "Ordered prosody", [concordance(ordered, 150, "mean")] * 3, detail, True)
    baseline["intervals"] = [ordered["ci95"]] * 3
    views.append(baseline)
    labels = {
        "gated_20": "Gated · 20",
        "gated_8": "Gated · 8",
        "gated_160": "Gated · 160",
        "gated_hard": "Hard labels",
        "gated_logits": "Logits",
        "gated_posterior": "Posterior",
        "gated_permuted": "Permuted",
        "gated_acted": "Acted supervision · Gated",
        "gated_foreign": "Other actor · Gated",
        "duration": "Duration",
        **PROSODY,
    }
    controls = []
    for key, label in labels.items():
        score = arms[key]
        row = entry(key, label, [concordance(score, 150, "mean")], detail, key != "gated_20")
        row["intervals"] = [score["ci95"]]
        if key != "gated_20":
            comparison = contrasts["gated_20-minus-" + key]
            row["paired"] = [reversed_ci(comparison["ci95"])]
        else:
            row["detail"] = f"5 reused actors · 150 pairs · vs ordered · two-sided p={primary['p_two_sided']}"
        controls.append(row)
    return [
        panel("p52_five", "P52 · 5 reused actors", views,
              ["Width 20 · 150 pairs", "Width 8 · 150 pairs", "Width 160 · 150 pairs"], reference="ordered"),
        panel("p52_controls", "P52 · Controls · 5 reused actors", controls,
              ["Concordance · 150 pairs"], reference="gated_20"),
    ]


LINKS = (
    ("core_address4", "Address · 4", 1024),
    ("core_binding8", "Binding · 8", 1024),
    ("strict4", "All four", 2048),
    ("checkerboard", "Conflict", 1024),
    ("joint8", "All eight", 1024),
    ("fixed", "Fixed", 4096),
    ("exception", "Exception", 2048),
    ("all_orders", "All orders", 128),
)


def links(root, data):
    verify(root, "scope_links_plan", data["signature"]["protocol"])
    for stage in ("audit", "fit", "predict", "replay"):
        verify(root, "scope_links_" + stage, data["previous"][stage])
    labels = {
        "linked": "Linked",
        "binder": "Binder",
        "one_hop": "One hop",
        "no_context": "No context",
        "shuffled": "Shuffled",
        "crossed": "Crossed",
        "lexical": "Lexical",
        "oracle_support": "Oracle support",
    }
    charts, changes = [], []
    for name, tag, title in (
        ("p48", "p55_original", "P48 pairs"),
        ("fresh", "p55_reuse", "P53 pairs"),
    ):
        group = data["record"][name]
        rows = []
        for key, label in labels.items():
            arm = group["arms"][key]["mean"]
            scores = [rate(arm[k], n, "hits") for k, _, n in LINKS]
            detail = f"8 reused topic pairs · {arm['core_binding8']['hits']}/1,024 bindings"
            row = entry(key, label, scores, detail, key != "linked")
            if key != "linked":
                contrasts = group["linked_minus"][key]
                relative_to_reference(row, rows[0], [contrasts[k] for k, _, _ in LINKS[:-1]] + [None])
            rows.append(row)
        charts.append(panel(tag, f"P55 · Synthetic choices · {title}", rows, columns(LINKS), reference="linked"))
        address, binding = [group["linked_minus"]["binder"][k] for k, _, _ in LINKS[:2]]
        for item in (address, binding):
            if (
                len(item["net_by_pair"]) != 8 or item["per_pair_n"] != 128
                or sum(item["net_by_pair"]) != item["gain"] - item["loss"]
            ):
                raise ValueError("Changed P55 topic pairing")
        changes.append({
            "id": name,
            "label": title,
            "control": False,
            "detail": (
                f"8 reused topic pairs · binding +{binding['pair_wins']} −{binding['pair_losses']} pairs · "
                f"+{binding['gain']} −{binding['loss']} groups"
            ),
            "values": [address["delta"], binding["delta"]],
            "intervals": [bounds(address), bounds(binding)],
        })
    charts.append(panel("p55_change", "P55 · Linked − binder", changes, columns(LINKS[:2]), "pp", None))
    return charts


def panels(root):
    builders = {
        "../decode/first_sentence/eligibility": preview,
        "scope_validation": scope,
        "tone_memory_score": memory,
        "paired_strength_test": take_pairs,
        "strength_transfer_test": transfer,
        "scope_router_validation": router,
        "scope_links_score": links,
    }
    charts = []
    for name, digest in REPORTS.items():
        if not (root / f"{name}.json").is_file():
            continue
        verify(root, name, digest)
        data = read(root, name)
        if name.endswith("/result"):
            charts.extend(decode(root, name, data))
        elif name in builders:
            charts.extend(builders[name](root, data))
        else:
            raise ValueError(f"Unknown reasoning report {name}")
    return charts
