from math import isclose, isfinite
from statistics import fmean

if __package__:
    from .v6_perception_charts import entry, panel
    from .v6_prosem_charts import PAIRS, READERS, verify
else:
    from v6_perception_charts import entry, panel
    from v6_prosem_charts import PAIRS, READERS, verify


ENCODERS = {
    "wide": "72M",
    "continued": "18M · continued",
    "joint": "18M · original",
    "guided_medium232_29": "10M",
    "v5": "v5",
    "causal42": "42 features",
    "rms_duration": "Level + length",
}
OBJECTIVES = ("distribution", "plurality", "expressed")


def agree(first, second):
    if not isclose(first, second, abs_tol=1e-8):
        raise ValueError("Inconsistent scores")


def verified_mean(row, field):
    values = row["seeds"][field]
    if len(values) != 5 or not all(isfinite(v) for v in values):
        raise ValueError("Expected five complete runs")
    agree(row["mean"][field], fmean(values))
    return row["mean"][field]


def italian_probes(doc):
    left, right = "wide", "continued"
    if (
        doc["primary"] != "wide.distribution/continued.distribution"
        or doc["primary_metric"] != "uar_plurality"
        or doc["n"] != 1334
        or doc["actors"] != 88
        or doc["classes"]
        != ["anger", "disgust", "fear", "joy", "neutrality", "sadness", "surprise"]
        or doc["seed_order"] != [426, 427, 428, 429, 430]
        or doc["expressed_counts"] != [199, 197, 177, 192, 203, 177, 189]
        or doc["plurality_counts"] != [209, 153, 130, 164, 256, 206, 216]
        or set(doc["arms"]) != {f"{m}.{t}" for m in ENCODERS for t in OBJECTIVES}
    ):
        raise ValueError("Invalid Italian test panel")
    for source in doc["arms"].values():
        if source["plurality_ties"] != 142 or source["untied"]["n"] != 1192:
            raise ValueError("Changed plurality rule")
        for label in ("expressed", "plurality"):
            cells = source[label + "_confusion_sum"]
            if (
                len(cells) != 7
                or any(len(c) != 7 or min(c) < 0 for c in cells)
                or [sum(c) for c in cells] != [5 * n for n in doc[label + "_counts"]]
            ):
                raise ValueError("Invalid pooled confusion matrix")
            agree(
                fmean(c[i] / sum(c) for i, c in enumerate(cells)),
                verified_mean(source, "uar_" + label),
            )
            agree(
                sum(c[i] for i, c in enumerate(cells)) / (5 * doc["n"]),
                verified_mean(source, "accuracy_" + label),
            )

    def measure(field):
        result = []
        for key, display in ENCODERS.items():
            values = [verified_mean(doc["arms"][f"{key}.{obj}"], field) for obj in OBJECTIVES]
            row = entry(key, display, values, control=key != left)
            if key == left:
                bounds = []
                for obj, value in zip(OBJECTIVES, values, strict=True):
                    pair = doc["comparisons"][f"{left}.{obj}/{right}.{obj}"][field]
                    reference = doc["arms"][f"{right}.{obj}"]
                    agree(pair["delta"], value - verified_mean(reference, field))
                    expected = [
                        x - y
                        for x, y in zip(
                            doc["arms"][f"{left}.{obj}"]["seeds"][field],
                            reference["seeds"][field],
                            strict=True,
                        )
                    ]
                    if (
                        len(pair["seed_delta"]) != 5
                        or pair["clusters"] != doc["actors"]
                        or len(pair["interval95"]) != 2
                        or not all(map(isfinite, pair["interval95"]))
                        or pair["interval95"][0] > pair["interval95"][1]
                    ):
                        raise ValueError("Invalid paired evidence")
                    for observed, delta in zip(pair["seed_delta"], expected, strict=True):
                        agree(observed, delta)
                    bounds.append(pair["interval95"])
                row["paired"] = bounds
            result.append(row)
        return result

    training = ["Votes", "Plurality", "Actor"]
    return [
        panel("ita_probe", "Listener UAR", measure("uar_plurality"), training, reference=right),
        panel("ita_expressed", "Actor UAR", measure("uar_expressed"), training, reference=right),
        panel(
            "ita_training_loss",
            "Listener loss",
            measure("cross_entropy"),
            [t + " ↓" for t in training],
            "loss",
            right,
        ),
    ]


INTONATION = {
    "small_mix": "10M + pitch · 64 B",
    "pitch": "Pitch alone",
    "small_hidden": "10M · half packet",
    "pq": "10M · 64 B",
    "continued_mix": "18M + pitch · 64 B",
    "continued_pq": "18M · 64 B",
    "wide_mix": "72M + pitch · 64 B",
    "wide_pq": "72M · 64 B",
    "small": "10M · continuous",
    "small_contour": "10M + contour",
    "wide": "72M · continuous",
    "hand_pitch": "Hand-built · pitch",
    "hand_selected": "Hand-built · combined",
}
GENERATORS = {
    "pq": "10M · 64 B",
    "randomized": "Shuffled training",
    "small": "10M · continuous",
    "continued": "18M · continued",
    "wide": "72M",
    "contour": "10 raw channels",
    "constant": "Zeroed slots",
    "text": "Transcript only",
}


def interval(effect, delta, field):
    agree((effect["wins"] - effect["losses"]) / PAIRS, delta)
    if effect["wins"] + effect["losses"] > PAIRS or min(effect["wins"], effect["losses"]) < 0:
        raise ValueError("Invalid number of changed predictions")
    lower, upper = effect[field]
    if not -1 <= lower <= upper <= 1:
        raise ValueError("Invalid paired interval")
    return [lower, upper]


def intonation(doc):
    pooled, readers = doc["pooled"], doc["readers"]
    if set(pooled) != set(INTONATION) or set(readers) != set(READERS):
        raise ValueError("Unexpected pitch experiment")
    verify(pooled, list(readers.values()))

    def contrast(baseline):
        effect = doc["comparisons"]["small_mix_vs_" + baseline]["both"]
        if effect["clusters"] != 39 or effect["n"] != PAIRS:
            raise ValueError("Unexpected pitch comparison")
        delta = pooled["small_mix"]["share_pairs"] - pooled[baseline]["share_pairs"]
        agree(delta, effect["difference"])
        return interval(effect, delta, "ci95")

    main = contrast("pq")
    pitch = contrast("pitch")
    stable = all(r["small_mix"]["both"] >= r["pq"]["both"] for r in readers.values())
    material = pooled["small_mix"]["share_pairs"] - pooled["pq"]["share_pairs"] >= 0.05
    if doc["criteria"] != {
        "confidence": main[0] > 0,
        "minimum_gain": material,
        "consistent": stable,
        "packet_improved": stable and material and main[0] > 0,
        "credit_learned": pitch[0] > 0,
    }:
        raise ValueError("Inconsistent pitch ablation")
    rows = []
    separated = []
    for key, label in INTONATION.items():
        scores = pooled[key]
        note = f"{scores['both']:,} / {PAIRS:,} pairs"
        control = key not in ("small_mix", "continued_mix", "wide_mix")
        row = entry(
            key,
            label,
            [
                scores["share_pairs"],
                scores["share_utterances"],
                scores["macro_f1"],
                scores["all_readings"] / scores["phrases"],
            ],
            note,
            control,
        )
        by_reader = entry(
            key,
            label,
            [
                scores["share_pairs"],
                *(readers[s][key]["share_pairs"] for s in READERS),
                scores["within_tick"]["both"] / scores["within_tick"]["n"],
            ],
            note,
            control,
        )
        if key == "small_mix":
            row["paired"] = [main, None, None, None]
            by_reader["paired"] = [pitch, None, None, None]
        rows.append(row)
        separated.append(by_reader)
    return [
        panel(
            "ko_pitch_mix",
            "Pitch packets",
            rows,
            ["Both right", "Individual", "Macro F1", "All readings"],
            reference="pq",
        ),
        panel(
            "ko_pitch_ablation",
            "Pitch alone",
            separated,
            ["Both right", "Female test", "Male test", "Within 80 ms"],
            reference="pitch",
        ),
    ]


def verify_translations(arm, total, splits):
    for factor, block in [(1, total), *((2, s) for s in splits)]:
        if any(
            block[k] * factor != n for k, n in (("rows", 2552), ("pairs", PAIRS), ("phrases", 912))
        ):
            raise ValueError("Incomplete Korean translations")
        if block["free"]["shared_rows"] * factor != 2122 or block["free"]["wh_yn"] * factor != 482:
            raise ValueError("Translation subgroup changed")
        for kind in ("free", "likelihood"):
            part = block[kind]
            if (
                part["global"] + part["opposite"] + part["ties"] > block["pairs"]
                or block["free"]["identical"] * factor != 34
                or (
                    arm in ("text", "constant")
                    and (part["direction"] or part["global"] or part["opposite"])
                )
            ):
                raise ValueError("Inconsistent translation counts")
    for kind in ("free", "likelihood"):
        for field, count in total[kind].items():
            if field in ("mean_chrf", "shared_recall"):
                agree(count, fmean(x[kind][field] for x in splits))
            elif count != sum(x[kind].get(field, 0) for x in splits):
                raise ValueError("Inconsistent reader counts")


def translations(doc):
    pooled, speakers = doc["pooled"], doc["speakers"]
    if set(speakers) != set(READERS) or any(
        set(g) != set(GENERATORS) for g in [pooled, *speakers.values()]
    ):
        raise ValueError("Unexpected translation arms or readers")
    free, forced, content = [], [], []
    for key, label in GENERATORS.items():
        row = pooled[key]
        verify_translations(key, row, [block[key] for block in speakers.values()])
        actual, ranking = row["free"], row["likelihood"]
        control = key in ("constant", "randomized", "text", "contour")
        for tab, part in ((free, actual), (forced, ranking)):
            cells = [
                part["global"] / PAIRS,
                part["opposite"] / PAIRS,
                part["direction"] / PAIRS,
                part["wh_yn_global"] / 482,
            ]
            tab.append(entry(key, label, cells, f"{part['global']:,} / {PAIRS:,} pairs", control))
        content.append(
            entry(
                key,
                label,
                [
                    actual["mean_chrf"],
                    actual["shared_recall"],
                    actual["exact"] / row["rows"],
                    actual["limit"] / row["rows"],
                ],
                f"{actual['exact']} exact · {actual['limit']} capped",
                control,
            )
        )
    effect = doc["comparisons"]["pq_minus_randomized"]
    if effect["predicates"] != 39 or effect["pairs"] != PAIRS:
        raise ValueError("Unexpected translation comparison")
    for tab, metric in ((free, "global"), (forced, "likelihood")):
        delta = tab[0]["values"][0] - tab[1]["values"][0]
        agree(effect[metric]["delta"], delta)
        tab[0]["paired"] = [interval(effect[metric], delta, "ci"), None, None, None]
    names = ["Both closer", "Swapped ↓", "Net positive", "Wh vs yes/no"]
    return [
        panel("ko_generation", "Free translation", free, names, reference="randomized"),
        panel("ko_translate_loss", "Ranking", forced, names, reference="randomized"),
        panel(
            "ko_translate_words",
            "Content",
            content,
            ["chrF", "Shared recall", "Exact", "Capped ↓"],
            reference="randomized",
        ),
    ]


def apple_decode(original, other):
    if (
        other["original"] != original["blocks"]
        or original["stamp"] != other["stamp"]
        or len(set(original["blocks"] + other["blocks"])) != 8
        or other["passed"] != (original["result"]["passed"] and other["result"]["passed"])
        or original["result"]
        != {k: v for k, v in other["original_result"].items() if k != "lost_reference"}
    ):
        raise ValueError("Inconsistent replay settings")
    speed, agreement = [], []
    fields = ("same_tokens", "same_first", "same_stop", "same_text")
    for i, doc in enumerate((original, other), 1):
        result = doc["result"]
        n = result["pairs"]
        groups = result["by_arm"]
        times = result["all"]
        if (
            n != 32
            or times["count"] != n
            or set(groups) != {"audio", "zero", "swapped", "text"}
            or any(g["pairs"] != 8 for g in groups.values())
            or any(any(not 0 <= g[k] <= 8 for k in fields) for g in groups.values())
            or any(result[k] != sum(g[k] for g in groups.values()) for k in fields)
            or result["matching"]["count"] != result["same_tokens"]
            or any(
                not 0 <= times[metric]["faster"] <= n
                or any(
                    not isfinite(times[metric][key]) or times[metric][key] <= 0
                    for key in ("torch", "mlx", "ratio", "mean_ratio")
                )
                for metric in ("full_s", "first_s", "cpu_s")
            )
            or result["passed"]
            != (
                result["stable"]
                and result["same_tokens"] >= 31
                and result["new_unfinished"] == 0
                and times["full_s"]["ratio"] < 0.6
            )
        ):
            raise ValueError("Invalid paired Apple result")
        for backend, title in (
            ("torch", f"CPU · {i} thread" + ("s" if i == 2 else "")),
            ("mlx", f"MLX · run {i}"),
        ):
            speed.append(
                entry(
                    backend + str(i),
                    title,
                    [times[k][backend] * 1000 for k in ("full_s", "first_s", "cpu_s")],
                    f"{n} prompts · 2 orders",
                )
            )
        agreement.append(
            entry(
                "run" + str(i),
                f"Run {i}",
                [result[k] / n for k in fields],
                f"{result['same_tokens']}/{n} complete sequences",
            )
        )
    return [
        panel(
            "apple_wall",
            "Generation",
            speed,
            ["Full call ↓", "First token ↓", "CPU time ↓"],
            "ms",
            "torch1",
        ),
        panel(
            "apple_tokens",
            "Agreement",
            agreement,
            ["All tokens", "First token", "Stop", "Text"],
            reference="run1",
        ),
    ]
