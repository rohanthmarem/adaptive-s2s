from math import isclose

if __package__:
    from .v6_perception_charts import entry, panel
else:
    from v6_perception_charts import entry, panel


BINDING = {
    "mix": "10M · both orders",
    "fixed": "10M · fixed order",
    "scrambled": "10M · shuffled",
    "pq": "10M · learned only",
    "pitch": "Pitch only",
    "continued": "18M · both orders",
    "wide": "72M · both orders",
    "text": "Words only",
    "zero": "Projection bias",
    "oracle": "Correct hint",
    "wh": "WH hint",
    "yn": "Yes/no hint",
}
TEMPLATES = ("train_act", "test_wording", "test_symbols", "test_both", "test_polarity", "legacy")
FREE = "free_both_orders_correct"
FLIPPED = "free_both_orders_swapped"
BOTH = "both_orders_correct"
SPEAKERS = ("FEMALE", "MALE")
TURNS = {
    "stream_int8": "Shared int8",
    "replay_int8": "Replayed int8",
    "endpoint_float": "Float after turn",
    "zero": "Zero slots",
    "text": "Words only",
}
MATCHES = {
    "stream_int8-endpoint_float": "Shared vs float",
    "stream_int8-replay_int8": "Shared vs replay",
    "replay_int8-endpoint_float": "Replay vs float",
    "endpoint_float-text": "Float vs words",
    "endpoint_float-zero": "Float vs zero",
}


def verify_binding(doc):
    readers = doc["readers"]
    total = doc["pooled"]
    if set(readers) != set(SPEAKERS) or any(
        set(v) != set(TEMPLATES) for v in [*readers.values(), total]
    ):
        raise ValueError("Missing question prompt or reader")
    for variant in TEMPLATES:
        for group, n in [(total, 482), *((r, 241) for r in readers.values())]:
            if set(group[variant]) != set(BINDING):
                raise ValueError("Incomplete question controls")
            for row in group[variant].values():
                letters = row["free_letter_count_by_order"]
                if (
                    row["pairs"] != n
                    or not 0 <= row["ordered"] <= 1
                    or len(letters) != 2
                    or any(not 0 <= k <= n * 2 for k in letters)
                    or not 0 <= row[BOTH] <= n
                    or row[FREE] < 0
                    or row[FLIPPED] < 0
                    or row[FREE] + row[FLIPPED] > n
                    or not 4 * row[FREE] <= row["native_individual"] <= sum(letters)
                ):
                    raise ValueError("Invalid paired question populations")
        for name, row in total[variant].items():
            parts = [g[variant][name] for g in readers.values()]
            if (
                any(
                    row[k] != sum(s[k] for s in parts)
                    for k in (FREE, FLIPPED, BOTH, "native_individual")
                )
                or not isclose(row["ordered"], sum(r["ordered"] for r in parts) / 2, abs_tol=1e-10)
                or row["free_letter_count_by_order"]
                != [
                    sum(v)
                    for v in zip(*(s["free_letter_count_by_order"] for s in parts), strict=True)
                ]
            ):
                raise ValueError("Pooled and reader counts differ")
    main = total["test_both"]
    check = doc["comparisons"]["test_both"]["mix_vs_fixed"]["native"]["difference"]
    if not isclose((main["mix"][FREE] - main["fixed"][FREE]) / 482, check, abs_tol=1e-12):
        raise ValueError("Order augmentation contrast changed")


def binding(doc):
    verify_binding(doc)
    groups = [[] for _ in range(5)]
    for name, title in BINDING.items():
        control = name in ("fixed", "scrambled", "text", "zero", "wh", "yn", "oracle")
        row = doc["pooled"]["test_both"][name]
        scores = (
            ([row[FREE] / 482, row[FLIPPED] / 482, row["native_individual"] / 1928], "482 pairs"),
            (
                [row[BOTH] / 482, row["ordered"], sum(row["free_letter_count_by_order"]) / 1928],
                "1,928 decisions",
            ),
            (
                [doc["readers"][s]["test_both"][name][FREE] / 241 for s in SPEAKERS],
                "241 pairs each",
            ),
            ([doc["pooled"][v][name][FREE] / 482 for v in TEMPLATES[:4]], "482 pairs"),
            ([doc["pooled"][v][name][FREE] / 482 for v in TEMPLATES[3:]], "482 pairs"),
        )
        for group, (values, detail) in zip(groups, scores, strict=True):
            group.append(entry(name, title, values, detail, control))
    specs = (
        ("binding_native", "Both answer orders", ["All four", "All reversed ↓", "Per decision"]),
        (
            "binding_restricted",
            "Decoding constraints",
            ["Two choices", "Pair assignment", "Valid symbol"],
        ),
        ("binding_reader", "Both orders by reader", ["Female reader", "Male reader"]),
        (
            "binding_format",
            "Prompt transfer",
            ["Seen template", "New wording", "New symbols", "Both new"],
        ),
        ("binding_phrases", "Question phrasing", ["Both new", "Polarity", "Legacy"]),
    )
    return [
        panel(key, title, rows, metrics, reference="fixed")
        for (key, title, metrics), rows in zip(specs, groups, strict=True)
    ]


def verify_playback(doc):
    if set(doc["arms"]) != set(TURNS) or set(doc["contrasts"]) != set(MATCHES):
        raise ValueError("Incomplete paced panel")
    for a in doc["arms"].values():
        n = a["valid"]
        if (
            a["n"] != 50
            or not 0 <= n <= 50
            or n + sum(a["failures"].values()) != 50
            or any(t["n"] != 50 for t in a["capped"].values())
            or any(
                (t is not None and t["n"] != n) or (t is None and n) for t in a["played"].values()
            )
        ):
            raise ValueError("Missing playback attempts")
    for name, row in doc["contrasts"].items():
        a, b = [doc["arms"][s] for s in name.split("-")]
        if (
            not 0 <= row["matched_same_tokens"] <= min(row["same_tokens"], row["matched"])
            or not row["matched"] <= row["valid"] <= min(a["valid"], b["valid"])
            or any(k.startswith("same_") and not 0 <= v <= row["valid"] for k, v in row.items())
        ):
            raise ValueError("Playback equality exceeds coverage")
        for k in ("endpoint", "voice"):
            delta = a["capped"][k]["mean"] - b["capped"][k]["mean"]
            if not isclose(row[k]["delta"], delta, abs_tol=1e-9):
                raise ValueError("Playback contrast changed")


def playback(doc):
    verify_playback(doc)
    groups = [[] for _ in range(3)]
    components = []
    for key, label in TURNS.items():
        rec = doc["arms"][key]
        valid = rec["valid"]
        detail = f"{valid}/50 played"
        control = key in ("zero", "text")
        for group, field in zip(groups[:2], ("endpoint", "voice"), strict=True):
            group.append(
                entry(
                    key,
                    label,
                    [1000 * rec["capped"][field][m] for m in ("mean", "median", "p95")],
                    detail,
                    control,
                )
            )
        groups[2].append(
            entry(
                key,
                label,
                [valid / 50, rec["audited_pcm"] / 50, rec["limited"] / 50],
                detail,
                control,
            )
        )
        if valid:
            components.append(
                entry(
                    key,
                    label,
                    [
                        1000 * rec["played"][m]["mean"]
                        for m in ("encoder", "first_token", "decoder", "tts")
                    ],
                    detail,
                    control,
                )
            )
    agreement = [
        entry(
            name,
            label,
            [
                doc["contrasts"][name][k] / 50
                for k in ("same_heard", "same_tokens", "same_text", "same_audio")
            ],
            "50 clips",
        )
        for name, label in MATCHES.items()
    ]
    result = [
        panel(
            "paced_clock",
            "After endpoint",
            groups[0],
            ["Mean ↓", "Median ↓", "p95 ↓"],
            "ms",
            "endpoint_float",
        ),
        panel(
            "paced_voice",
            "After last voice",
            groups[1],
            ["Mean ↓", "Median ↓", "p95 ↓"],
            "ms",
            "endpoint_float",
        ),
        panel(
            "paced_valid",
            "Replay coverage",
            groups[2],
            ["Played", "Exact PCM", "Token limit ↓"],
            reference="endpoint_float",
        ),
        panel(
            "paced_same",
            "Exact matches",
            agreement,
            ["Transcript", "Reply IDs", "Reply text", "PCM"],
            reference="stream_int8-replay_int8",
        ),
    ]
    if components:
        result.append(
            panel(
                "paced_endpoint",
                "Time by stage",
                components,
                ["Encoder ↓", "First token ↓", "Decoder ↓", "Synthesis ↓"],
                "ms",
                "endpoint_float",
            )
        )
    return result


def bias(doc):
    labels = {
        "zero": "Zero-slot correction",
        "raw": "Uncorrected",
        "words": "Words correction",
        "hints": "Mean of two hints",
        "scrambled": "Shuffled + zero reference",
        "text": "Words only",
        "null": "Reference vs itself",
    }
    groups = [[] for _ in range(3)]
    for key, label in labels.items():
        control = key in ("scrambled", "text", "null")
        pooled = doc["pooled"]["test_both"][key]
        readers = [doc["readers"][s]["test_both"][key] for s in SPEAKERS]
        for field, n in pooled.items():
            if n != sum(r[field] for r in readers) or any(
                not 0 <= r[field] <= 241 * (4 if field in ("ties", "hits") else 1) for r in readers
            ):
                raise ValueError("Inconsistent bias adjustment counts")
        scores = (
            [pooled["strict"] / 482, pooled["reversed"] / 482, pooled["hits"] / 1928],
            [r["strict"] / 241 for r in readers],
            [pooled[field] / 482 for field in ("first", "second", "averaged")],
        )
        for i, values in enumerate(scores):
            groups[i].append(
                entry(key, label, values, "241 pairs each" if i == 1 else "482 pairs", control)
            )
    specs = (
        ("bias_scores", "Reference correction", ["All four", "All reversed ↓", "Per decision"]),
        ("bias_readers", "Correction by reader", ["Female reader", "Male reader"]),
        ("bias_orders", "Combine orders", ["First order", "Second order", "Pooled"]),
    )
    return [
        panel(name, title, rows, metrics, reference="raw")
        for (name, title, metrics), rows in zip(specs, groups, strict=True)
    ]
