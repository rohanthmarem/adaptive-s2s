from math import isclose

if __package__:
    from .v6_perception_charts import entry, panel
else:
    from v6_perception_charts import entry, panel


AUDIO = {
    "hand_selected": "Hand-built · combined",
    "hand_pitch": "Hand-built · pitch",
    "wide": "72M · wide",
    "continued": "18M · continued",
    "joint": "18M · original",
    "large": "18M · before joint fit",
    "small": "10M",
    "pq": "10M · 64 bytes",
    "small_contour": "10M + contour",
    "v5": "v5",
    "contour": "10 raw channels",
    "frames": "42 raw channels",
    "hand_duration": "Duration only",
    "gain_silence": "Level and silence",
    "hand_no_pitch": "Envelope",
    "hand_initial": "Onset pitch",
    "hand_final": "Ending pitch",
}
INPUTS = {"small": "10M", "pq": "10M · 64 bytes", "contour": "10 raw channels"}
CONTROLS = {"": "", "_zero": " · muted", "_reverse": " · reversed", "_untrained": " · untrained"}
READERS = ("FEMALE", "MALE")
SUBSETS = {"within_tick": 774, "wh_yn": 482, "wh_yn_within_tick": 163}
PAIRS = 2528


def verify(pooled, readers):
    if len(readers) != 2 or any(set(r) != set(pooled) for r in readers):
        raise ValueError("Missing test reader or condition")
    for arm, row in pooled.items():
        splits = [r[arm] for r in readers]
        for factor, obs in [(1, row), *((2, r) for r in splits)]:
            matrix = obs["confusion"]
            if (
                obs["pairs"] * factor != PAIRS
                or obs["utterances"] * factor != 2552
                or obs["phrases"] * factor != 912
                or len(matrix) != 7
                or any(len(x) != 7 for x in matrix)
                or sum(map(sum, matrix)) != obs["utterances"]
                or sum(x[j] for j, x in enumerate(matrix)) != obs["hits"]
                or obs["both"] + obs["exchange"] > obs["pairs"]
                or obs["all_readings"] > obs["phrases"]
                or not isclose(obs["both"] / obs["pairs"], obs["share_pairs"])
            ):
                raise ValueError("Different intent task or invalid counts")
        for metric in ("both", "exchange", "hits", "all_readings"):
            if row[metric] != sum(r[metric] for r in splits):
                raise ValueError("Pooled and directional counts differ")
        for key, den in SUBSETS.items():
            if row[key]["n"] != den or any(
                row[key][k] != sum(r[key][k] for r in splits) for k in ("n", "both")
            ):
                raise ValueError("Changed intent subpopulation")


def probes(doc):
    scores = doc["pooled"]
    verify(scores, [doc["readers"][k] for k in READERS])
    if set(scores) != set(AUDIO):
        raise ValueError("Missing acoustic probe or control")
    choices, ranks, subsets = [], [], []
    for k, title in AUDIO.items():
        r = scores[k]
        control = k not in ("wide", "small", "pq", "joint", "continued", "large")
        note = f"{r['both']:,} / {PAIRS:,} pairs"
        row = entry(
            k,
            title,
            [
                r["share_pairs"],
                r["share_utterances"],
                r["macro_f1"],
                r["all_readings"] / r["phrases"],
            ],
            note,
            control,
        )
        paired = doc["comparisons"].get(k + "_vs_small")
        if paired:
            match = paired["both"]
            if (
                match["n"] != PAIRS
                or match["clusters"] != 39
                or not isclose(match["difference"], (r["both"] - scores["small"]["both"]) / PAIRS)
            ):
                raise ValueError("Inconsistent predicate comparison")
            row["paired"] = [match["ci95"], None, None, None]
        choices.append(row)
        ranks.append(
            entry(
                k,
                title,
                [r["ordered"], r["conditional"], r["share_pairs"], r["exchange"] / PAIRS],
                note,
                control,
            )
        )
        subsets.append(
            entry(k, title, [r[key]["both"] / n for key, n in SUBSETS.items()], note, control)
        )
    return [
        panel(
            "prosem_pair",
            "Same words",
            choices,
            ["Both right", "Single clip", "Macro F1", "All readings"],
            reference="small",
        ),
        panel(
            "prosem_rank",
            "Ranking vs choice",
            ranks,
            ["Ordered", "Two choices", "Seven choices", "Swapped"],
            reference="small",
        ),
        panel(
            "prosem_nuisance",
            "Subsets",
            subsets,
            ["Within 80 ms", "Wh vs yes/no", "Both filters"],
            reference="small",
        ),
    ]


def projected(doc):
    data = doc["overall"]
    split = [doc["target_reader"][k] for k in READERS]
    verify(data["intent"], [r["intent"] for r in split])
    titles = {
        k + variant: title + suffix
        for k, title in INPUTS.items()
        for variant, suffix in CONTROLS.items()
    } | {"text": "Text only"}
    if set(data["intent"]) != set(titles) or set(data["native"]) != set(titles):
        raise ValueError("Missing decoder control")
    rows = []
    for k, title in titles.items():
        r = data["intent"][k]
        native = data["native"][k]
        if (
            native["both"] > r["both"]
            or native["hits"] > native["format"]
            or native["format"] > 2552
            or ((k == "text" or k.endswith("_zero")) and (r["both"] or r["ordered"] != 0.5))
            or any(
                native[j] != sum(x["native"][k][j] for x in split)
                for j in ("hits", "both", "format")
            )
        ):
            raise ValueError("Inconsistent greedy or content-only decoder decisions")
        rows.append(
            entry(
                k,
                title,
                [
                    r["share_pairs"],
                    native["both"] / PAIRS,
                    r["share_utterances"],
                    native["hits"] / 2552,
                ],
                f"{r['both']:,} / {PAIRS:,} pairs",
                k not in INPUTS,
            )
        )
    prompt = []
    for k, label in INPUTS.items():
        r = data["reply"][k]
        left, right = r["both_correct_each"]
        if (
            r["pairs"] != 482
            or r["both_orders_correct"] > min(left, right)
            or r["free_both_orders_correct"] > r["both_orders_correct"]
            or any(
                r[j] != sum(x["reply"][k][j] for x in split)
                for j in ("pairs", "both_orders_correct", "free_both_orders_correct")
            )
        ):
            raise ValueError("Missing or incompatible answer-order controls")
        values = [
            data["intent"][k]["wh_yn"]["both"],
            left,
            right,
            r["both_orders_correct"],
            r["free_both_orders_correct"],
        ]
        prompt.append(
            entry(
                k, label, [x / 482 for x in values], f"{r['both_orders_correct']} / 482 both orders"
            )
        )
    return [
        panel(
            "prosem_qwen",
            "Qwen audio input",
            rows,
            ["Both A–G", "Both greedy", "Clip A–G", "Clip greedy"],
            reference="text",
        ),
        panel(
            "prosem_prompt",
            "New question",
            prompt,
            ["Trained", "Detail first", "Yes/no first", "Both orders", "Both greedy"],
            reference="small",
        ),
    ]


def korean(probe, model):
    if probe["plan"] != model["plan"]:
        raise ValueError("Different study plans")
    panels = probes(probe) + projected(model)
    rows = []
    for k in ("hand_selected", "wide", "continued", "joint", "small", "pq", "v5"):
        pair = [probe["readers"][s][k] for s in READERS]
        rows.append(
            entry(
                k,
                AUDIO[k],
                [r["share_pairs"] for r in pair] + [r["share_utterances"] for r in pair],
                control=k in {"hand_selected", "v5"},
            )
        )
    for k, name in INPUTS.items():
        pair = [model["target_reader"][s]["intent"][k] for s in READERS]
        rows.append(
            entry(
                "qwen_" + k,
                "Qwen · " + name,
                [r["share_pairs"] for r in pair] + [r["share_utterances"] for r in pair],
            )
        )
    panels.append(
        panel(
            "prosem_reader",
            "Cross-reader check",
            rows,
            ["F · pairs", "M · pairs", "F · clips", "M · clips"],
            reference="small",
        )
    )
    return panels
