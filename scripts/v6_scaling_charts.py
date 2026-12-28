if __package__:
    from .v6_followup_charts import read, verify
    from .v6_perception_charts import entry, panel
else:
    from v6_followup_charts import read, verify
    from v6_perception_charts import entry, panel


TEXT = "../decode/qwen_conv/d14/pilot/result"
SPEECH = "../decode/qwen_conv/d15/pilot/result"
SEEDS = ("first", "second", "third")
FILES = (
    "surrey_test",
    "surrey_plan",
    "surrey_predictions",
    "innovation_test",
    "innovation_predictions",
    "innovation_listener_plan",
    "innovation_listener_predictions",
    "innovation_listener_test",
    "listener_reference_test",
    "chunk_teacher_plan",
    "chunk_listener_predictions",
    "chunk_listener_test",
    "chunk_converted_runtime",
    "chunk_runtime",
    "chunk_adapted_parity",
    "chunk_parity",
    "chunk_fit",
    "chunk_listener_fit",
    "fused_listener_plan",
    "fused_listener_test",
    "assignment_plan",
    "assignment_test",
    *(f"assignment_{s}_predictions" for s in SEEDS),
    "scope_speech_fit",
    "scope_words_plan",
    TEXT,
    SPEECH,
)
BASE = "guided_medium232"
NAMES = {
    BASE: "10M",
    "continued": "18M · continued",
    "wide": "72M",
    "ordered": "79M · ordered",
    "continued_delta": "18M + change",
    "wide_delta": "72M + change",
    "wide_level": "72M + level",
    "emotion2vec_base": "emotion2vec Base",
    "causal42": "Acoustic features",
    "converted": "92M · converted",
    "adapted": "92M · trained",
    "converted_fused": "10M + converted",
    "adapted_fused": "10M + trained",
    "clock": "Timing",
    "signal": "Acoustic features",
    "wide_static": "10M + frozen 72M",
}


def surrey(root):
    result = read(root, "surrey_test")
    verify(root, "surrey_plan", result["plan"])
    verify(root, "surrey_predictions", result["predictions"])
    modes = result["modes"]
    shared, actors, clips = [], [], []
    conditions = ("unseen", "speaker", "matched", "clip")
    for split, seen in zip(conditions, ((0, 0), (0, 84), (0, 84), (480, 84)), strict=True):
        expected = {"actor_seen": seen[0], "shared_script_seen": seen[1]}
        if modes[split]["exposure"] != [expected] * 3:
            raise ValueError("Mismatched exposure")
    for key in (
        BASE,
        "continued",
        "wide",
        "ordered",
        "continued_delta",
        "wide_delta",
        "wide_level",
        "emotion2vec_base",
        "causal42",
    ):
        values = [modes[k]["arms"][key] for k in conditions]
        for v in values:
            if [v[part]["n"] for part in ("all", "shared", "other")] != [480, 84, 384] or len(
                v["shared"]["replicate_WA"]
            ) != 3:
                raise ValueError("Missing Surrey trials")
        shared.append(entry(key, NAMES[key], [v["shared"]["WA"] for v in values]))
        for table, source in ((actors, values[0]), (clips, values[-1])):
            table.append(entry(key, NAMES[key], [source["all"][m] for m in ("WA", "UA", "WF1")]))
    axes = ["Accuracy", "Macro recall", "Weighted F1"]
    return [
        panel(
            "savee_shared",
            "84 shared lines",
            shared,
            ["Both unseen", "Actor unseen", "Size control", "Clip split"],
            reference=BASE,
        ),
        panel("savee_actors", "Held actors, 480 clips", actors, axes, reference=BASE),
        panel("savee_clips", "Clip folds, 480 clips", clips, axes, reference=BASE),
    ]


def polish(root):
    result = read(root, "innovation_test")
    verify(root, "innovation_predictions", result["predictions"])
    table = []
    for key in (
        BASE,
        "continued",
        "wide",
        "ordered",
        "continued_delta",
        "wide_delta",
        "wide_level",
        "emotion2vec_base",
        "causal42",
    ):
        arm = result["arms"][key]
        if result["clips"] != 4481 or len(arm["per_actor"]) != 9:
            raise ValueError("Polish support changed")
        table.append(
            entry(key, NAMES[key], [arm[m] for m in ("actor_macro_WA", "WA", "UA", "WF1")])
        )
    return panel(
        "polish_width",
        "Polish nEMO",
        table,
        ["By actor", "By clip", "Macro recall", "Weighted F1"],
        reference=BASE,
    )


def hearing(root):
    measured = read(root, "chunk_listener_test")
    past = read(root, "innovation_listener_test")
    for data, plan, packet, reference in (
        (
            past,
            "innovation_listener_plan",
            "innovation_listener_predictions",
            "listener_reference_test",
        ),
        (measured, "chunk_teacher_plan", "chunk_listener_predictions", "innovation_listener_test"),
    ):
        for key, name in (("plan", plan), ("packet", packet), ("reference", reference)):
            verify(root, name, data[key])
        if [data["support"][d]["n"] for d in ("cremad", "ravdess", "italian")] != [1476, 300, 1334]:
            raise ValueError("Human listener panel changed")
    if measured["scores"]["wide_delta.self"] != past["scores"]["wide_delta.self"]:
        raise ValueError("Different baseline")
    losses, controls, match = [], [], []
    names = (
        BASE,
        "wide",
        "continued_delta",
        "wide_delta",
        "wide_level",
        "converted",
        "adapted",
        "converted_fused",
        "adapted_fused",
    )
    for key in names:
        scores = measured["scores"] if key + ".self" in measured["scores"] else past["scores"]
        same = scores[key + ".self"]
        losses.append(
            entry(
                key,
                NAMES[key],
                [same[d]["listener_ce"] for d in ("equal_domain", "cremad", "ravdess", "italian")],
            )
        )
        controls.append(
            entry(
                key,
                NAMES[key],
                [
                    scores[key + "." + c]["equal_domain"]["listener_ce"]
                    for c in ("self", "baseline", "foreign", "empty")
                ],
            )
        )
        match.append(
            entry(
                key,
                NAMES[key],
                [
                    same["equal_domain"][m]
                    for m in ("majority_accuracy", "top1_agreement", "expected_agreement")
                ],
            )
        )
    return [
        panel(
            "hearing_loss",
            "Listener loss",
            losses,
            ["Mean ↓", "CREMA-D ↓", "RAVDESS ↓", "Italian ↓"],
            "loss",
            BASE,
        ),
        panel(
            "hearing_controls",
            "Earlier turns",
            controls,
            ["Same speaker ↓", "Current only ↓", "Other speaker ↓", "Empty ↓"],
            "loss",
            BASE,
        ),
        panel(
            "hearing_agreement",
            "Label agreement",
            match,
            ["Majority", "Top choice", "Expected"],
            reference=BASE,
        ),
    ]


def timing(root):
    result = read(root, "fused_listener_test")
    for field, key in (
        ("plan", "fused_listener_plan"),
        ("predictions", "chunk_listener_predictions"),
        ("encoder", "chunk_fit"),
        ("fit", "chunk_listener_fit"),
    ):
        verify(root, key, result["inputs"][field])
    combined = result["corpora"]["all"]
    if (
        not combined["pass"]
        or combined["comparisons"] != combined["top1"]
        or combined["top1"] != 66
    ):
        raise ValueError("Fused listener replay failed")
    table = []
    for key, label, parity in (
        ("chunk_converted_runtime", "92M · converted", "chunk_parity"),
        ("chunk_runtime", "92M · trained", "chunk_adapted_parity"),
        ("live", "101M · fused", ""),
    ):
        if key == "live":
            row = combined["time"]
            expected = 952
        else:
            source = read(root, key)
            verify(root, "chunk_teacher_plan", source["plan"])
            verify(root, parity, source["parity"])
            if key == "chunk_runtime":
                verify(root, "chunk_fit", source["training"])
            row = source["all"]
            expected = 512
        if row["ticks"] != expected or row["misses"] != 0:
            raise ValueError("Tick coverage changed")
        table.append(entry(key, label, [row[m] for m in ("median", "p95", "p99", "maximum")]))
    return panel(
        "hearing_cost",
        "80 ms tick",
        table,
        ["Median ↓", "p95 ↓", "p99 ↓", "Maximum ↓"],
        "ms",
        "chunk_converted_runtime",
    )


def joint(root):
    record = read(root, "assignment_test")
    verify(root, "assignment_plan", record["plan"])
    result = record["result"]
    for s in SEEDS:
        verify(root, "assignment_" + s + "_predictions", result["locks"][s])
    names = {
        "base": "72M · fork loss",
        "joint": "72M · joint loss",
        "continued": "18M · joint",
        "small": "10M · joint",
        "pitch": "Pitch only",
        "permute": "Permuted features",
        "shuffled": "Shuffled input",
    }
    table = []
    for key, label in names.items():
        arm = result["pooled"][key]
        separate = [result["studies"][s]["pooled"][key] for s in SEEDS]
        if (
            result["unique_pairs"] != 2528
            or [v["pairs"] for v in separate] != [2528] * 3
            or arm["pairs"] != 7584
        ):
            raise ValueError("Unexpected pair count")
        amounts = []
        for field in ("free", "likelihood"):
            total = arm[field]["global"]
            if total != sum(v[field]["global"] for v in separate):
                raise ValueError("Seed pooling mismatch")
            amounts.append(total / arm["pairs"])
        table.append(entry(key, label, amounts))
    return panel(
        "korean_joint",
        "Joint training",
        table,
        ["Generated text", "Reference likelihood"],
        reference="base",
    )


def stress(root):
    calibration = read(root, "scope_speech_fit")
    verify(root, "scope_words_plan", calibration["plan"])
    rows = []
    for key, data in calibration["heads"].items():
        summary = data["calibration"]
        if summary["count"] != 474:
            raise ValueError("Calibration set size changed")
        rows.append(entry(key, NAMES[key], [summary["top"], summary["ece"]]))
    return panel(
        "stress_calibration",
        "Word stress",
        rows,
        ["Correct", "Calibration error ↓"],
        reference=BASE,
    )


def decode(root):
    panels = []
    first = []
    for scope, filename in (("text", TEXT), ("speech", SPEECH)):
        result = read(root, filename)
        if not result["eligible"]:
            raise ValueError("Unverified CPU kernel")
        sweeps = result.get("analysis", result)["sweeps"]
        table = []
        if len(sweeps) != 2:
            raise ValueError("CPU sweep missing")
        for key, label in (("stock", "Stock"), ("dot", "Dot product")):
            cells = [s[key] for s in sweeps]
            if any(x[f]["wall"]["n"] != 8 for x in cells for f in ("first", "full")):
                raise ValueError("Incomplete decoder sweep")
            table.append(entry(key, label, [x["full"]["wall"]["p95"] / 1e6 for x in cells]))
            first.append(
                entry(
                    scope + "_" + key,
                    scope.title() + " · " + label,
                    [x["first"]["wall"]["p95"] / 1e6 for x in cells],
                )
            )
        panels.append(
            panel(
                "cpu_" + scope,
                scope.title() + " · full p95",
                table,
                ["Pass 1 ↓", "Pass 2 ↓"],
                "ms",
                "stock",
            )
        )
    return [
        *panels,
        panel(
            "cpu_first", "First token p95", first, ["Pass 1 ↓", "Pass 2 ↓"], "ms", "speech_stock"
        ),
    ]


def panels(root):
    if not (root / "fused_listener_test.json").exists():
        return []
    return [
        *surrey(root),
        polish(root),
        *hearing(root),
        timing(root),
        joint(root),
        stress(root),
        *decode(root),
    ]
