if __package__:
    from .v6_followup_charts import read, verify
    from .v6_perception_charts import entry, panel
else:
    from v6_followup_charts import read, verify
    from v6_perception_charts import entry, panel


REVIEW = "../policy/reply_small/"
FILES = (
    "resolution_test",
    "resolution_predictions",
    "resolution_geometry",
    "resolution_plan",
    "listener_reference_test",
    "listener_reference_predictions",
    "contrast_test",
    "contrast_objective_predictions",
    "contrast_representation_predictions",
    "contrast_plan",
    "reply_lora_small_test",
    "reply_lora_small_predictions",
    "reply_stream_plan",
    "reply_stream_small",
    "resolution_reply_test",
    "resolution_reply_predictions",
    "reply_stream_ordered",
    "overlap_recheck",
    *(REVIEW + k for k in ("score", "inventory", "content", "affect")),
)
ENCODERS = {
    "guided_medium232": "10M",
    "continued": "18M · continued",
    "wide": "72M",
    "ordered": "79M · ordered",
    "mean": "79M · averaged",
    "shuffled": "79M · permuted",
    "causal42": "42 acoustic features",
}


def greek(root):
    test = read(root, "resolution_test")
    verify(root, "resolution_plan", test["protocol"])
    verify(root, "resolution_predictions", test["predictions"])
    geometry = read(root, "resolution_geometry")
    verify(root, "resolution_test", geometry["parent"])
    if (
        test["actors"] != 6
        or test["rows"] != 604
        or geometry["balanced_cells"] != 450
        or geometry["balanced_recordings"] != 456
        or len(geometry["eligible_per_order"]) != 32
    ):
        raise ValueError("Different Greek panel")
    labels = ENCODERS | {"reversed": "79M · reversed", "emotion2vec_base": "emotion2vec base"}
    held, design, identity, center = [], [], [], []
    for key, label in labels.items():
        speaker = test["speaker"]["arms"][key]
        clip = test["clip"]["arms"][key]
        arm = geometry["arms"][key]
        held.append(entry(key, label, [speaker[m] for m in ("WA", "UA", "WF1")]))
        design.append(entry(key, label, [speaker["actor_macro_WA"], clip["WA"]]))
        identity.append(entry(key, label, [arm["logits"][m] for m in ("actor", "emotion", "line")]))
        center.append(
            entry(key, label, [arm["accuracy"][m] for m in ("raw", "reference", "repeat")])
        )
    return [
        panel(
            "greek_held",
            "New speakers",
            held,
            ["WA", "UA", "Weighted F1"],
            reference="emotion2vec_base",
        ),
        panel(
            "greek_design",
            "Split sensitivity",
            design,
            ["Actor average", "Clip accuracy"],
            reference="wide",
        ),
        panel(
            "greek_identity",
            "Score variance",
            identity,
            ["Speaker", "Emotion", "Line"],
            reference="wide",
        ),
        panel(
            "greek_center",
            "Earlier recordings",
            center,
            ["Current", "Earlier lines", "One earlier line"],
            reference="wide",
        ),
    ]


def listener(root):
    test = read(root, "listener_reference_test")
    verify(root, "listener_reference_predictions", test["packet"])
    if {k: s["n"] for k, s in test["support"].items()} != {
        "cremad": 1476,
        "ravdess": 300,
        "italian": 1334,
    }:
        raise ValueError("Different listener clips")
    scores = test["scores"]
    history, error, majority = [], [], []
    for key, label in ENCODERS.items():
        conditions = ("baseline", "self", "foreign", "empty", "repeated_current")
        history.append(
            entry(
                key,
                label,
                [scores[f"{key}.{c}"]["equal_domain"]["listener_ce"] for c in conditions],
            )
        )
        rows = scores[f"{key}.self"]
        domains = [rows[k] for k in ("equal_domain", "cremad", "ravdess", "italian")]
        error.append(entry(key, label, [item["listener_ce"] for item in domains]))
        majority.append(entry(key, label, [item["majority_accuracy"] for item in domains]))
    columns = ["Equal domains", "CREMA-D", "RAVDESS", "Italian"]
    return [
        panel(
            "ref_history",
            "Caller controls",
            history,
            ["Current", "Same caller", "Other caller", "Empty", "Repeat"],
            "loss",
            "guided_medium232",
        ),
        panel("ref_loss", "Listener loss", error, columns, "loss", "guided_medium232"),
        panel("ref_majority", "Majority vote", majority, columns, reference="guided_medium232"),
    ]


def contrast(root):
    frozen = read(root, "contrast_test")
    verify(root, "contrast_plan", frozen["plan"])
    result = frozen["result"]
    for study in ("objective", "representation"):
        verify(root, "contrast_" + study + "_predictions", result["locks"][study])
    methods = {
        "focus": "10M + pitch · focused",
        "uniform": "10M + pitch · uniform",
        "shuffled": "Shuffled in training",
        "learned": "10M · learned only",
        "pitch": "Pitch only",
        "continued": "18M + pitch",
        "wide": "72M + pitch",
        "text": "Text only",
        "contour": "Hand contour",
    }
    words, quality, readers = [], [], []
    for key, label in methods.items():
        left, right = [result["speakers"][k][key] for k in ("FEMALE", "MALE")]
        table = result["pooled"][key]
        if (
            table["pairs"] != 2528
            or table["rows"] != 2552
            or left["pairs"] != 1264
            or right["pairs"] != 1264
        ):
            raise ValueError("Different translation pairs")
        free = table["free"]
        words.append(
            entry(
                key,
                label,
                [
                    free["global"] / 2528,
                    free["words_global"] / 2528,
                    free["opposite"] / 2528,
                    table["likelihood"]["global"] / 2528,
                ],
            )
        )
        quality.append(
            entry(
                key,
                label,
                [
                    free["mean_chrf"],
                    free["shared_recall"],
                    free["exact"] / 2552,
                    free["limit"] / 2552,
                ],
            )
        )
        readers.append(entry(key, label, [r["free"]["global"] / r["pairs"] for r in (left, right)]))
    return [
        panel(
            "fork_words",
            "Paired translations",
            words,
            ["Both closer", "Words alone", "Both reversed", "Forced"],
            reference="uniform",
        ),
        panel(
            "fork_quality",
            "Translation quality",
            quality,
            ["Mean chrF", "Shared words", "Exact", "At limit"],
            reference="uniform",
        ),
        panel("fork_readers", "Held-out reader", readers, ["Female", "Male"], reference="uniform"),
    ]


def replies(root):
    small = read(root, "reply_lora_small_test")
    verify(root, "reply_lora_small_predictions", small["lock"])
    scale = read(root, "resolution_reply_test")
    verify(root, "resolution_reply_predictions", scale["lock"])
    audit = read(root, REVIEW + "score")
    for k in ("content", "affect", "inventory"):
        verify(root, REVIEW + k, audit["binding"][k])
    if audit["logical_outputs"] != 990 or set(audit["arms"]) != set(small["arms"]):
        raise ValueError("Unmatched review arms")
    labels = {
        "paired": "Paired audio",
        "base_paired": "Frozen decoder",
        "timing": "Timing and level",
        "shuffled": "Shuffled in training",
        "text": "Tuned transcript",
        "constant": "Constant input",
        "disabled": "Adapter off",
        "plain_tuned_shuffle": "Transcript · shuffle fit",
        "plain_tuned_timing": "Transcript · timing fit",
    }
    choice, work, risks, capacity = [], [], [], []
    for key, label in labels.items():
        matched = small["arms"][key]["primary"]
        paired = audit["arms"][key]["primary"]
        unique = audit["arms"][key]["unique"]
        if matched["pairs"] != 71 or paired["n"] != 71 or unique["n"] != 110:
            raise ValueError("Different reply coverage")
        choice.append(
            entry(
                key, label, [matched["both"] / 71, matched["free"] / 71, paired["both_usable"] / 71]
            )
        )
        work.append(
            entry(
                key,
                label,
                [
                    unique[k] / 110
                    for k in ("usable", "substantive", "focused_question", "generic", "echo")
                ],
            )
        )
        risks.append(
            entry(key, label, [unique[k] / 110 for k in ("usable", "any_fact", "overread")])
        )
    arms = {
        "ordered": "79M · ordered",
        "mean": "79M · averaged",
        "shuffled": "79M · permuted",
        "reversed": "79M · reversed",
        "wide": "72M",
        "continued": "18M",
        "small": "10M",
        "random": "Shuffled pairs",
        "timing": "Timing only",
    }
    for key, label in arms.items():
        pairs = scale["arms"][key]["primary"]
        if pairs["pairs"] != 71:
            raise ValueError("Different resolution coverage")
        capacity.append(
            entry(
                key, label, [pairs[k] / 71 for k in ("both", "free", "direction", "free_direction")]
            )
        )
    return [
        panel(
            "reply_decision",
            "Same words",
            choice,
            ["Both ranked", "Both generated", "Both usable"],
            reference="base_paired",
        ),
        panel(
            "reply_generation",
            "Response type",
            work,
            ["Usable", "Substantive", "Focused question", "Generic", "Echo"],
            reference="base_paired",
        ),
        panel(
            "reply_useful",
            "Factual support",
            risks,
            ["Usable", "Added fact", "Overread"],
            reference="text",
        ),
        panel(
            "reply_scale",
            "Encoder swap",
            capacity,
            ["Both ranked", "Both generated", "Rank direction", "Generated direction"],
            reference="mean",
        ),
    ]


def native(root):
    first, whole, exact = [], [], []
    for key, model, lock in [
        ("small", "10M", "reply_lora_small_predictions"),
        ("ordered", "79M", "resolution_reply_predictions"),
    ]:
        packet = read(root, "reply_stream_" + key)
        if packet["split"] != "val" or packet["encoder"] != key:
            raise ValueError("Expected a validation-only native comparison")
        for path in ("reply_stream_plan", lock):
            verify(root, path, packet["pins"]["experiments/encoder_v6/" + path + ".json"])
        for backend, name in [("torch", "CPU"), ("mlx", "MLX"), ("folded", "MLX · folded")]:
            slot = key + "_" + backend
            title = model + " · " + name
            item = packet["metrics"][backend]
            audio = item["audio"]
            if audio["n"] != 50 or item["restored"] != 2:
                raise ValueError("Missing native trials or restore checks")
            for rows, timer in [(first, "first_ms"), (whole, "full_ms")]:
                rows.append(entry(slot, title, [audio[timer][p] for p in ("median", "p95")]))
            if backend != "torch":
                comparison = packet["comparisons"]["torch_to_" + backend]["audio"]
                if comparison["n"] != audio["n"]:
                    raise ValueError("Missing comparison trials")
                exact.append(
                    entry(
                        slot, title, [comparison[k] / audio["n"] for k in ("first_exact", "exact")]
                    )
                )
    return [
        panel("native_first", "First token", first, ["Median ↓", "p95 ↓"], "ms", "small_torch"),
        panel("native_whole", "Complete reply", whole, ["Median ↓", "p95 ↓"], "ms", "small_torch"),
        panel(
            "native_exact",
            "Exact CPU match",
            exact,
            ["First token", "All tokens"],
            reference="small_mlx",
        ),
    ]


def cuts(root):
    results = read(root, "overlap_recheck")["conditions"]
    counts, clocks = [], []
    for key, name in [
        ("whisper", "Whisper"),
        ("bounded", "Short buffer"),
        ("single", "Single check"),
        ("moonshine", "Moonshine"),
    ]:
        speech = results[key]["speech"]
        ack = results[key]["ack"]
        if (speech["n"], ack["n"]) != (12, 12):
            raise ValueError("Different interruption exposure")
        for kind in (speech, ack):
            if kind["cut_first"] + kind["cut_second_only"] + kind["never_cut"] != 12:
                raise ValueError("Inconsistent cut counts")
        counts.append(
            entry(
                key,
                name,
                [
                    (12 - speech["never_cut"]) / 12,
                    speech["cut_by_one_second"] / 12,
                    (12 - ack["never_cut"]) / 12,
                    speech["echo_cut"] / 12,
                ],
            )
        )
        clocks.append(entry(key, name, [speech[k] for k in ("yield_median_ms", "yield_p95_ms")]))
    return [
        panel(
            "cut_count",
            "Interruption outcomes",
            counts,
            ["Any cut", "By 1 s", "False cut", "Echo cut"],
            reference="whisper",
        ),
        panel("cut_speed", "Time to yield", clocks, ["Median ↓", "p95 ↓"], "ms", "whisper"),
    ]


def panels(root):
    if not (root / "contrast_test.json").exists():
        return []
    return [
        *greek(root),
        *listener(root),
        *contrast(root),
        *replies(root),
        *native(root),
        *cuts(root),
    ]
