import math

if __package__:
    from .v6_followup_charts import read, verify
    from .v6_perception_charts import entry, panel
else:
    from v6_followup_charts import read, verify
    from v6_perception_charts import entry, panel

DOMAINS = ("equal_domain", "cremad", "ravdess", "italian")
TITLES = ("Mean", "CREMA-D", "RAVDESS", "Italian")
STUDIES = ("listener_reply", "context_reply", "native_code", "direction")
FILES = (
    "wf_stream_test",
    "wf_stream_plan",
    "speaker_stream_test",
    "wf_morgan_plan",
    "wf_morgan_test",
    "morgan_test",
    "wf_morgan_predictions",
    "wf_readout_test",
    "wf_readout_predictions",
    "wf_readout_plan",
    "speaker_view_test",
    "reply_lora_small_test",
    "reply_lora_small_predictions",
    "native_code_readout",
    *(f"{study}_{suffix}" for study in STUDIES for suffix in ("test", "plan", "predictions")),
)
CHOSEN = "gated"
ANCHOR = "guided_medium232"
SOURCES = {
    ANCHOR: "10M · anchor",
    "small": "10M · matched head",
    "wide_delta": "87M · change",
    "adapted_fused": "101M · fused",
    "wide": "178M · five views",
    "raw": "Before adaptation",
    "isolated": "WavLM alone",
    "project": "10M + WavLM",
    CHOSEN: "297M · 4/8/16",
    "shallow": "Layers 4/8/12",
    "late": "Layers 8/12/16",
    "hybrid": "Both backbones",
}


def compare(data, name, metric):
    scores = data["scores"]
    values = [scores[name][d][metric] for d in DOMAINS]
    if not math.isclose(values[0], sum(values[1:]) / 3, abs_tol=1e-7):
        raise ValueError("Wrong domain weights")
    primary = CHOSEN + ".self"
    detail = ""
    if name != primary:
        interval = data["contrasts"][name]["equal_domain"][metric]
        gap = interval["delta"]
        low, high = interval["ci"]
        if (
            not math.isclose(scores[primary]["equal_domain"][metric] - values[0], gap, abs_tol=1e-7)
            or interval["valid"] != 10000
            or not math.isfinite(low)
            or not math.isfinite(high)
            or low > high
        ):
            raise ValueError("Unmatched listener comparison")
        detail = f"297M − {SOURCES[name[:-5]]} · Δ {gap:+.4f} · 95% CI [{low:+.4f}, {high:+.4f}]"
    return entry(name[:-5], SOURCES[name[:-5]], values, detail)


def wave(root):
    measured = read(root, "wf_readout_test")
    verify(root, "wf_readout_plan", measured["plan"])
    verify(root, "wf_readout_predictions", measured["packet"])
    verify(root, "speaker_view_test", measured["prior"])
    prior = read(root, "speaker_view_test")
    primary = measured["primary"]
    data = measured["single"]
    support = [
        (measured["support"][d]["n"], measured["support"][d]["speakers"]) for d in DOMAINS[1:]
    ]
    if (
        support != [(1476, 18), (300, 5), (1334, 88)]
        or primary != "gated.self"
        or data["scores"]["wide.self"] != prior["single"]["scores"]["wide.self"]
    ):
        raise ValueError("Listener control or support changed")
    rows = [compare(data, k + ".self", "listener_ce") for k in SOURCES]
    match = [compare(data, k + ".self", "majority_accuracy") for k in SOURCES]
    history = [
        entry(
            k,
            SOURCES[k],
            [
                data["scores"][k + "." + mode]["equal_domain"]["listener_ce"]
                for mode in ("self", "foreign", "empty", "repeated_current")
            ],
        )
        for k in ("raw", "project", "gated", "shallow", "late", "isolated", "hybrid")
    ]
    return [
        panel(
            "wavlm_loss",
            "Listener loss by corpus",
            rows,
            [s + " ↓" for s in TITLES],
            "loss",
            "wide",
        ),
        panel("wavlm_majority", "Majority agreement", match, list(TITLES), "percent", "wide"),
        panel(
            "wavlm_history",
            "Speaker history",
            history,
            ["Same speaker ↓", "Other speaker ↓", "Empty ↓", "Current repeated ↓"],
            "loss",
            CHOSEN,
        ),
    ]


def trial(root, name, baseline):
    record = read(root, name + "_test")
    for field, suffix in (("lock", "predictions"), ("design", "plan")):
        verify(root, name + "_" + suffix, record[field])
    verify(root, "reply_lora_small_test", record["reference"])
    earlier = read(root, "reply_lora_small_test")
    verify(root, "reply_lora_small_predictions", earlier["lock"])
    if name == "native_code":
        verify(root, "native_code_readout", record["readout"])
    if record["arms"][baseline] != earlier["arms"]["paired"]:
        raise ValueError("Changed 10M reply control")
    return record["arms"]


def matched(inputs, key, label, name=None):
    values = inputs[key]["primary"]
    both, free = values["both"], values["free"]
    if (
        values["pairs"] != 71
        or values["actors"] != 18
        or any(type(x) is not int or not 0 <= x <= 71 for x in (both, free))
    ):
        raise ValueError("Wrong paired reply support")
    return entry(name or key, label, [both / 71, free / 71], f"{both}/71 · {free}/71")


def replies(root):
    compact = trial(root, "listener_reply", "small")
    trained = trial(root, "context_reply", "small")
    tokens = trial(root, "native_code", "legacy")
    baseline = matched(compact, "small", "10M · anchor")
    measured = [
        baseline,
        matched(compact, "compact", "Pooled listener scores"),
        matched(compact, "timing", "Timing · listener", "listener_timing"),
        matched(trained, "wide", "178M · correction"),
        matched(trained, "permuted", "Shuffled features"),
        matched(trained, "timing", "Timing · correction"),
        matched(trained, "text", "Transcript only"),
    ]
    code = [
        baseline,
        matched(tokens, "guided_medium232", "10M · tokens"),
        matched(tokens, "mv_wide", "178M · tokens"),
        matched(tokens, "wf_gated", "297M · tokens"),
        matched(tokens, "oracle", "Known delivery"),
        matched(tokens, "uniform", "Uniform loss"),
        matched(tokens, "permuted", "Shuffled delivery"),
        matched(tokens, "reverse", "Random label swap"),
        matched(tokens, "zero", "Zero"),
    ]
    metrics = ["Both ranked", "Both generated · chrF"]
    return [
        panel("reply_ablation", "Matching both replies", measured, metrics, "percent", "small"),
        panel("reply_tokens", "Native audio slots", code, metrics, "percent", "small"),
    ]


def streaming_row(name, values, expected):
    summary = values["corpora"]["all"]
    time = summary["time"]
    elapsed = [time[k] for k in ("median", "p95", "maximum")]
    if (
        summary["ticks"] != expected
        or sum(expected) != time["ticks"]
        or len(expected) != summary["turns"]
        or summary["comparisons"] != summary["turns"] * 3
        or summary["top1"] != summary["comparisons"]
        or sum(summary["top1_by_head"]) != summary["top1"]
        or elapsed != sorted(elapsed)
        or not summary["pass"]
        or time["misses"] != 0
        or elapsed[-1] > 80
    ):
        raise ValueError("Invalid streaming support or latency")
    return entry(
        name,
        SOURCES[name],
        elapsed,
        f"{summary['top1']}/{summary['comparisons']} · {time['ticks']} × 80 ms",
    )


def streaming(root):
    stream = read(root, "wf_stream_test")
    for source, key in (
        ("wf_stream_plan", "plan"),
        ("wf_readout_predictions", "predictions"),
        ("speaker_stream_test", "baseline"),
    ):
        verify(root, source, stream["inputs"][key])
    earlier = read(root, "speaker_stream_test")
    previous = earlier["arms"]["wide"]
    ticks = previous["corpora"]["all"]["ticks"]
    if earlier["inputs"] != stream["inputs"]["earlier"] or len(ticks) != 22 or sum(ticks) != 952:
        raise ValueError("Mismatched streaming schedule")
    rows = [
        streaming_row("wide", previous, ticks),
        streaming_row(CHOSEN, stream["arms"][CHOSEN], ticks),
    ]
    return panel(
        "wf_ticks",
        "Time per 80 ms of speech",
        rows,
        ["Median ↓", "p95 ↓", "Maximum ↓"],
        "ms",
        "wide",
    )


def open_scores(confusion):
    indices = confusion["indices"]
    counts = confusion["counts"]
    if (
        indices != [0, 3, 5, 6]
        or len(counts) != 4
        or any(
            len(row) != 8 or sum(row) != 10800 or any(type(n) is not int or n < 0 for n in row)
            for row in counts
        )
    ):
        raise ValueError("Incomplete eight-label support")
    recall = [row[k] / sum(row) for row, k in zip(counts, indices, strict=True)]
    if recall != confusion["accuracy"] or not math.isclose(sum(recall) / 4, confusion["mean"]):
        raise ValueError("Unmatched all-label recall")
    return recall


def transfer(root):
    measured = read(root, "wf_morgan_test")
    verify(root, "morgan_test", measured["reference"])
    verify(root, "wf_morgan_plan", measured["protocol"])
    verify(root, "wf_morgan_predictions", measured["predictions"])
    fields = ("actors", "clips", "fits", "orders")
    if (
        [measured[k] for k in fields] != [6, 1800, 3, 8]
        or measured["classes"] != ["angry", "happy", "sad", "calm"]
        or not measured["gate"]["passed"]
    ):
        raise ValueError("Changed Morgan support or study decision")
    sources = {
        ANCHOR: "10M · original",
        "mv_small": "10M · matched head",
        "mv_wide": "178M · five views",
        "raw": "297M · before adaptation",
        CHOSEN: SOURCES[CHOSEN],
        **{k: SOURCES[k] for k in ("shallow", "late", "isolated", "project", "hybrid")},
    }
    previous = read(root, "morgan_test")["models"]
    primary = measured["models"][CHOSEN]["self"]
    totals = []
    per_class = []
    for key, label in sources.items():
        row = measured["models"][key]["self"]
        if key in previous and row != previous[key]["self"]:
            raise ValueError("Morgan baseline changed")
        classes = open_scores(measured["all_eight"][key]["self"])
        if not math.isclose(row["open"], sum(classes) / 4) or not math.isclose(
            row["accuracy"], sum(row["by_class"]) / 4
        ):
            raise ValueError("Unmatched average over intended classes")
        note = ""
        if key != CHOSEN:
            comparison = measured["contrasts"][key]
            gap = comparison["delta"]
            lo, hi = comparison["interval"]
            if (
                not math.isclose(primary["accuracy"] - row["accuracy"], gap, abs_tol=1e-7)
                or len(comparison["delta_by_talker"]) != 6
                or not -1 <= lo <= hi <= 1
                or not math.isclose(
                    comparison["secondary"]["open"]["delta"],
                    primary["open"] - row["open"],
                    abs_tol=1e-7,
                )
            ):
                raise ValueError("Unmatched Morgan contrast")
            note = f"297M − {label} · 4 labels · {100 * gap:+.2f} pp · 95% CI [{100 * lo:+.2f}, {100 * hi:+.2f}]"
        totals.append(entry(key, label, [row["accuracy"], row["open"]], note))
        per_class.append(entry(key, label, classes))
    return [
        panel(
            "wf_morgan",
            "Morgan accuracy",
            totals,
            ["Four labels", "Eight labels"],
            "percent",
            "mv_wide",
        ),
        panel(
            "wf_open",
            "Morgan recall with eight labels",
            per_class,
            [k.title() for k in measured["classes"]],
            "percent",
            "mv_wide",
        ),
    ]


def guidance(root):
    results = trial(root, "direction", "legacy")
    names = {
        "legacy": "10M · original",
        "guided_medium232": "10M · steering",
        "mv_wide": "178M · steering",
        "wf_gated": "297M · steering",
        "permuted": "Shuffled",
        "reverse": "Reversed",
        "double": "Double strength",
        "hard": "Top class",
        "replace": "Replace",
        "text": "Transcript only",
    }
    rows = [
        matched(results, k, label, "small" if k == "legacy" else k) for k, label in names.items()
    ]
    return panel(
        "reply_direction",
        "Audio embedding shifts",
        rows,
        ["Both ranked", "Both generated · chrF"],
        "percent",
        "small",
    )


def panels(root):
    if not (root / "wf_readout_test.json").exists():
        return []
    return [*wave(root), streaming(root), *transfer(root), *replies(root), guidance(root)]
