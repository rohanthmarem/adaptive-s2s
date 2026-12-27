import hashlib
import json
import math

if __package__:
    from .v6_perception_charts import panel
else:
    from v6_perception_charts import panel


NAMES = {
    "wide": "72M · wider",
    "continued": "18M · continued",
    "parent": "18M · before",
    "joint": "18M · before",
    "emotion2vec_base": "emotion2vec · local",
    "frozen12": "18M · frozen",
    "v5": "v5",
    "rms": "Loudness",
    "position": "Turn order",
    "shifted_wide": "72M · shifted",
    "cue": "Cues",
    "cue_plus_wide": "Cues + 72M",
    "cue_plus_continued": "Cues + 18M",
    "cue_plus_v5": "Cues + v5",
    "cue_plus_joint": "Cues + parent",
    "cue_plus_wide_lag": "Cues + past 72M",
    "misaligned_wide": "72M · shifted",
    "words": "Words",
    "wide_plus_words": "Words + 72M",
    "continued_plus_words": "Words + 18M",
    "published": "Ma et al. · paper",
    "updated": "Ratings · int8",
    "reference": "Refit · int8",
    "current": "Original · int8",
}
PRIMARY = ["wide", "continued"]
ARMS = {
    "lego": [*PRIMARY, "joint", "rms", "v5", "shifted_wide", "position"],
    "lego_crossfit": [
        "cue_plus_wide",
        "cue_plus_continued",
        "cue_plus_joint",
        "cue_plus_v5",
        "cue",
        "cue_plus_wide_lag",
        "rms",
    ],
    "slue": [*PRIMARY, "joint", "v5", "misaligned_wide", "words"],
    "slue_words": ["wide_plus_words", "continued_plus_words", "words"],
}
CALLS = [
    ("all", "All", 134, 19590),
    ("adjacent_turns", "Adjacent", 122, 398),
    ("equal_asr", "Same text", 86, 701),
    ("equal_asr_within_25pct_duration", "Same text + length", 69, 362),
]
SPEAKERS = [
    ("all", "All", 32, 91182),
    ("same_recording", "Same video", 32, 8523),
    ("opposite_labels", "Opposite", 26, 4554),
    ("words_score_gap_at_most_025", "Words close", 32, 3043),
]


def consistent(actual, expected):
    if not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-8):
        raise ValueError("Effect does not match the two original scores")


def series(key, values, detail="", *, intervals=None, paired=None, signed=False):
    if not all(math.isfinite(x) and x >= (-1 if signed else 0) for x in values):
        raise ValueError("Invalid width measurement")
    for estimates in (intervals, paired):
        if estimates is not None and (
            len(estimates) != len(values)
            or any(b and not (-1 <= b[0] <= b[1] <= 1) for b in estimates)
        ):
            raise ValueError("Invalid interval")
    return {
        "id": key,
        "label": NAMES[key],
        "values": values,
        "detail": detail,
        "intervals": intervals or [None] * len(values),
        "paired": paired or [None] * len(values),
        "control": key not in ("wide", "cue_plus_wide", "wide_plus_words", "updated"),
    }


def learning(dev):
    fits = dev["fits"]
    if (
        dev["phase"] != "dev"
        or dev["primary"] != PRIMARY
        or dev["supervision"] != "automatic_WavLM"
        or [dev["coverage"][k]["clips"] for k in ("train", "dev", "hold")] != [540558, 68517, 57763]
        or fits["wide"]["batches"] != fits["continued"]["batches"]
        or fits["wide"]["weights"] <= fits["continued"]["weights"]
    ):
        raise ValueError("Unmatched training controls")
    measurements, time = [], []
    steps = math.ceil(dev["coverage"]["train"]["clips"] / 96)
    for key in PRIMARY:
        fit = fits[key]
        epochs = fit["curve"]
        scores = [p["dev"]["score"] for p in epochs]
        elapsed = [p["elapsed"] for p in epochs]
        if (
            len(epochs) != 3
            or fit["updates"] != 3 * steps
            or fit["epoch"] != 1 + scores.index(max(scores))
            or any(p["epoch"] != i or p["step"] != steps * i for i, p in enumerate(epochs, 1))
            or not 0 < elapsed[0] < elapsed[1] < elapsed[2]
        ):
            raise ValueError("Changed exposure, selection or clock")
        consistent(max(scores), fit["best"])
        consistent(fit["best"], dev["metrics"]["arms"][key]["score"])
        detail = f"{fit['trainable']:,} trained · {fit['weights']:,} total · epoch {fit['epoch']} selected"
        measurements.append(series(key, scores, detail, signed=True))
        time.append(series(key, elapsed, detail))
    labels = ["Epoch 1", "Epoch 2", "Epoch 3"]
    return [
        panel("width_dev", "Learning · dev", measurements, labels, "spearman", "continued"),
        panel(
            "width_time", "GPU elapsed", time, [s + " ↓" for s in labels], "seconds", "continued"
        ),
    ]


def recordings(dev, held):
    scores = held["metrics"]
    detail = f"{scores['clips']:,} clips · {scores['documents']} eligible recordings"
    arms, effect = scores["arms"], scores["primary"]
    if (
        held["phase"] != "hold"
        or held["primary"] != PRIMARY
        or held["supervision"] != dev["supervision"]
        or scores["clips"] != dev["coverage"]["hold"]["clips"]
        or set(arms) != {*PRIMARY, "parent"}
        or any(a["documents"] != scores["documents"] for a in arms.values())
    ):
        raise ValueError("Different recording panel or training target")
    rows = []
    for key in [*PRIMARY, "parent"]:
        arm = arms[key]
        v, a, d = arm["by_document"]
        consistent(arm["score"], (v + a) / 2)
        paired = [effect["paired95"], *effect["paired95_dimensions"]] if key == "wide" else None
        rows.append(series(key, [arm["score"], v, a, d], detail, paired=paired, signed=True))
    for x, y, expected in zip(
        rows[0]["values"], rows[1]["values"], [effect["delta"], *effect["dimensions"]], strict=True
    ):
        consistent(x - y, expected)
    return panel(
        "width_hold",
        "Podcast transfer",
        rows,
        ["Mean · V/A", "Valence", "Arousal", "Dominance"],
        "spearman",
        "continued",
    )


def paper(doc):
    if (
        not doc["replayed_joint"]
        or (doc["actors"], doc["clips"]) != (24, 1440)
        or doc["controls"] != ["joint", "emotion2vec_base", "frozen12"]
    ):
        raise ValueError("Changed RAVDESS controls")
    results = []
    keys = ["WA", "UA", "WF1"]
    for split, label in [("speaker", "RAV · actors"), ("clip", "RAV · clips")]:
        part = doc[split]
        arms = part["models"]
        rows = []
        for key in [*PRIMARY, *doc["controls"]]:
            scores = arms[key]
            if len(scores["seeds"]) != 5:
                raise ValueError("Changed seed count")
            for metric in keys:
                consistent(scores[metric], sum(x[metric] for x in scores["seeds"]) / 5)
            delta = part["comparisons"]["continued"]["all"][key]
            consistent(scores["WA"] - arms["continued"]["WA"], delta["delta_reference_wa"])
            rows.append(
                series(
                    key,
                    [scores[k] for k in keys],
                    "24 actors · 5 seeds",
                    intervals=[delta["wa_ci95"], None, None],
                    paired=[delta["delta_reference_ci95"], None, None],
                )
            )
        if split == "clip":
            rows.append(
                series("published", [doc["published"][k] for k in keys], "ACL 2024 · other folds")
            )
        results.append(
            panel(
                "width_paper_" + split,
                label,
                rows,
                ["Accuracy", "Macro recall", "Weighted F1"],
                reference="continued",
            )
        )
    return results


def ordering(task, results):
    titles = {
        "lego": "Call anger",
        "lego_crossfit": "Calls + cues",
        "slue": "Interview valence",
        "slue_words": "Interviews + text",
    }
    target, baseline = ARMS[task][:2]
    unit, sections = ("calls", CALLS) if task.startswith("lego") else ("speakers", SPEAKERS)
    rows = []
    for key in ARMS[task]:
        values, ranges, paired = [], [], []
        for subset, _, n, pairs in sections:
            part = results[subset]
            if part["pairs"] != pairs or part[unit] != n:
                raise ValueError("Different pairing unit or number of comparisons")
            arm = part["arms"][key]
            values.append(arm["score"])
            ranges.append(arm["interval95"])
            if key == target:
                pair = part["comparisons"][target + "-" + baseline]
                consistent(arm["score"] - part["arms"][baseline]["score"], pair["delta"])
                if sum(pair[k] for k in ("wins", "ties", "losses")) != n:
                    raise ValueError("Incomplete paired references")
                paired.append(pair["paired95"])
        detail = " · ".join(f"{p:,} pairs/{n} {unit}" for _, _, n, p in sections)
        rows.append(series(key, values, detail, intervals=ranges, paired=paired or None))
    return panel("width_" + task, titles[task], rows, [s[1] for s in sections], reference=baseline)


def listeners(doc):
    systems = doc["estimates"]
    changes = doc["contrasts"]["updated_vs_current"]
    timing = doc["ticks"]
    result = []
    definitions = [
        (
            "live_heard",
            "What listeners heard",
            "percent",
            [
                ("ravdess", "majority", "Majority"),
                ("ravdess", "raw", "All votes"),
                ("ravdess", "actor", "Prompt"),
                ("ravdess", "unmixed_actor", "Prompt · raw"),
                ("cremad", "listener", "CREMA-D majority"),
                ("cremad", "unrestricted", "CREMA-D · 8-way"),
            ],
        ),
        (
            "live_loss",
            "Vote prediction",
            "loss",
            [
                ("ravdess", "ce", "Validity ↓"),
                ("ravdess", "Time1_ce", "First pass ↓"),
                ("ravdess", "Time2_ce", "Second pass ↓"),
                ("cremad", "listener_ce", "CREMA-D ↓"),
            ],
        ),
    ]
    for pid, label, unit, fields in definitions:
        rows = []
        for key in ("updated", "current", "reference"):
            if sum(systems[key]["ravdess"]["predicted"]) != 300:
                raise ValueError("Incomplete listener test")
            values, paired = [], []
            for domain, metric, _ in fields:
                x = systems[key][domain][metric]
                if key == "updated":
                    delta = changes[domain][metric]
                    consistent(x - systems["current"][domain][metric], delta["mean"])
                    paired.append(delta["ci95"])
                values.append(x)
            rows.append(
                series(
                    key, values, "RAVDESS · 5 actors / CREMA-D · 18 actors", paired=paired or None
                )
            )
        result.append(panel(pid, label, rows, [k for _, _, k in fields], unit, "current"))
    rows = []
    for key in ("updated", "current"):
        clock = timing[key]
        if (clock["ticks"], clock["files"]) != (59874, 1776):
            raise ValueError("Different replay counts")
        values = [clock["tick_ms"][k] for k in ("p50", "p95", "p99")]
        if values != sorted(values):
            raise ValueError("Inconsistent latency quantiles")
        detail = f"59,874 ticks · {clock['misses_80ms']} over 80 ms"
        rows.append(series(key, values, detail))
    result.append(
        panel(
            "live_listener_speed",
            "Time per tick",
            rows,
            ["Median ↓", "p95 ↓", "p99 ↓"],
            "ms",
            "current",
        )
    )
    return result


def charts(root):
    def exists(name):
        return (root / (name + ".json")).is_file()

    def read(name, **links):
        doc = json.loads((root / (name + ".json")).read_bytes())
        for key, source in links.items():
            path = root / (source + ".json")
            if doc[key] != hashlib.sha256(path.read_bytes()).hexdigest():
                raise ValueError(f"Chart {name} requires the original {source}")
        return doc

    result = []
    if exists("nv_width_dev"):
        dev = read("nv_width_dev", plan="nv_width")
        result.extend(learning(dev))
        if exists("nv_width_hold"):
            result.append(
                recordings(dev, read("nv_width_hold", lock="nv_width_dev", plan="nv_width"))
            )
    if exists("width_paper"):
        result.extend(
            paper(
                read(
                    "width_paper",
                    protocol="width_transfer_plan",
                    selection="nv_width_dev",
                    reference="nv_paper_eval",
                )
            )
        )
    for task in ("lego", "slue"):
        name = "width_" + task
        if exists(name):
            report = read(name, plan="width_transfer_plan", lock=name + "_predictions")
            if report["cohort"] != task:
                raise ValueError("Unexpected transfer task")
            result.append(ordering(task, report["results"]))
            if task == "lego":
                result.append(ordering("lego_crossfit", report["crossfit"]))
            else:
                result.append(ordering("slue_words", report["results"]))
    if exists("rav_ratings_runtime_test"):
        result.extend(listeners(read("rav_ratings_runtime_test", package="rav_ratings_runtime")))
    return result
