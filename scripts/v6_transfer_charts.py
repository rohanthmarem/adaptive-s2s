import hashlib
import json

if __package__:
    from .v6_perception_charts import entry, panel
else:
    from v6_perception_charts import entry, panel


NAMES = {
    "continued.both.12": "18M · averaged",
    "mixed.matched": "10M · mixed",
    "mixed.grown": "39M · mixed",
    "pitch_rms_duration_dev_linear": "Pitch, level, duration",
    "equal_probability": "Uniform",
    "wide.ensemble.12": "72M · ensemble",
    "wide.both.12": "72M · averaged",
    "wide": "72M",
    "joint": "18M · original",
    "continued": "18M · continued",
    "emotion2vec_base": "emotion2vec · base",
}
for net, size in (("wide", 72), ("continued", 18)):
    for mode, title in (("shared", "shared"), ("final", "final loss")):
        for layer in (4, 8, 12):
            NAMES[f"{net}.{mode}.{layer}"] = f"{size}M · {title} · {layer}/12"


def row(name, values, detail=""):
    return entry(
        name,
        NAMES[name],
        values,
        detail,
        name
        in (
            "mixed.matched",
            "emotion2vec_base",
            "equal_probability",
            "pitch_rms_duration_dev_linear",
        ),
    )


def paper(doc):
    splits = ("clip", "speaker")
    models = ("wide", "continued", "joint", "emotion2vec_base")
    if any(
        set(doc[s]["models"]) != set(models)
        or any(len(doc[s]["models"][k]["seeds"]) != 5 for k in models)
        for s in splits
    ):
        raise ValueError("Missing matched RAVDESS folds")
    rows = [row(key, [doc[s]["models"][key]["WA"] for s in splits]) for key in models]
    measures = ["WA", "UA", "WF1"]
    speakers = [row(key, [doc["speaker"]["models"][key][m] for m in measures]) for key in models]
    return [
        panel(
            "pw_split",
            "RAVDESS · speaker overlap",
            rows,
            ["Random clips", "New speakers"],
            reference="continued",
        ),
        panel(
            "pw_speakers",
            "RAVDESS · held speakers",
            speakers,
            measures,
            reference="emotion2vec_base",
        ),
    ]


def bengali(doc):
    record = doc["panel"]
    if (
        record["recordings"],
        record["ratings"],
        record["people"],
        record["majority"],
        record["eligible_pairs"],
    ) != (7000, 14000, 50, 4604, 8647) or doc["primary"] != ["wide.shared.4", "wide.final.4"]:
        raise ValueError("Changed Bengali listener panel")
    models = list(doc["means"])
    order = [
        "wide.shared.12",
        "wide.final.12",
        "continued.shared.12",
        "continued.final.12",
        "mixed.grown",
        "mixed.matched",
        "wide.shared.8",
        "wide.shared.4",
        "wide.final.4",
        "pitch_rms_duration_dev_linear",
        "equal_probability",
    ]
    if not set(order).issubset(models):
        raise ValueError("Missing transfer controls")

    def values(*fields):
        return [row(k, [doc["means"][k][f] for f in fields]) for k in order]

    return [
        panel(
            "bn_transfer",
            "Bengali · unseen voices",
            values("majority_accuracy", "top1_agreement", "actor_accuracy"),
            ["Two agree", "All votes", "Actor label"],
            reference="continued.shared.12",
        ),
        panel(
            "bn_contrast",
            "Bengali · same words",
            values("listener_pair_direction", "listener_pair_both"),
            ["Relative order", "Both labels"],
            reference="mixed.matched",
        ),
        panel(
            "bn_cost",
            "Bengali · early layers",
            values("listener_ce", "brier"),
            ["Listener loss", "Brier score"],
            "loss",
            "wide.final.4",
        ),
    ]


def losses(doc, merge):
    if any(
        doc["cohort"][d]["rows"] != n
        for d, n in (("cremad", 1476), ("ravdess", 300), ("italian", 1334))
    ):
        raise ValueError("Changed listener denominators")
    if merge:
        order = [
            "wide.both.12",
            "wide.ensemble.12",
            "wide.final.12",
            "wide.shared.12",
            "continued.both.12",
            "mixed.matched.mean",
            "mixed.grown.mean",
        ]
    else:
        order = [
            f"{name}.{loss}.{n}"
            for n in (4, 8, 12)
            for name in ("wide", "continued")
            for loss in ("shared", "final")
        ] + ["mixed.matched", "mixed.grown"]
    rows = [
        row(
            k.removesuffix(".mean"),
            [
                doc["means"][k][d]["listener_ce"]
                for d in ("equal_domain", "cremad", "ravdess", "italian")
            ],
        )
        for k in order
    ]
    key = "merged_loss" if merge else "exits_loss"
    label = "Averaged checkpoints" if merge else "Intermediate layers"
    return panel(
        key,
        label,
        rows,
        ["Equal average", "CREMA-D", "RAVDESS", "Italian"],
        "loss",
        "wide.final.12" if merge else "wide.final.4",
    )


def runtime(doc):
    ids = [
        "mixed.matched",
        "continued.shared.12",
        "wide.shared.4",
        "wide.shared.8",
        "wide.shared.12",
        "wide.final.12",
    ]
    if set(doc["models"]) != set(ids):
        raise ValueError("Incomplete replay")
    timing = []
    accuracy = []
    for key in ids:
        scores = doc["models"][key]
        t = scores["timing"]
        if (t["ticks"], t["files"], t["misses_80ms"]) != (59874, 1776, 0):
            raise ValueError("Incomplete replay or missed deadline")
        times = t["tick_ms"]
        timing.append(
            row(
                key,
                [times["p95"], times["p50"], times["p99"], times["max"], t["readout_ms"]["p95"]],
                f"{t['push_and_predict_s']:.2f} s · 1,776 clips",
            )
        )
        accuracy.append(
            row(
                key,
                [
                    scores[name][metric]
                    for metric in ("majority_accuracy", "actor_accuracy")
                    for name in ("cremad", "ravdess")
                ],
            )
        )
    return [
        panel(
            "exits_time",
            "Streaming · integer CPU",
            timing,
            ["Tick p95", "Tick median", "Tick p99", "Tick maximum", "Readout p95"],
            "ms",
            "wide.shared.12",
        ),
        panel(
            "exits_quality",
            "Streaming · agreement",
            accuracy,
            ["CREMA-D majority", "RAVDESS majority", "CREMA-D actor", "RAVDESS actor"],
            reference="wide.shared.12",
        ),
    ]


def charts(root):
    result = []
    for name, builder, receipt in [
        ("subesco_test", bengali, ("audit", "subesco_listener_panel")),
        ("paper_width_test", paper, ("predictions", "paper_width_predictions")),
        ("exits_runtime_test", runtime, ("capture", "exits_runtime_capture")),
        ("exits_test", None, None),
        ("merge_test", None, None),
    ]:
        path = root / (name + ".json")
        if not path.is_file():
            continue
        doc = json.loads(path.read_bytes())
        if receipt:
            key, source = receipt
            source_path = root / (source + ".json")
            if doc[key] != hashlib.sha256(source_path.read_bytes()).hexdigest():
                raise ValueError("Changed " + source)
            result.extend(builder(doc))
        else:
            merged = name == "merge_test"
            stems = [
                "listener_growth_predictions",
                "exits_wide_predictions",
                "exits_continued_predictions",
            ]
            if merged:
                stems.append("merge_predictions")
            expected = {
                f"experiments/encoder_v6/{stem}.json": hashlib.sha256(
                    (root / (stem + ".json")).read_bytes()
                ).hexdigest()
                for stem in stems
            }
            if doc["locks" if merged else "inputs"] != expected:
                raise ValueError("Changed listener forecast inputs")
            result.append(losses(doc, merged))
    if (root / "detroit_ami.json").is_file() and (root / "detroit_test.json").is_file():
        result.extend(conversation(root))
    return result


def conversation(root):
    def source(stem, field, target):
        doc = json.loads((root / f"detroit_{stem}.json").read_bytes())
        if doc[field] != hashlib.sha256((root / f"detroit_{target}.json").read_bytes()).hexdigest():
            raise ValueError(f"Changed Detroit {target}")
        return doc

    doc = source("test", "predictions", "predictions")
    test = source("ami", "lock", "dev")
    if doc["interviews"] != 25 or doc["primary"]["comparison"] != ["wide", "continued"]:
        raise ValueError("Unexpected Detroit comparison")
    names = {
        "v5": "v5 · refit",
        "small": "10M",
        "large": "18M · frozen",
        "joint": "18M · joint",
        "continued": "18M · continued",
        "wide": "72M",
    }
    alerts = []
    meetings = []
    for arm, label in names.items():
        record = doc["pooled_line_alerts"]["filled_pause"][arm]
        if (
            (record["lines"], record["positives"]) != (15321, 3123)
            or not 0 <= record["matched"] <= min(record["positives"], record["alerts"])
            or record["alerts"] <= 0
            or record["alerts"] > record["lines"]
            or record["matched"] / record["alerts"] != record["precision"]
            or record["matched"] / 3123 != record["recall"]
        ):
            raise ValueError("Inconsistent Detroit line counts")
        alerts.append(
            entry(
                arm,
                label,
                [record["precision"], record["recall"]],
                f"{record['matched']} hits · {record['alerts'] - record['matched']} false alarms",
                arm == "v5",
            )
        )
        quality = test["arms"][arm]["quality"]
        if len(quality["by_team"]) != 5:
            raise ValueError("Changed AMI team coverage")
        meetings.append(
            entry(
                arm,
                label,
                [
                    quality["macro"],
                    quality["events"]["filled_pause"]["ap"],
                    quality["events"]["laugh"]["ap"],
                ],
                control=arm == "v5",
            )
        )
    arms = names | {"wide_shift": "72M · shifted 5 s", "duration": "Duration", "rms": "Level"}
    rows = []
    for k, expected, title, abbreviation in [
        ("filled_pause", (25, 15321, 3123, 144460, 48627), "Uh or um", "fill"),
        ("laugh", (20, 12170, 102, 4940, 1667), "Laughter", "laugh"),
    ]:
        cohort = doc["events"][k]
        if (
            tuple(cohort[q] for q in ("eligible", "lines", "positives", "pairs", "exact_pairs"))
            != expected
        ):
            raise ValueError(f"Changed Detroit {k} denominator")
        scores = cohort["scores"]
        ranking = []
        for arm, label in arms.items():
            detail = (
                f"{scores[arm + '_on_time']['matched']:.2%} by line end" if arm in names else ""
            )
            values = [scores[arm]["matched"], scores[arm]["exact"]]
            ranking.append(
                entry(arm, label, values, detail, control=arm not in names or arm == "v5")
            )
        rows.append(
            panel(
                "dt_" + abbreviation,
                "Detroit · " + title,
                ranking,
                ["Within 80 ms", "Equal duration"],
                reference="continued",
            )
        )
    ranking = [
        entry(
            arm,
            label,
            [doc["events"][cue]["scores"][arm]["ap"] for cue in ("filled_pause", "laugh")],
            control=arm not in names or arm == "v5",
        )
        for arm, label in arms.items()
    ]
    return [
        rows[0],
        panel(
            "dt_ap",
            "Detroit · average precision",
            ranking,
            ["Uh or um", "Laughter"],
            reference="v5",
        ),
        panel(
            "dt_alerts", "Detroit · flagged lines", alerts, ["Precision", "Recall"], reference="v5"
        ),
        rows[1],
        panel(
            "dt_ami",
            "AMI · event transfer",
            meetings,
            ["Average", "Uh or um", "Laughter"],
            reference="large",
        ),
    ]
