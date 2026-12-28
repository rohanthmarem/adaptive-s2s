import hashlib
import json

if __package__:
    from .v6_perception_charts import entry, panel
else:
    from v6_perception_charts import entry, panel


REVIEW = "../policy/reply_scale/score"
FILES = (
    "resd_plan",
    "resd_predictions",
    "resd_test",
    "speaker_history_predictions",
    "speaker_history_test",
    "decoder_late_plan",
    "decoder_late_predictions",
    "decoder_late_test",
    REVIEW,
)
DECODERS = {
    "paired": "9B · matched",
    "timing": "9B · timing and level",
    "shuffled": "9B · shuffled",
    "text": "9B · words alone",
    "paired_08": "0.8B · matched",
    "init": "9B · initial projection",
    "constant": "9B · constant input",
}
ENCODERS = {
    "wide": "72M",
    "continued": "18M · continued",
    "joint": "18M · original",
    "guided_medium232": "10M",
    "v5": "v5",
    "causal42": "42 acoustic features",
    "emotion2vec_base": "emotion2vec · local",
    "duration_rms": "Duration and level",
    "rate_mode": "Sample rate",
    "train_mode": "Most frequent class",
}


def read(root, key):
    return json.loads((root / f"{key}.json").read_bytes())


def verify(root, key, digest):
    if hashlib.sha256((root / f"{key}.json").read_bytes()).hexdigest() != digest:
        raise ValueError(f"Different chart source {key}")


def russian(root):
    test = read(root, "resd_test")
    verify(root, "resd_plan", test["plan"])
    verify(root, "resd_predictions", test["predictions"])
    reference = read(root, "resd_plan")["reference"]["as_printed_percent"]
    keys = ["WA", "UA", "WF1"]
    overall = test["all"]
    first, second = [test["per_original_rate"][k] for k in ("16000", "44100")]
    if [t["rows"] for t in (overall, first, second)] != [280, 151, 129]:
        raise ValueError("Unexpected RESD split")
    rows = []
    rates = []
    for name, title in ENCODERS.items():
        case = overall["models"][name]
        grouped = [cohort["models"][name]["WA"] for cohort in (first, second)]
        if (
            len(case["by_seed_WA"]) != 5
            or abs(151 * grouped[0] + 129 * grouped[1] - 280 * case["WA"]) > 1e-7
        ):
            raise ValueError("Inconsistent RESD rates")
        baseline = name in {"train_mode", "rate_mode", "duration_rms", "causal42"}
        rows.append(entry(name, title, [case[k] for k in keys], "280 clips · 5 seeds", baseline))
        rates.append(entry(name, title, grouped, "151 + 129 clips", baseline))
    rows.append(
        entry(
            "published",
            "Ma et al. · Table 4",
            [reference[k] / 100 for k in keys],
            "Published reference",
            True,
        )
    )
    return [
        panel(
            "russian_probe",
            "Russian · fixed split",
            rows,
            ["Accuracy ↑", "Mean recall ↑", "Weighted F1 ↑"],
            reference="continued",
        ),
        panel(
            "russian_rate",
            "Russian · recording rate",
            rates,
            ["16 kHz · accuracy ↑", "44.1 kHz · accuracy ↑"],
            reference="continued",
        ),
    ]


def profiles(root):
    data = read(root, "speaker_history_test")
    verify(root, "speaker_history_predictions", data["predictions"])
    arms = {
        "conditional": "Predicted class",
        "unconditional": "Global average",
        "none": "No history",
        "foreign": "Other speaker",
        "repeat": "Repeated turn",
    }
    rows = [
        entry(
            k,
            title,
            [
                data["means"]["wide.shared.12." + k][group]["listener_ce"]
                for group in ("equal_domain", "cremad", "ravdess", "italian")
            ],
            "72M · 4 orderings",
            k in ("foreign", "repeat"),
        )
        for k, title in arms.items()
    ]
    return panel(
        "previous_turns",
        "Recent voice history",
        rows,
        ["Equal corpus loss ↓", "CREMA-D ↓", "RAVDESS ↓", "Italian ↓"],
        "loss",
        "none",
    )


def paired_rows(arms, fields):
    rows = []
    for name, title in DECODERS.items():
        row = arms[name]["primary"]
        if row["pairs"] != 71 or row["actors"] != 18:
            raise ValueError("Unexpected same-word pairs")
        rows.append(
            entry(
                name,
                title,
                [row[k] / row["pairs"] for k in fields],
                "71 pairs · 18 actors",
                name not in ("paired", "paired_08"),
            )
        )
    return rows


def grading(root, result):
    score = read(root, REVIEW)
    bind = score["binding"]
    if (
        bind["branch"] != "late"
        or bind["locks"]["predictions"] != result["lock"]
        or bind["locks"]["design"] != result["design"]
    ):
        raise ValueError("Judgments refer to different outputs")
    verify(root, "decoder_late_test", bind["locks"]["test"])
    clips = []
    pairs = []
    for k in ("paired", "timing", "shuffled", "text", "paired_08"):
        sample = score["arms"][k]
        one = sample["unique"]
        both = sample["primary"]
        if one["n"] != 110 or both["n"] != 71 or both["actors"] != 18:
            raise ValueError("Missing graded replies")
        baseline = k not in ("paired", "paired_08")
        clips.append(
            entry(
                k,
                DECODERS[k],
                [one[f] / 110 for f in ("usable", "overread", "cause")],
                "110 clips",
                baseline,
            )
        )
        pairs.append(
            entry(
                k,
                DECODERS[k],
                [both[f] / 71 for f in ("supported", "both_usable", "relevant")],
                "71 pairs",
                baseline,
            )
        )
    return [
        panel(
            "scale_review",
            "Masked review · individual replies",
            clips,
            ["Usable ↑", "Overinterprets tone ↓", "Invents a cause ↓"],
            reference="paired_08",
        ),
        panel(
            "scale_ground",
            "Masked review · both replies",
            pairs,
            ["Supported contrast ↑", "Both usable ↑", "Both relevant ↑"],
            reference="paired_08",
        ),
    ]


def late(root):
    result = read(root, "decoder_late_test")
    verify(root, "decoder_late_plan", result["design"])
    verify(root, "decoder_late_predictions", result["lock"])
    predictions = read(root, "decoder_late_predictions")
    if (
        predictions["design"] != result["design"]
        or predictions["primary_eligible"]
        or predictions["late_by_seconds"] <= 0
        or result["gate"]["time_passed"]
    ):
        raise ValueError("Expected exploratory timing status")
    metrics = result["arms"]
    panels = [
        panel(
            "scale_answers",
            "9B · reference replies",
            paired_rows(metrics, ("both", "direction", "opposite")),
            ["Both preferred ↑", "Joint assignment ↑", "Both reversed ↓"],
            reference="paired_08",
        ),
        panel(
            "scale_words",
            "9B · generated wording",
            paired_rows(metrics, ("free", "free_opposite", "same")),
            ["Both closer ↑", "Both reversed ↓", "Identical replies ↓"],
            reference="paired_08",
        ),
    ]
    if (root / f"{REVIEW}.json").is_file():
        panels.extend(grading(root, result))
    return panels


def panels(root):
    rows = []
    if (root / "resd_test.json").is_file():
        rows.extend(russian(root))
    if (root / "speaker_history_test.json").is_file():
        rows.append(profiles(root))
    if (root / "decoder_late_test.json").is_file():
        rows.extend(late(root))
    return rows
