from __future__ import annotations

from statistics import fmean

if __package__:
    from .v6_followup_charts import read, verify
    from .v6_perception_charts import entry, panel
else:
    from v6_followup_charts import read, verify
    from v6_perception_charts import entry, panel


TUNED = "../policy/reply_lora/score"
ACTION = "../policy/action_mask/score"
REQUESTS = "../reasoning/requests"
STYLE = "../reasoning/styletalk"
SYNTH = "../synthesis/first_audio_v"
SYNTHESIS = [SYNTH + stage for stage in ("6/continuation", "7", "8")]
FILES = (
    "cafe_test",
    "cafe_predictions",
    "speaker_dev",
    "speaker_predictions",
    "speaker_test",
    "speaker_match",
    "prominence_comparison",
    "prominence_test",
    "prominence_published_predictions",
    "prominence_predictions",
    "style_test",
    "style_custody",
    STYLE + "/blind_capture",
    STYLE + "/blind_capture_lock",
    "reply_lora_large_test",
    "reply_lora_large_predictions",
    TUNED,
    "action_continuation_test",
    "action_continuation_predictions",
    ACTION,
    REQUESTS + "/scores",
    REQUESTS + "/predictions",
    *(base + "/" + name for base in SYNTHESIS for name in ("result", "lock")),
)


def french(root):
    result = read(root, "cafe_test")
    verify(root, "cafe_predictions", result["lock"])
    category = result["category"]
    intensity = result["instructed_intensity"]
    labels = {
        "guided_medium232": "10M",
        "continued": "18M · continued",
        "wide": "72M",
        "joint": "18M · joint",
        "emotion2vec_base": "emotion2vec base",
        "causal42": "42 acoustics",
        "duration_rms": "Length and level",
        "v5": "v5",
    }
    roles = []
    pairs = []
    for k, label in labels.items():
        roles.append(entry(k, label, [category[f]["arms"][k]["WA"] for f in ("speaker", "clip")]))
        pairs.append(
            entry(k, label, [intensity[f]["arms"][k]["accuracy"] for f in ("recorded", "leveled")])
        )
    return [
        panel(
            "cafe_role",
            "French speech",
            roles,
            ["New actor", "Mixed actors"],
            reference="emotion2vec_base",
        ),
        panel(
            "cafe_power",
            "Stronger reading",
            pairs,
            ["Original level", "Level matched"],
            reference="causal42",
        ),
    ]


def speakers(root):
    dev = read(root, "speaker_match")
    test = read(root, "speaker_test")
    verify(root, "speaker_dev", dev["source"])
    verify(
        root,
        "speaker_predictions",
        test["inputs"]["experiments/encoder_v6/speaker_predictions.json"],
    )
    if dev["plan"] != test["inputs"]["experiments/encoder_v6/speaker_plan.json"]:
        raise ValueError("Different speaker study")
    identities = []
    votes = []
    for k, label in (
        ("wide.shared", "Ordinary"),
        ("speaker", "Suppress speaker"),
        ("permuted", "Permuted labels"),
    ):
        rates = [dev["results"][f"{k}.{seed}"] for seed in (32677, 51701, 92531)]
        identities.append(
            entry(k, label, [fmean(r[t]["balanced_top1"] for r in rates) for t in ("6", "7", "8")])
        )
        metrics = test["means"]["wide.shared.12" if k == "wide.shared" else k]
        votes.append(
            entry(
                k,
                label,
                [
                    metrics[t]["listener_ce"]
                    for t in ("equal_domain", "cremad", "italian", "ravdess")
                ],
            )
        )
    return [
        panel(
            "hide_id",
            "Recognize voice",
            identities,
            ["CREMA-D", "Italian", "RAVDESS"],
            reference="wide.shared",
        ),
        panel(
            "hide_cost",
            "Match listeners",
            votes,
            ["Mean ↓", "CREMA-D ↓", "Italian ↓", "RAVDESS ↓"],
            "loss",
            "wide.shared",
        ),
    ]


def correlation(k, label, values):
    if not all(-1 <= v <= 1 for v in values):
        raise ValueError("Invalid Pearson coefficient")
    return entry(k, label, []) | {"values": values, "intervals": [None] * len(values)}


def emphasis(root):
    test = read(root, "prominence_test")
    comparison = read(root, "prominence_comparison")
    verify(root, "prominence_predictions", test["predictions"])
    verify(root, "prominence_published_predictions", comparison["release"])
    if not comparison["no_training_split_claim"] or comparison["test"]["words"] != 6717:
        raise ValueError("Unexpected emphasis evaluation")
    labels = {
        "guided_medium232_fused": "10M",
        "continued_fused": "18M · continued",
        "wide_fused": "72M",
        "wide_now": "72M · current",
        "wide_final": "72M · last layer",
        "joint_fused": "18M · joint",
        "raw": "Raw acoustics",
        "clock": "Word timing",
    }
    readers = []
    for k, label in labels.items():
        scores = test["arms"][k]
        readers.append(
            correlation(k, label, [scores[c]["macro_pearson"] for c in ("aligned", "rotated")])
        )
    words = []
    for k, label in (
        labels | {"published": "Released model", "published_without_gaps": "Released · no gaps"}
    ).items():
        metrics = comparison["spoken"][k]["all_responses"]
        if metrics["count"] != comparison["test"]["words"]:
            raise ValueError("Inconsistent spoken-word count")
        words.append(correlation(k, label, [metrics["pearson"]]))
    return [
        panel(
            "stress_readers",
            "Reader average",
            readers,
            ["Matched", "Rotated"],
            "correlation",
            "raw",
        ),
        panel("stress_match", "Emphasis", words, ["Spoken words"], "correlation", "published"),
    ]


def style(root):
    result = read(root, "style_test")
    verify(root, "style_custody", result["custody"])
    verify(root, STYLE + "/blind_capture_lock", result["lock"])
    verify(root, STYLE + "/blind_capture", result["capture"])
    labels = {
        "wide_soft": "72M",
        "small_soft": "10M",
        "small_wide_mean_soft": "Average",
        "causal42_soft": "42 acoustics",
        "pitch_level_clock_soft": "Pitch, level and time",
        "timing_soft": "Timing only",
        "circular_audio_soft": "Shifted speech",
        "oracle": "Given style",
    }
    pairs = result["dyads"]
    new = pairs["slices"]["new_current_words"]
    timing = result["timing"]["milliseconds"]
    if (pairs["total"], new["kept"], result["metric"]) != (342, 47, "complete_dialogue"):
        raise ValueError("Different style selection task")
    rows = [
        entry(
            k, label, [pairs["arms"][k]["both"] / pairs["total"], new["complete"][k] / new["kept"]]
        )
        for k, label in labels.items()
    ]
    elapsed = []
    for k, label in (("small", "10M"), ("wide", "72M")):
        values = timing[k + "_frontend_plus_pool_ms"]
        if values["count"] != 812:
            raise ValueError("Different timed turns")
        elapsed.append(entry(k, label, [values["median"], values["p95"]]))
    return [
        panel(
            "style_dyads",
            "Both replies",
            rows,
            ["All 342", "New words · 47"],
            reference="small_soft",
        ),
        panel("style_cost", "Time per turn", elapsed, ["Median ↓", "p95 ↓"], "ms", "small"),
    ]


def tuned(root):
    trial = read(root, "reply_lora_large_test")
    review = read(root, TUNED)
    locks = review["binding"]["locks"]
    verify(root, "reply_lora_large_test", locks["test"])
    verify(root, "reply_lora_large_predictions", trial["lock"])
    if (
        trial["lock"] != locks["predictions"]
        or trial["interrupted_run"] != locks["interrupted_run"]
    ):
        raise ValueError("Mismatch between scored and reviewed replies")
    labels = {
        "paired": "Paired",
        "timing": "Timing and level",
        "shuffled": "Shuffled",
        "base_paired": "Frozen model",
        "disabled": "Adapter off",
        "text": "Transcript",
        "constant": "Constant",
    }
    ranks = []
    generated = []
    quality = []
    for k, label in labels.items():
        metrics = trial["arms"][k]["primary"]
        ratings = review["arms"]["frozen_paired" if k == "base_paired" else k]["unique"]
        if metrics["pairs"] != 71 or ratings["n"] != 110:
            raise ValueError("Inconsistent reply coverage")
        ranks.append(entry(k, label, [metrics[m] / 71 for m in ("both", "direction")]))
        generated.append(entry(k, label, [metrics[m] / 71 for m in ("free", "free_opposite")]))
        quality.append(
            entry(k, label, [ratings[m] / 110 for m in ("usable", "any_fact", "overread")])
        )
    return [
        panel(
            "tuned_choice",
            "9B · ranking",
            ranks,
            ["Both correct", "Assignment"],
            reference="base_paired",
        ),
        panel(
            "tuned_say",
            "9B · wording",
            generated,
            ["Both closer", "Reversed ↓"],
            reference="base_paired",
        ),
        panel(
            "tuned_audit",
            "9B · review",
            quality,
            ["Usable", "Unsupported ↓", "Overread ↓"],
            reference="base_paired",
        ),
    ]


def history(root):
    trial = read(root, "action_continuation_test")
    review = read(root, ACTION)
    verify(root, "action_continuation_test", review["binding"]["study"])
    verify(root, "action_continuation_predictions", trial["predictions"])
    scores = {}
    for arm in review["arms"].values():
        condition = arm["condition"]
        k = condition["adapter"] + "." + condition["history"]
        strict = trial["arms"][k]
        pairs = arm["pairs"]["all"]
        turns = arm["items"]["all"]
        if (
            k in scores
            or (pairs["n"], turns["n"]) != (48, 96)
            or (pairs["strict"], turns["strict"]) != (strict["both"], strict["correct"])
        ):
            raise ValueError("Different history judgments")
        scores[k] = (pairs, turns)
    rows = [[], []]
    for k, label in (
        ("ce", "Standard training"),
        ("whole", "Sentence loss"),
        ("token", "Token loss"),
        ("shuffled", "Shuffled"),
        ("base", "Untuned"),
    ):
        for target, full, last in zip(rows, scores[k + ".full"], scores[k + ".last"], strict=True):
            target.append(
                entry(
                    k,
                    label,
                    [
                        full["strict"] / full["n"],
                        full["semantic"] / full["n"],
                        last["semantic"] / last["n"],
                    ],
                )
            )
    labels = ["Strict", "Meaning", "Final only · meaning"]
    return [
        panel("action_pair", "Complete pairs", rows[0], labels, reference="ce"),
        panel("action_turn", "Individual replies", rows[1], labels, reference="ce"),
    ]


def requests(root):
    result = read(root, REQUESTS + "/scores")
    verify(root, REQUESTS + "/predictions", result["predictions"])
    moves = []
    passed = []
    for k, label in (
        ("learned", "Learned tokens"),
        ("flipped", "Swapped"),
        ("constant", "Constant"),
        ("explicit", "Text instruction"),
        ("bare", "No signal"),
    ):
        data = result["totals"][k]
        if data["cells"] != 96:
            raise ValueError("Unexpected request count")
        moves.append(
            entry(
                k,
                label,
                [data[m] / data["cells"] for m in ("declared_move", "spoken_move", "option")],
            )
        )
        passed.append(
            entry(k, label, [data["content"] / 96, data["joint"] / 96, data["complete"] / 24])
        )
    return [
        panel(
            "request_labels",
            "Answer or offer",
            moves,
            ["Declared", "Spoken", "Option"],
            reference="explicit",
        ),
        panel(
            "request_match",
            "Grounded reply",
            passed,
            ["Content", "Joint", "All four"],
            reference="explicit",
        ),
    ]


def synthesis(root):
    phases = [read(root, base + "/result") for base in SYNTHESIS]
    for index, (base, phase) in enumerate(zip(SYNTHESIS, phases, strict=True)):
        verify(root, base + "/lock", phase["hashes"]["lock.json"] if index else phase["lock"])
    early, warm, stress = phases
    stream = early["comparisons"]["primary"]["overall"]
    primed = warm["groups"]["pooled"]["primary"]
    timing = [
        (
            "voice_stream",
            "Early playback",
            stream,
            None,
            48,
            "Accelerate · blocking",
            "Fourier · early",
        ),
        ("voice_warm", "First turn", primed["first"], primed["steady"], 24, "Unprimed", "Primed"),
        (
            "voice_stress",
            "Varied lengths",
            stress["first"]["metrics"],
            stress["steady"]["metrics"],
            31,
            "Unprimed",
            "Primed",
        ),
    ]
    panels = []
    for key, title, first, later, n, baseline, candidate in timing:
        rows = []
        metrics = ["First mean ↓", "First p95 ↓"]
        if later:
            metrics.append("Later mean ↓")
        for arm, label in (("reference", baseline), ("trial", candidate)):
            start = first["first_nonquiet_ms"][arm]
            if start["n"] != n:
                raise ValueError("Changed synthesis coverage")
            values = [start["mean"], start["p95"]]
            if later:
                steady = later["first_nonquiet_ms"][arm]
                if steady["n"] != (72 if n == 24 else 62):
                    raise ValueError("Changed later turn coverage")
                values.append(steady["mean"])
            rows.append(entry(arm, label, values))
        panels.append(panel(key, title, rows, metrics, "ms", "reference"))
    return panels


def panels(root):
    if not (root / f"{REQUESTS}/scores.json").exists():
        return []
    return [
        *french(root),
        *speakers(root),
        *emphasis(root),
        *style(root),
        *tuned(root),
        *history(root),
        *requests(root),
        *synthesis(root),
    ]
