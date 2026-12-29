from itertools import pairwise
from math import isclose
from statistics import fmean

if __package__:
    from .v6_followup_charts import read, verify
    from .v6_listening_checks_charts import paired_counts
    from .v6_perception_charts import entry, panel
else:
    from v6_followup_charts import read, verify
    from v6_listening_checks_charts import paired_counts
    from v6_perception_charts import entry, panel

FILES = (
    "long_speech_plan",
    "long_speech_predictions",
    "long_speech_test",
    "prompt_precision_plan",
    "prompt_precision_predictions",
    "prompt_precision_test",
    "native_code_readout",
    "speech_prompt_replay_stop",
    "reply_lora_small_test",
    "reply_lora_small_predictions",
)
CLASSES = ("angry", "disgusted", "fearful", "happy", "neutral", "sad", "surprised")
VOICE = {
    "guided_medium232_live_full": "10M · original",
    "small": "10M · matched",
    "wide": "178M",
    "raw": "297M · unadapted",
    "gated": "297M · adapted",
    "project": "297M · projection",
    "pair": "24 layers · paired",
}
ROUTES = {
    "legacy": "10M · original",
    "initial": "Before tuning",
    "wf_gated": "297M · adapted",
    "mv_wide": "178M",
    "guided_medium232": "10M · matched",
    "wf_raw": "297M · unadapted",
    "wf_project": "297M · projection",
    "shared": "Shared shift",
    "reverse": "Reversed labels",
    "permuted": "Shuffled delivery",
    "uniform": "Equal weights",
    "pooled": "One vector",
    "text": "Transcript only",
    "zero": "Disabled",
    "oracle": "Oracle · reference label",
}


def check_voice(stats):
    table = stats["confusion"]
    if len(table) != 7 or any(
        len(row) != 8
        or sum(row) != 40
        or row[-1] != 0
        or any(type(x) is not int or x < 0 for x in row)
        for row in table
    ):
        raise ValueError("Changed recording counts or errors")
    hits = [table[i][i] for i in range(7)]
    f1 = fmean(2 * h / (40 + sum(column)) for h, column in zip(hits, zip(*table, strict=True)))
    chunks = stats["duration_quartiles"]
    if (
        stats["errors"] != 0
        or stats["total"] != 280
        or stats["correct"] != sum(hits)
        or not isclose(stats["weighted_f1"], f1, abs_tol=1e-12)
        or not isclose(stats["uar"], sum(hits) / 280)
        or stats["accuracy"] != sum(hits) / 280
        or stats["recall"] != {k: v / 40 for k, v in zip(CLASSES, hits, strict=True)}
        or len(chunks) != 4
        or sum(s["hits"] for s in chunks) != sum(hits)
        or any(
            c["n"] != 70
            or type(c["hits"]) is not int
            or not 0 <= c["hits"] <= 70
            or not 0 < c["min_samples"] <= c["max_samples"]
            or c["accuracy"] != c["hits"] / 70
            for c in chunks
        )
        or any(a["max_samples"] > b["min_samples"] for a, b in pairwise(chunks))
    ):
        raise ValueError("Inconsistent recording scores or durations")
    return [(c["min_samples"], c["max_samples"]) for c in chunks]


def validate_voice(report, plan):
    scores = report["local"]
    measures = plan["metrics"]
    if (
        report["source"] != plan["source"]
        or plan["source"]["n"] != 280
        or report["columns"] != [*CLASSES, "error"]
        or report["methods"] != measures
        or measures["speaker_ids"] is not False
        or measures["primary_effect"] != "gated_minus_wide"
        or report["status"] != "retrospective_frozen_listener_no_new_fit"
        or set(scores) != set(VOICE)
        or set(report["per_seed"]) != set(plan["models"]["arms"])
        or len(report["seeds"]) != 3
        or any(len(s) != 3 or any(not 0 <= x <= 1 for x in s) for s in report["per_seed"].values())
        or set(report["effects"]) != {measures["primary_effect"], *measures["secondary_effects"]}
    ):
        raise ValueError("Different long utterance task")
    bins = check_voice(scores["wide"])
    if any(check_voice(r) != bins for r in scores.values()):
        raise ValueError("Changed duration boundaries")
    for name, effect in report["effects"].items():
        a, b = name.split("_minus_")
        diff = scores[a]["correct"] - scores[b]["correct"]
        lo, hi = effect["interval"]
        if (
            diff != effect["wins"] - effect["losses"]
            or effect["wins"] + effect["losses"] + effect["ties"] != 280
            or any(type(effect[k]) is not int or effect[k] < 0 for k in ("wins", "losses", "ties"))
            or effect["delta"] != diff / 280
            or not -1 <= lo <= hi <= 1
        ):
            raise ValueError("Invalid paired change")
    seeds = report["per_seed"]
    delta = [x - y for x, y in zip(seeds["gated"], seeds["wide"], strict=True)]
    effect = report["effects"][measures["primary_effect"]]
    checks = {
        "effect_at_least_material": effect["delta"] >= measures["material"],
        "positive_lower_bound": effect["interval"][0] > 0,
        "three_seeds_positive": min(delta) > 0,
    }
    if report["screen"] != {
        "checks": checks,
        "passed": all(checks.values()),
        "seed_deltas": delta,
        "confirmatory": False,
        "promote": False,
    }:
        raise ValueError("Inconsistent transfer screen")
    return effect


def voice(root):
    report = read(root, "long_speech_test")
    verify(root, "long_speech_plan", report["plan"])
    verify(root, "long_speech_predictions", report["predictions"])
    effect = validate_voice(report, read(root, "long_speech_plan"))
    scores, recall, duration = [], [], []
    for key, label in VOICE.items():
        stats = report["local"][key]
        detail = f"{stats['correct']}/280"
        if key == "gated":
            lo, hi = effect["interval"]
            detail += (
                f" · Δ {100 * effect['delta']:+.2f} pp · 95% CI [{100 * lo:+.2f}, {100 * hi:+.2f}]"
            )
        scores.append(entry(key, label, [stats["accuracy"], stats["weighted_f1"]], detail))
        recall.append(entry(key, label, [stats["recall"][s] for s in CLASSES], "40 per class"))
        duration.append(
            entry(key, label, [c["accuracy"] for c in stats["duration_quartiles"]], "70 per group")
        )
    return [
        panel(
            "vocal_transfer",
            "Vocal Affect Bench",
            scores,
            ["Accuracy", "Weighted F1"],
            reference="wide",
        ),
        panel(
            "vocal_recall",
            "Recall by emotion",
            recall,
            [s.title() for s in CLASSES],
            reference="wide",
        ),
        panel(
            "vocal_duration",
            "Accuracy by clip length",
            duration,
            ["Shortest", "Q2", "Q3", "Longest"],
            reference="wide",
        ),
    ]


def pairs(report, section, n, actors, key, title):
    table = report["dynamic"]["arms"]
    rows = []
    for name, label in ROUTES.items():
        a = table[name][section]
        b = report["cached"]["arms"][name][section]
        counts = [a[k] for k in ("both", "free")]
        if any(
            r["actors"] != actors or r["pairs"] != n or [r["both"], r["free"]] != counts
            for r in (a, b)
        ) or any(type(v) is not int or not 0 <= v <= n for v in counts):
            raise ValueError("Unverified paired counts")
        rows.append(
            entry(name, label, [v / n for v in counts], f"{counts[0]}/{n} · {counts[1]}/{n}")
        )
    return panel(key, title, rows, ["Both ranked", "Both generated · chrF"], reference="legacy")


def responses(root):
    report = read(root, "prompt_precision_test")
    for key, field in (
        ("prompt_precision_plan", "design"),
        ("prompt_precision_predictions", "lock"),
        ("native_code_readout", "readout"),
        ("speech_prompt_replay_stop", "first_rejection"),
        ("reply_lora_small_test", "reference"),
    ):
        verify(root, key, report[field])
    original = read(root, "reply_lora_small_test")
    verify(root, "reply_lora_small_predictions", original["lock"])
    for condition in ("dynamic", "cached"):
        paired_counts(report[condition], "wf_gated", original["arms"]["paired"])
    matches = report["matches"]
    checks = [matches["direct"], *matches["repeat"].values(), *matches["cached"].values()]
    if (
        report["gate"]["promote"] is not False
        or report["gate"]["confirmatory"] is not False
        or report["template_replay"] != {"error": 0, "identical": 15, "rows": [0, 1, 2]}
        or len(checks) != 17
        or any(
            c["pass"] is not True or c["flips"] != 0 or c["over"] != 0 or c["identical"] != 15
            for c in checks
        )
    ):
        raise ValueError("Changed prompt replay")
    return [
        pairs(report, "primary", 71, 18, "prompt_pairs", "Neutral and expressive"),
        pairs(report, "expressive", 44, 14, "prompt_emotion", "Two expressive readings"),
    ]


def panels(root):
    result = []
    if (root / "long_speech_test.json").exists():
        result.extend(voice(root))
    if (root / "prompt_precision_test.json").exists():
        result.extend(responses(root))
    return result
