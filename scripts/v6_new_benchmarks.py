from math import isclose, isfinite
from statistics import fmean

if __package__:
    from .v6_perception_charts import entry, panel
else:
    from v6_perception_charts import entry, panel


MODELS = {
    "mixed.grown": "39M · mixed",
    "mixed.matched": "10M · mixed",
    "english.grown": "39M · English",
    "english.matched": "10M · English",
    "wide": "72M",
    "continued": "18M · continued",
    "joint": "18M · original",
    "guided_medium232": "10M · refit",
    "guided_medium232_29": "10M · guided",
    "v5": "v5",
}
CHOICE = ("conflict", "agreement", "all")
SUBSETS = ("all", "en", "zh", "conflict", "agreement")
CONTROL = "mixed.matched"
PAIR = "mixed.grown-mixed.matched"
SYNTH = {"candidate": "Fourier", "whole": "Uncropped", "fused": "Fused", "accelerate": "Accelerate"}


def agreement(doc):
    audit = doc["choice_audit_in_sample"]
    for key in SUBSETS:
        row = audit[key]
        repeated = {"agreement": 100, "conflict": 0, "all": 100}.get(key, 50)
        if (
            row["n"] != (200 if key == "all" else 100)
            or row["conflicts"] != row["n"] - repeated
            or row["targets"][4] != 0
            or row["repeated"] != repeated
            or row["repeated_gold"] != repeated
            or not repeated <= row["first_duplicate_or_A_correct"] <= row["n"]
            or sum(row["targets"]) != row["n"]
            or sum(row["positions"]) != row["n"]
            or sum(row["choices_appearances"]) != row["n"] * 4
        ):
            raise ValueError("Unexpected HumDial option audit")
    for k in ("conflicts", "repeated", "first_duplicate_or_A_correct"):
        if any(
            audit["all"][k] != audit[a][k] + audit[b][k]
            for a, b in (("agreement", "conflict"), ("en", "zh"))
        ):
            raise ValueError("Option counts changed across strata")


def checked_values(doc, arm):
    rows = doc["listener"]["summary"][arm]
    expected = 3 if arm.startswith(("mixed.", "english.")) else 1
    for metric in ("four", "seven"):
        for key in SUBSETS:
            x = rows[key]
            values = x["seeds"][metric]
            if (
                x["n"] != doc["choice_audit_in_sample"][key]["n"]
                or len(values) != expected
                or any(not 0 <= v <= 1 for v in values)
                or not isclose(x[metric], fmean(values), abs_tol=1e-10)
                or any(not isclose(v * x["n"], round(v * x["n"]), abs_tol=1e-8) for v in values)
            ):
                raise ValueError("Inconsistent HumDial scores")
        for a, b in (("agreement", "conflict"), ("en", "zh")):
            if not isclose(
                rows["all"][metric], (rows[a][metric] + rows[b][metric]) / 2, abs_tol=1e-10
            ):
                raise ValueError("HumDial subtotal disagrees with full set")
    return rows


def interval(doc, key, metric):
    estimate = doc["contrasts"][key][PAIR][metric]
    left, right = PAIR.split("-")
    x, y = [doc["listener"]["summary"][arm][key][metric] for arm in (left, right)]
    low, high = estimate["interval"]
    if (
        not isclose(estimate["mean"], x - y, abs_tol=1e-10)
        or not -1 <= low <= high <= 1
        or estimate["clusters"] < 2
    ):
        raise ValueError("Mismatched paired interval")
    return [low, high]


def humdial(doc):
    agreement(doc)
    if set(doc["listener"]["summary"]) != set(MODELS):
        raise ValueError("Changed model list")
    full = []
    offered = []
    for arm, title in MODELS.items():
        rows = checked_values(doc, arm)
        n = len(rows["all"]["seeds"]["four"])
        for dest, metric, keys in ((full, "seven", SUBSETS[:3]), (offered, "four", CHOICE)):
            item = entry(
                arm,
                title,
                [rows[k][metric] for k in keys],
                "3 paired seeds" if n == 3 else "1 checkpoint",
            )
            if arm == "mixed.grown":
                item["paired"] = [interval(doc, k, metric) for k in keys]
            dest.append(item)
    audit = doc["choice_audit_in_sample"]
    checks = [
        entry("unweighted", "Uniform · position", [0.25] * 3, "4 positions", True),
        entry(
            "non_neutral",
            "Uniform · subset",
            [audit[k]["uniform_distinct_non_neutral"] for k in CHOICE],
            "Skip neutral and repeats",
            True,
        ),
        entry(
            "prior",
            "Most frequent",
            [audit[k]["majority_available_label"] for k in CHOICE],
            "In-sample per subset",
            True,
        ),
        entry(
            "duplicate",
            "First duplicate or A",
            [audit[k]["first_duplicate_or_A_correct"] / audit[k]["n"] for k in CHOICE],
            "Post hoc · no audio",
            True,
        ),
    ]
    labels = ["Conflict · 100", "Agree · 100", "All · 200"]
    return [
        panel(
            "humdial_unrestricted",
            "Seven emotions",
            full,
            ["All · 200", "English · 100", "Chinese · 100"],
            reference=CONTROL,
        ),
        panel("humdial_choices", "Four options", offered, labels, reference=CONTROL),
        panel("humdial_leak", "Option audit", checks, labels, reference="unweighted"),
    ]


def fourier(doc):
    if (
        doc["split"] != "development"
        or doc["held_access"]
        or doc["promotion"]
        or not doc["development_gates_passed"]
        or doc["time_failures"]
        or set(doc["per_arm"]) != set(SYNTH)
        or set(doc["candidate"]) != set(SYNTH) - {"candidate"}
    ):
        raise ValueError("Unverified Fourier development run")
    stats = ("first_ms", "full_ms", "cpu_ms", "cold_ms")
    for arm, comparison in doc["candidate"].items():
        for key in stats:
            row = comparison["timings"][key]
            base = doc["candidate"]["accelerate"]["timings"][key]
            expected = 30 if key == "cold_ms" else 90
            low, high = row["ratio_95"]
            if (
                row["pairs"] != expected
                or not 0 <= row["faster"] <= expected
                or row["reference_mean"] <= 0
                or not 0 < low <= high
                or not isclose(
                    row["ratio"], row["trial_mean"] / row["reference_mean"], abs_tol=2e-6
                )
                or any(row["trial_" + s] != base["trial_" + s] for s in ("mean", "p95"))
                or any(
                    not isfinite(row[t + "_" + s]) or row[t + "_" + s] <= 0
                    for t in ("trial", "reference")
                    for s in ("mean", "p95")
                )
                or doc["per_arm"][arm]["cold"]["turns"] != 30
                or doc["per_arm"][arm]["warm"]["turns"] != 90
            ):
                raise ValueError("Inconsistent synthesis timing")
    panels = []
    for field, label in (("mean", "Mean"), ("p95", "95th percentile")):
        items = []
        for arm, title in SYNTH.items():
            variant = "trial" if arm == "candidate" else "reference"
            trial = doc["candidate"]["accelerate" if arm == "candidate" else arm]["timings"]
            items.append(
                entry(
                    arm,
                    title,
                    [trial[k][variant + "_" + field] for k in stats],
                    "90 warm · 30 cold",
                )
            )
        panels.append(
            panel(
                "fft_" + field,
                label,
                items,
                ["First audio ↓", "Complete ↓", "CPU ↓", "Cold first ↓"],
                "ms",
                "accelerate",
            )
        )
    return panels
