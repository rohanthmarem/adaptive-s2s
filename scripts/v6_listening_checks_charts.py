from math import isclose
from statistics import fmean

if __package__:
    from .v6_followup_charts import read, verify
    from .v6_perception_charts import entry, panel
    from .v6_wave_charts import ANCHOR, CHOSEN, SOURCES, matched, open_scores
else:
    from v6_followup_charts import read, verify
    from v6_perception_charts import entry, panel
    from v6_wave_charts import ANCHOR, CHOSEN, SOURCES, matched, open_scores

FILES = (
    "persian_plan",
    "persian_predictions",
    "persian_test",
    "calm_specialist_plan",
    "calm_specialist_test",
    "calm_history_plan",
    "calm_history_test",
    "wf_morgan_test",
    "wf_readout_test",
    "reply_lora_small_test",
    "reply_lora_small_predictions",
    "guidance_plan",
    "guidance_predictions",
    "guidance_test",
    "speech_centroids_plan",
    "speech_centroids_predictions",
    "speech_centroids_test",
)

CLASSES = ["anger", "fear", "happiness", "neutral", "sadness", "surprise"]
PERSIAN = {
    "mv_wide": "178M · five views",
    ANCHOR: SOURCES[ANCHOR],
    "mv_small": "10M · matched head",
    **{k: SOURCES[k] for k in ("raw", CHOSEN, "shallow", "late", "project", "isolated", "hybrid")},
    "foreign": "297M · other speaker",
    "empty": "297M · no history",
    "repeated_current": "297M · current repeated",
}
HISTORY = {"foreign", "empty", "repeated_current"}


def matched_recall(record, counts):
    matrix = record["confusion"]
    if len(matrix) != 6 or any(
        len(row) != 6 or sum(row) != n * 24 or any(type(x) is not int or x < 0 for x in row)
        for n, row in zip(counts, matrix, strict=True)
    ):
        raise ValueError("Expected all 24 predictions for each Persian clip")
    recall = [row[i] / sum(row) for i, row in enumerate(matrix)]
    hits = sum(row[i] for i, row in enumerate(matrix))
    if (
        len(record["recall"]) != 6
        or len(record["seed_uar"]) != 3
        or not all(isclose(x, y) for x, y in zip(record["recall"], recall, strict=True))
        or not isclose(record["uar"], fmean(recall))
        or not isclose(record["uar"], fmean(record["seed_uar"]))
        or not isclose(record["accuracy"], hits / (sum(counts) * 24))
    ):
        raise ValueError("Persian recall and confusion disagree")
    return recall


def persian_difference(primary, probe, comparison):
    delta = comparison["delta"]
    lo, hi = comparison["interval"]
    if not (-1 <= lo <= hi <= 1) or not isclose(primary["uar"] - probe["uar"], delta, abs_tol=1e-9):
        raise ValueError("Changed Persian speaker comparison")
    if len(comparison["seed"]) != 3 or not all(
        isclose(a - b, d, abs_tol=1e-8)
        for a, b, d in zip(primary["seed_uar"], probe["seed_uar"], comparison["seed"], strict=True)
    ):
        raise ValueError("Changed Persian seed comparison")
    return f"297M − row · UAR {100 * delta:+.2f} pp · 95% CI [{100 * lo:+.2f}, {100 * hi:+.2f}]"


def persian(root):
    record = read(root, "persian_test")
    verify(root, "persian_plan", record["plan"])
    verify(root, "persian_predictions", record["predictions"])
    if (
        record["order"] != CLASSES
        or record["full_indices"] != [0, 2, 3, 4, 5, 7]
        or record["counts"] != [1058, 38, 201, 1027, 449, 225]
        or [
            record[k]
            for k in (
                "clips",
                "speakers",
                "duplicates_dropped",
                "previous_overlap",
                "bootstrap_speakers",
            )
        ]
        != [2998, 87, 2, 2998, 10000]
        or record["external_paper"] != read(root, "persian_plan")["score"]["paper"]
        or record["main"] != CHOSEN
        or record["reference"] != "mv_wide"
    ):
        raise ValueError("Wrong ShEMO comparison population")
    rows, per_class = [], []
    primary = record["models"][CHOSEN]["self"]
    for key, label in PERSIAN.items():
        values = record["models"][CHOSEN][key] if key in HISTORY else record["models"][key]["self"]
        detail = (
            persian_difference(primary, values, record["contrasts"][key]) if key != CHOSEN else ""
        )
        per_class.append(entry(key, label, matched_recall(values, record["counts"])))
        rows.append(
            entry(key, label, [values[k] for k in ("uar", "accuracy", "wf1", "open")], detail)
        )
    return [
        panel(
            "shemo_frozen",
            "Persian transfer",
            rows,
            ["Mean recall", "Accuracy", "Weighted F1", "Eight-label accuracy"],
            reference="mv_wide",
        ),
        panel(
            "shemo_recall",
            "Recall by delivery",
            per_class,
            [x.title() for x in CLASSES],
            reference="mv_wide",
        ),
    ]


def calm_values(record, key):
    observation = record["morgan"]["eight"][key]
    recall = open_scores(observation)
    neutral = record["listener"]["neutral"][key]
    targets = [neutral[k] for k in ("cremad", "ravdess", "italian")]
    if (
        [r["clips"] for r in targets] != [544, 28, 231]
        or not isclose(record["morgan"]["scores"][key]["open"], observation["mean"])
        or any(not 0 <= r["recall"] <= 1 for r in targets)
    ):
        raise ValueError("Changed calm or neutral population")
    return [
        recall[-1],
        observation["mean"],
        fmean(x["recall"] for x in targets),
        neutral["italian"]["recall"],
    ]


def calm(root):
    rows = []
    original = read(root, "wf_morgan_test")
    listener = read(root, "wf_readout_test")
    for name, primary, names in [
        (
            "calm_specialist",
            "anchor",
            {
                CHOSEN: SOURCES[CHOSEN],
                ANCHOR: SOURCES[ANCHOR],
                "anchor": "Calm specialist",
                "family": "Neutral + calm",
                "balanced": "Balanced",
            },
        ),
        (
            "calm_history",
            "excess",
            {
                "excess": "Speaker history",
                "foreign": "Other history",
                "constant": "Fixed score",
                "reverse": "Reversed",
            },
        ),
    ]:
        record = read(root, name + "_test")
        verify(root, name + "_plan", record["plan"])
        if (
            record["primary"] != primary
            or record["morgan"]["actors"] != 6
            or record["morgan"]["clips"] != 1800
            or (
                record["morgan"]["eight"][CHOSEN] != original["all_eight"][CHOSEN]["self"]
                or record["listener"]["scores"][CHOSEN]["equal_domain"]
                != listener["single"]["scores"][CHOSEN + ".self"]["equal_domain"]
            )
        ):
            raise ValueError("Unmatched calm baseline")
        control = calm_values(record, CHOSEN)
        score = calm_values(record, primary)
        if not isclose(record["gate"]["calm"], score[0] - control[0]) or not isclose(
            record["gate"]["neutral"], score[2] - control[2]
        ):
            raise ValueError("Changed neutral trade-off")
        rows.extend(entry(k, title, calm_values(record, k)) for k, title in names.items())
    return panel(
        "calm_neutral",
        "Calm and neutral recall",
        rows,
        ["Calm", "Morgan accuracy", "Neutral · mean", "Neutral · Italian"],
        reference=CHOSEN,
    )


def paired_counts(result, primary, prior):
    if result["arms"]["legacy"]["unique"]["clips"] != 110:
        raise ValueError("Wrong number of response clips")
    for part, total in (("primary", 71), ("expressive", 44)):
        arm = result["arms"][primary][part]
        old = result["arms"]["legacy"][part]
        if old["pairs"] != total or arm["pairs"] != total:
            raise ValueError("Wrong reply population")
        for metric in ("both", "free"):
            effect = result["effects"]["legacy"][part][metric]
            change = arm[metric] - old[metric]
            if prior[part][metric] != old[metric] or (
                not isclose(change / total, effect["delta"], abs_tol=1e-9)
                or effect["wins"] - effect["losses"] != change
                or effect["wins"] + effect["losses"] > total
            ):
                raise ValueError("Changed paired outcome")


def responses(root, study, key, title, arms):
    result = read(root, study + "_test")
    verify(root, study + "_predictions", result["lock"])
    verify(root, study + "_plan", result["design"])
    verify(root, "reply_lora_small_test", result["reference"])
    previous = read(root, "reply_lora_small_test")
    verify(root, "reply_lora_small_predictions", previous["lock"])
    paired_counts(result, "wf_gated", previous["arms"]["paired"])
    if study == "speech_centroids" and result["recognition"]["oracle"] != {
        "cells": 15,
        "correct": 110,
    }:
        raise ValueError("Incomplete template grid")
    old = result["versus_legacy"]["historical_small"]
    if old["clips"] != 110 or old["identical_text"] != 110 or old["identical_tokens"] != 110:
        raise ValueError("Earlier replies did not reproduce")
    rows = [matched(result["arms"], "legacy", "10M · original", "small")]
    for k, label in arms.items():
        row = matched(result["arms"], k, label)
        difference = result["versus_legacy"][k]
        same = difference["identical_text"]
        if type(same) is not int or not 0 <= same <= 110 or difference["clips"] != 110:
            raise ValueError("Wrong number of reply changes")
        row["detail"] += f" · Δ text {110 - same}/110"
        rows.append(row)
    return panel(key, title, rows, ["Both ranked", "Both generated · chrF"], reference="small")


def panels(root):
    if not (root / "persian_test.json").exists():
        return []
    guidance = responses(
        root,
        "guidance",
        "reply_guidance",
        "Contrastive decoding",
        {
            "wf_gated": "297M",
            "mv_wide": "178M",
            "guided_medium232": "10M",
            "direction": "Steering only",
            "permuted": "Shuffled",
            "exchanged": "Exchanged",
            "clock": "Clock",
            "silent": "Silence",
            "text": "Transcript only",
        },
    )
    templates = responses(
        root,
        "speech_centroids",
        "reply_centroids",
        "Eight acoustic tokens",
        {
            "wf_gated": "297M",
            "mv_wide": "178M",
            "guided_medium232": "10M",
            "wf_raw": "Before adaptation",
            "permuted": "Shuffled",
            "uniform": "Equal mix",
            "text": "Transcript only",
            "soft": "Posterior mix",
            "clocked": "Original timing",
            "time_reversed": "Reversed",
            "energy_only": "Energy and quality",
            "flattened": "Time average",
            "oracle": "Oracle · actual label",
        },
    )
    return [*persian(root), calm(root), guidance, templates]
