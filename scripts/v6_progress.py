import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

if __package__:
    from .v6_adaptation_charts import adapted, deployed, growth
    from .v6_adaptation_charts import depth as depth_charts
    from .v6_conversation_charts import SUITES as conversation_suites
    from .v6_conversation_charts import panels as conversation_charts
    from .v6_decision_charts import SUITES as decision_suites
    from .v6_decision_charts import panels as decision_charts
    from .v6_delivery_charts import SUITES as delivery_suites
    from .v6_delivery_charts import panels as delivery_charts
    from .v6_listener_trials import SUITES as trial_suites
    from .v6_listener_trials import panels as trial_charts
    from .v6_field_charts import SUITES as field_suites
    from .v6_field_charts import panels as field_charts
    from .v6_d51_charts import SUITES as staging_suites
    from .v6_d51_charts import panels as staging_charts
    from .v6_d53_charts import SUITES as advance_suites
    from .v6_d53_charts import panels as advance_charts
    from .v6_dialogue_evidence import panels as dialogue_charts
    from .v6_evidence_charts import panels as evidence_charts
    from .v6_followup_charts import panels as followups
    from .v6_language_charts import (
        apple_decode,
        intonation,
        italian_probes,
        translations,
    )
    from .v6_listening_charts import panels as listening_charts
    from .v6_listening_checks_charts import panels as listening_checks_charts
    from .v6_new_benchmarks import fourier, humdial
    from .v6_paper_pairs import contrasts
    from .v6_path_charts import bias, binding, playback
    from .v6_perception_charts import italian_panels, ratings_panels
    from .v6_persian_charts import panels as persian_charts
    from .v6_prosem_charts import korean
    from .v6_reasoning_progress import SUITES as reasoning_suites
    from .v6_reasoning_progress import panels as reasoning_charts
    from .v6_replay_charts import call_panels, packet_panels, pilot_panels
    from .v6_reply_charts import english, masked
    from .v6_response_transfer_charts import panels as response_transfer_charts
    from .v6_scaling_charts import panels as scaling_charts
    from .v6_strategy_charts import panels as strategy_charts
    from .v6_transfer_charts import charts as transfer_charts
    from .v6_wave_charts import panels as wave_charts
    from .v6_width_charts import charts as width_charts
else:
    from v6_adaptation_charts import adapted, deployed, growth
    from v6_adaptation_charts import depth as depth_charts
    from v6_conversation_charts import SUITES as conversation_suites
    from v6_conversation_charts import panels as conversation_charts
    from v6_decision_charts import SUITES as decision_suites
    from v6_decision_charts import panels as decision_charts
    from v6_delivery_charts import SUITES as delivery_suites
    from v6_delivery_charts import panels as delivery_charts
    from v6_listener_trials import SUITES as trial_suites
    from v6_listener_trials import panels as trial_charts
    from v6_field_charts import SUITES as field_suites
    from v6_field_charts import panels as field_charts
    from v6_d51_charts import SUITES as staging_suites
    from v6_d51_charts import panels as staging_charts
    from v6_d53_charts import SUITES as advance_suites
    from v6_d53_charts import panels as advance_charts
    from v6_dialogue_evidence import panels as dialogue_charts
    from v6_evidence_charts import panels as evidence_charts
    from v6_followup_charts import panels as followups
    from v6_language_charts import (
        apple_decode,
        intonation,
        italian_probes,
        translations,
    )
    from v6_listening_charts import panels as listening_charts
    from v6_listening_checks_charts import panels as listening_checks_charts
    from v6_new_benchmarks import fourier, humdial
    from v6_paper_pairs import contrasts
    from v6_path_charts import bias, binding, playback
    from v6_perception_charts import italian_panels, ratings_panels
    from v6_persian_charts import panels as persian_charts
    from v6_prosem_charts import korean
    from v6_reasoning_progress import SUITES as reasoning_suites
    from v6_reasoning_progress import panels as reasoning_charts
    from v6_replay_charts import call_panels, packet_panels, pilot_panels
    from v6_reply_charts import english, masked
    from v6_response_transfer_charts import panels as response_transfer_charts
    from v6_scaling_charts import panels as scaling_charts
    from v6_strategy_charts import panels as strategy_charts
    from v6_transfer_charts import charts as transfer_charts
    from v6_wave_charts import panels as wave_charts
    from v6_width_charts import charts as width_charts

ROOT = Path("experiments/encoder_v6")
PAPER_METRICS = ["WA", "UA", "WF1"]
LABELS = {
    "published": "Ma et al. · Table 3",
    "emotion2vec_base": "emotion2vec · local",
    "emotion2vec": "emotion2vec · local",
    "crema_source_crema_source_17": "CREMA-D only",
    "smart": "Smart Turn v3.2",
    "raw": "Acoustic features",
    "v5_linear": "v5 · linear",
    "v5_raw": "v5 · original",
    "v5": "v5",
}


def read(name):
    return json.loads((ROOT / f"{name}.json").read_text())


def row(name, values, intervals=None, detail="", label=None, *, signed=False):
    low = -1 if signed else 0
    intervals = intervals or [None] * len(values)
    if len(intervals) != len(values) or any(x is not None and not low <= x <= 1 for x in values):
        raise ValueError(f"Invalid chart data for {name}")
    if any(pair and not (low <= pair[0] <= pair[1] <= 1) for pair in intervals):
        raise ValueError(f"Invalid interval in {name}")
    return {"id": name, "label": label or LABELS.get(name, name.removesuffix("_pretrained")),
            "control": name in LABELS, "values": values, "intervals": intervals, "detail": detail}


def merge(values, key, result):
    if values.setdefault(key, result) != result:
        raise ValueError(f"Different scores for {key} in the same split")


def paper_section(report, split):
    models = report[split]["models"]
    controls = []
    if split == "clip":
        published = report["paper"]["RAVDESS_speech"]
        controls.append(row("published", [published[k] for k in PAPER_METRICS], detail="ACL 2024"))
    rows = []
    for name, rec in sorted(models.items(), key=lambda pair: (-pair[1].get("hours", 0), pair[0])):
        label = LABELS.get(name)
        detail = name
        if "hours" in rec:
            kind = "units" if rec["codes"] else "continuous"
            if rec["config"]["width"] == 256:
                kind = ("units" if rec["codes"] else "cont.") + f' · {rec["lag"] * 80} ms'
            elif rec["hours"] < 10:
                kind += " · 9 layers"
            label = f'{rec["hours"]:.1f} h · {kind}'
            detail = f'{name.removesuffix("_pretrained")} · {rec["config"]["layers"]} layers · {80 * rec["lag"]} ms target delay'
        entry = row(name, [rec[k] for k in PAPER_METRICS], [rec["wa_ci95"], None, None], detail, label)
        entry["paired"] = [rec["delta_reference_ci95"], None, None]
        (controls if name in LABELS else rows).append(entry)
    controls.sort(key=lambda r: {"published": 0, "emotion2vec_base": 1}.get(r["id"], 2))
    counts = Counter(r["label"] for r in rows)
    for entry in rows:
        if counts[entry["label"]] > 1:
            entry["label"] += f' · {entry["id"].removesuffix("_pretrained")}'
    return {"id": split, "label": "Random clips" if split == "clip" else "Unseen actors",
            "metrics": ["Accuracy", "Macro recall", "Weighted F1"], "rows": controls + rows}


def repeat_section(original, repeats):
    protocol = read("repeat_protocol")
    seeds = {str(i) for i in [protocol["first_observed"], *protocol["additional_fold_seeds"]]}
    models = repeats["clip"]["models"]
    for mode in ("clip", "speaker"):
        ref, actual = original[mode], repeats[mode]
        if (actual["clip_hash"] != ref["data"] or actual["head"] != ref["head"]
                or actual["models"].keys() != models.keys() or actual["clips"] != 1440 or actual["actors"] != 24):
            raise ValueError("Different paper evaluation")
        for key, data in actual["models"].items():
            if data["fingerprint"] != ref["models"][key]["fingerprint"] or data["by_fold_seed"].keys() != seeds:
                raise ValueError("Different paper encoder or incomplete repeats")
    rows = []
    for key in models:
        trials = [repeats[mode]["models"][key][subset] for subset in ("all", "additional")
                  for mode in ("clip", "speaker")]
        scores = row(key, [t["WA"] for t in trials], [t["wa_ci95"] for t in trials])
        scores["paired"] = [t["delta_reference_ci95"] for t in trials]
        rows.append(scores)
    return {"id": "repeat", "label": "Repeatability", "rows": rows,
            "metrics": ["Clips · 5", "Actors · 5", "New folds · clips", "New folds · actors"]}


def scale_section(report):
    parents = contrasts(read("scale_followup"), read("distill_protocol"), read("depth_ssl_protocol"))
    pairs = report["clip"]["matched"]
    if not pairs or pairs.keys() != report["speaker"]["matched"].keys():
        raise ValueError("Missing paired estimates")
    rows = []
    expected = {key for key, (child, _) in parents.items() if child in report["clip"]["models"]}
    if pairs.keys() != expected:
        raise ValueError("Missing matched comparison")
    for key in pairs:
        child, reference = parents[key]
        values = []
        intervals = []
        for subset in ("all", "additional"):
            for mode in ("clip", "speaker"):
                models = report[mode]["models"]
                pair = report[mode]["matched"][key]
                effect = pair[subset]
                delta = models[child][subset]["WA"] - models[reference][subset]["WA"]
                if pair["reference"] != reference or not math.isclose(
                        effect["delta_reference_wa"], delta, abs_tol=1e-12):
                    raise ValueError("Unexpected baseline or change in accuracy")
                values.append(effect["delta_reference_wa"])
                intervals.append(effect["delta_reference_ci95"])
        label = f'{child.removesuffix("_pretrained")} − {reference.removesuffix("_pretrained")}'
        rows.append(row(key, values, intervals, label=label, signed=True))
    return {"id": "scale", "label": "Matched gains", "unit": "pp", "rows": rows,
            "metrics": ["Clips · 5", "Actors · 5", "New folds · clips", "New folds · actors"]}



PAIR_FILTERS = ("primary", "duration", "dialogue", "no_overlap", "omit_top_two")
PAIR_LABELS = ("All", "Similar length", "Same call", "No overlap", "Omit top two")


def pair_metrics(arms, reference):
    counts = [arms[reference][k]["pairs"] for k in PAIR_FILTERS]
    for arm in arms.values():
        if [arm[k]["pairs"] for k in PAIR_FILTERS] != counts or min(counts) < 1:
            raise ValueError("Mismatched HCRC pairs")
    return [f"{name} · {n}" for name, n in zip(PAIR_LABELS, counts, strict=True)]


def listener_emphasis(report):
    labels = {"shape": "Word shape", "duration": "Add timing", "raw": "Raw acoustics", "v5": "v5",
              "alpha157": "v6 · int8", "unit232": "v6 · 9 layers", "scale232": "v6 · 12 layers",
              "chosen": "Selected v6", "frozen_gate": "Fixed cue head"}
    design = read("libri_protocol")
    scores = report["results"]
    required = set(design["features"]) | {"frozen_gate"}
    if (report["primary"] != design["primary"] or set(scores) not in (required, required - {"chosen"})
            or set(report["cues"]["decisions"]) != set(design["gates"])):
        raise ValueError("Unmatched reader experiment")
    rows, picks, alerts = [], [], []
    v5 = scores["v5"]["paired_v5"]["mean"]
    for name, label in labels.items():
        if name not in scores:
            continue
        data = scores[name]
        paired = data["paired_v5"]
        held, swapped, shared = data["held"], data["swap"], data["authors"]
        if (paired["readers"] != design["speaker_ids"] or shared["turns"] != design["splits"]["test"]
                or not math.isclose(paired["mean"] - v5, paired["delta"], abs_tol=1e-10)
                or any(v["turns"] != design["utterances"] or v["words"] != design["words"]
                       or v["has_vote"] != scores["v5"]["held"]["has_vote"] for v in (held, swapped))):
            raise ValueError("Inconsistent reader samples")
        values = [paired["mean"], held["pearson"], held["within_pearson"], held["four_plus_pearson"],
                  swapped["pearson"], shared["pearson"]]
        detail = f'{paired["wins"]}/{paired["readers"]} readers above v5'
        item = row(name, values, [paired["ci95"], None, None, None, None, None], detail, label, signed=True)
        item["paired"] = [paired["delta95"], None, None, None, None, None]
        rows.append(item)
        picks.append(row(name, [held["top1_hit"], swapped["top1_hit"], held["top1_mass"], held["chance_mass"]],
                         detail=f'{held["has_vote"]} readings with votes', label=label))
    for name in design["gates"]:
        result = report["cues"]["decisions"][name]
        n = result["calls"]
        if not math.isclose(result["rate"], n / design["utterances"]):
            raise ValueError("Unexpected alert rate")
        alerts.append(row(name, [result["rate"], result["among_strongest"], result["mean_vote"],
                                 result["no_vote"] / n if n else None, result["agreement"]],
                          detail=f'{n:,} calls · {result["no_vote"]:,} received no votes', label=name.capitalize()))
    return [
        {"id": "libri", "label": "Emphasis", "rows": rows, "unit": "correlation", "baseline": "v5",
         "metrics": ["Reader mean", "All words", "Within turn", "4+ listeners", "Rotated", "Shared readers"]},
        {"id": "libri_top", "label": "Top word", "rows": picks, "baseline": "v5",
         "metrics": ["Top word", "Rotated", "Mean vote", "Random vote"]},
        {"id": "libri_gate", "label": "Live rules", "rows": alerts,
         "metrics": ["Coverage", "Top word", "Mean vote", "No votes", "Hits per turn"]},
    ]


def coraa_sections(report):
    design = ROOT / "coraa_protocol.json"
    splits = [report[key] for key in ("primary", "matched")]
    if (report["protocol"] != hashlib.sha256(design.read_bytes()).hexdigest()
            or (report["clips"], report["positive"], report["groups"]) != (308, 60, 82)
            or report["recordings_reused_by_official_split"] != 81
            or [(r["groups"], r["pairs"]) for r in splits] != [(39, 251), (29, 63)]):
        raise ValueError("Unexpected recording split")
    raw, deltas = [], []
    metrics = ["All pairs", "Similar duration"]
    for name in read("coraa_protocol")["models"]:
        values = [r["mean"][name] for r in splits]
        overall = report["pooled"][name]
        raw.append(row(name, values + [overall["auc"], overall["ap"]]))
        if name == "v5":
            continue
        paired = [r["vs_v5"][name] for r in splits]
        changes = [p["delta"] for p in paired]
        if any(not math.isclose(d, v - r["mean"]["v5"], abs_tol=1e-12)
               for d, v, r in zip(changes, values, splits, strict=True)):
            raise ValueError("Comparison is not paired with v5")
        deltas.append(row(name, changes, [p["ci95"] for p in paired], signed=True))
    return [
        {"id": "coraa", "label": "Portuguese", "rows": raw, "unit": "percent",
         "metrics": metrics + ["Pooled AUC", "Pooled AP"]},
        {"id": "coraa_delta", "label": "Gains over v5", "rows": deltas, "unit": "pp", "metrics": metrics},
    ]


EMPHASIS_LABELS = {
    "listeners": "Listener ratings", "timing": "Timing + word shape", "blend": "50/50 blend",
    "expresso": "Acted emphasis", "duration": "Duration", "rotated": "Rotated scores",
    "within_utterance_rotated_listeners": "Rotated scores", "prevalence": "Constant",
}


def calibration_sections(calibration, replay):
    transfer = replay["transfer"]
    if (replay["design"] != calibration["design"]
            or replay["calibration"] != hashlib.sha256((ROOT / "listener_calibration.json").read_bytes()).hexdigest()
            or (transfer["n"], transfer["groups"], replay["matched"]) != (13, 7, 13)
            or transfer["models"]["timing"]["delta"] != 0):
        raise ValueError("Mismatched timing benchmark")
    tables, timing = [], []
    for name in ("conservative", "expanded"):
        data = calibration["calibration"]["outer"][name]
        n, active = data["turns"], data["fired"]
        if n != 3626 or active / n != data["coverage"] or data["correct"] / active != data["top"]:
            raise ValueError("Inconsistent alert count")
        tables.append(row(name, [active / n, data["top"], data["no_vote"] / active, data["correct"] / n],
                          label=name.title(), detail=f'{data["correct"]}/{active} alerts · {n:,} clips'))
    for name, data in transfer["models"].items():
        if name != "timing":
            timing.append(row(name, [data["delta"]], [data["delta_ci95"]], signed=True,
                              label=EMPHASIS_LABELS[name], detail=f'{data["wins"]}/13 wins · {data["macro"]:.1%} AP'))
    return [
        {"id": "listener_cal", "label": "Alert calibration", "rows": tables, "unit": "percent",
         "metrics": ["Alert rate", "Hit per alert", "No vote per alert", "Hits per clip"]},
        {"id": "timing_ivie", "label": "Timing control", "rows": timing, "unit": "pp",
         "metrics": ["AP vs timing + shape"]},
    ]


def french_events(doc):
    design = ROOT / "disfluency_protocol.json"
    result = doc["primary"]
    if (
        doc["design"] != hashlib.sha256(design.read_bytes()).hexdigest()
        or doc["training_in_french"]
        or doc["recordings"] != 21
        or [result[k] for k in ("n", "h", "pairs", "close")] != [11911, 1492, 781, 328]
    ):
        raise ValueError("Incomplete or changed Rhapsodie sample")
    names = {
        "v5": "v5", "unit232": "10M", "scale232": "18M", "guided232": "Guided 10M",
        "guided_medium232": "Guided + affect", "duration": "Duration only", "unit232_rotated": "Shifted 10M",
    }
    def panel(tag, title, fields, metrics):
        rows = []
        for name, label in names.items():
            scores = []
            for field in fields:
                table = result[field]["arms"]
                measure = table[name]
                for key in ("v5", "duration"):
                    delta = measure["score"] - table[key]["score"]
                    if not math.isclose(delta, measure["vs_" + key]["mean"], abs_tol=1e-10):
                        raise ValueError("Incorrect paired change")
                scores.append(measure["score"])
            rows.append(row(name, scores, label=label, detail=label))
        return {"id": tag, "label": title, "unit": "percent", "metrics": metrics, "rows": rows, "baseline": "v5"}

    return [
        panel("french_h", "French disfluency", ["all", "exclude_euh"], ["All words", "Without euh"]),
        panel("french_pairs", "Same word", ["matched", "within_25"], ["All pairs", "Close duration"]),
    ]


def french_word_probe(doc):
    design = ROOT / "word_disfluency_protocol.json"
    if doc["protocol"] != hashlib.sha256(design.read_bytes()).hexdigest() or doc["train"]["recordings"] != 36:
        raise ValueError("Unexpected French training partition")
    if [doc["eval"][k] for k in ("n", "h", "not_euh", "h_not_euh")] != [11911,1492,11434,1033]:
        raise ValueError("Changed Rhapsodie labels")
    audio = "guided_medium232"
    combined = "text_timing_plus_" + audio
    names = {
        "timing": "Timing",
        "timing_plus_raw": "Timing + raw",
        "timing_plus_v5": "Timing + v5",
        "timing_plus_" + audio: "Timing + 10M",
        "text_timing": "Text + timing",
        "text_timing_plus_v5": "Both + v5",
        combined: "Both + 10M",
    }
    display = []
    for arm, label in names.items():
        values = []
        for field in ("all", "exclude_euh"):
            table = doc["by_recording_vs_timing"][field]
            current = table[arm]
            if current["recordings"] != 21:
                raise ValueError("Missing dialogue")
            if arm == combined:
                for ref, pair in doc["controls"][field][arm].items():
                    if not math.isclose(pair["delta"], current["mean"] - table[ref]["mean"], abs_tol=1e-9):
                        raise ValueError("Mismatched lexical comparison")
            values.append(current["mean"])
        counts = doc["threshold"][arm]
        if not 0 <= counts["correct"] <= counts["alerts"] <= doc["eval"]["n"]:
            raise ValueError("Invalid threshold counts")
        detail = f'{label} · {counts["correct"]}/{counts["alerts"]} @ 0.70' if counts["alerts"] else label
        display.append(row(arm, values, label=label, detail=detail))
    return {"id":"rhap_words", "label":"Word disfluency", "unit":"percent", "rows":display,
            "baseline":"text_timing", "metrics":["Mean AP", "AP without euh"]}


def secondary_pitch(doc):
    path = ROOT.parent / "synthesis" / "focus_waveform_protocol.json"
    if (doc["protocol"] != hashlib.sha256(path.read_bytes()).hexdigest() or not doc["opened_panel"]
            or not doc["secondary"] or doc["human_judgments"] or doc["calls"] != 432):
        raise ValueError("Expected the secondary timing audit")
    rows = []
    for name, label in (("native", "Native pitch"), ("level", "Gain only"), ("sham", "No change"), ("prior", "Older pitch edit")):
        stats = [doc["results"][name][k] for k in ("both", "all_three_windows")]
        for item in stats:
            if item["n"] != 48 or item["sentences"] != 24 or abs(item["rate"] - item["count"] / 48) > .0001:
                raise ValueError("Mismatched emphasis panel")
        if stats[1]["count"] > stats[0]["count"]:
            raise ValueError("Impossible shift result")
        rows.append(row(name, [k["count"] / 48 for k in stats], [k["ci95"] for k in stats],
                        label=label, detail=f"{stats[0]['count']} of 48 pairs"))
    return {"id":"pitchcheck", "label":"Pitch location", "rows":rows,
            "metrics":["Neutral clock", "Also ±25 ms"], "unit":"percent"}


def french_prominence(report):
    spec = read("rhapsodie_protocol")
    design = ROOT / "rhapsodie_protocol.json"
    if report["design"] != hashlib.sha256(design.read_bytes()).hexdigest():
        raise ValueError("Rhapsodie protocol mismatch")
    groups = {**spec["metadata"]["expected"], "all": 57}
    tables = []
    for domain, count in groups.items():
        result = report["results"][domain]
        rows = result["metrics"]["strong"]
        if result["recordings"] != count or rows["recordings"] != count:
            raise ValueError("Missing Rhapsodie recording")
        tables.append(rows["vs_timing"])
    metrics = ["Dialogue", "Planned", "Semi-spontaneous", "Monologue", "All"]
    rows = []
    for name in ("listeners", "timing", "duration", "expresso", "blend", "rotated", "prevalence"):
        results = [table[name] for table in tables]
        for data, table in zip(results, tables, strict=True):
            if not math.isclose(data["ap"] - table["timing"]["ap"], data["delta"], abs_tol=1e-12):
                raise ValueError("Mismatched timing control")
        wins = results[0]["wins"]
        rows.append(row(name, [r["ap"] for r in results], label=EMPHASIS_LABELS[name],
                        detail=f"{wins}/21 dialogue wins vs timing" if name != "timing" else "11 variables"))
    return {"id": "rhap", "label": "French transfer", "rows": rows, "unit": "percent", "metrics": metrics}


def trained_emphasis(report, evaluation):
    lock = ROOT / "listener_focus_protocol.json"
    source = ROOT / "listener_focus.json"
    if (report["protocol"] != hashlib.sha256(lock.read_bytes()).hexdigest()
            or evaluation["heads"] != hashlib.sha256(source.read_bytes()).hexdigest()
            or evaluation["design"] != report["protocol"] or report["words"] != 69809
            or report["readers"] != 17 or report["turns"] != 3626):
        raise ValueError("Different listener cohort or projection")
    labels = {
        "expresso": "Acted emphasis", "listeners": "Listener ratings", "blend": "50/50 blend",
        "within_utterance_rotated_listeners": "Rotated scores",
    }
    study, budget, test = [], [], []
    volumes = json.loads(lock.read_bytes())["diagnostic"]["budgets"]
    for name, title in labels.items():
        result = report["reader_loo"][name]
        pair = result["reader_delta"]
        coverage = result["unchanged_cut"]
        if pair["readers"] != 17 or coverage["rate"] != coverage["calls"] / 3626:
            raise ValueError("Missing held readers or alerts")
        study.append(row(name, [result["held"]["top1_hit"], result["held"]["top1_mass"], coverage["rate"]],
                         label=title, detail=f'{coverage["calls"]}/3,626 alerts at the original threshold'))
        fixed = [result["equal_calls"][str(k)] for k in volumes]
        if [x["calls"] for x in fixed] != volumes:
            raise ValueError("Incorrect retrospective volume")
        budget.append(row(name, [x["among_strongest"] for x in fixed], label=title,
                          detail=" · ".join(f'{x["no_vote"]}/{x["calls"]} unvoted' for x in fixed)))
    transfer = evaluation["transfer"]
    if (transfer["groups"] != 7 or transfer["n"] != 13 or len(transfer["per_recording"]) != 13
            or set(transfer["per_recording"]) != set(evaluation["coverage"])):
        raise ValueError("Incomplete conversation comparison")
    aligned = sum(part["aligned"] for part in evaluation["coverage"].values())
    total = sum(part["marks"] for part in evaluation["coverage"].values())
    scope = f"{aligned} of {total} marks aligned"
    for name, title in {**labels, "duration": "Duration", "prevalence": "Constant"}.items():
        entry = transfer["models"][name]
        detail = f'{entry["wins"]}/13 above the original predictor · {scope}'
        if name == "expresso":
            detail = f"Original predictor · {scope}"
        table = row(name, [entry["macro"]], detail=detail, label=title)
        table["paired"] = [entry["delta_ci95"]]
        test.append(table)
    return [
        {"id": "listener_head", "label": "Rated words", "rows": study, "baseline": "expresso",
         "metrics": ["Top word", "Mean vote", "Original threshold coverage"]},
        {"id": "listener_budget", "label": "Equal coverage", "rows": budget, "baseline": "expresso",
         "metrics": [f"{n} clips" for n in volumes]},
        {"id": "listener_transfer", "label": "Conversation", "rows": test, "baseline": "expresso",
         "metrics": ["Average precision"]},
    ]


def turn_sections(report):
    protocol = ROOT / "turn_text_protocol.json"
    if (report["phase"] != "development" or report["rows"] != 5401 or report["instructions"] != 484
            or report["sources"]["design"] != hashlib.sha256(protocol.read_bytes()).hexdigest()):
        raise ValueError("Changed HCRC development design")
    labels = {
        "existing_filter_qwen": "Qwen · earlier gate", "query_filter_qwen": "Qwen · new gate",
        "new_filter_permuted": "Qwen · swapped audio",
        "original": "Prior classifier", "speech": "v6 + text", "raw": "Acoustics + text", "text": "Text only",
        "permute_speech_exact": "v6 · audio swapped", "permute_prior": "v6 · history swapped",
    }
    pair_rows, scope_rows = [], []
    for key, label in labels.items():
        arm = report["arms"][key]
        tally = arm["all"]
        both = arm["pairs"]["primary"]
        if (both["n"] != 98 or not 0 <= both["both_right"] <= both["both_covered"] <= 98
                or both["both_covered"] + both["either_abstained"] != 98):
            raise ValueError("Different matched pairs")
        if tally["n"] != 5401 or tally["instruction_to_request"] != tally["instruction_errors"] / 484:
            raise ValueError("Changed instruction denominator")
        pair_rows.append(row(key, [both[f] / 98 for f in ("both_right", "both_covered", "both_wrong")],
                             detail=f'{both["both_right"]}/98 correct · {both["either_abstained"]} with abstentions',
                             label=label))
        rates = ["request_precision", "request_recall", "instruction_to_request", "other_to_request", "other_to_ack"]
        detail = f'{tally["instruction_errors"]}/484 instructions misread · {tally["request_hits"]} correct requests'
        scope_rows.append(row(key, [tally[f] for f in rates], detail=detail, label=label))
    return [
        {"id": "turn_actions", "rows": pair_rows, "label": "Confirmation", "baseline": "existing_filter_qwen",
         "metrics": ["Both right", "Both answered", "Both wrong ↓"]},
        {"id": "turn_scope", "rows": scope_rows, "label": "Request filter", "baseline": "existing_filter_qwen",
         "metrics": ["Precision", "Recall", "Instructions → request ↓", "Other → request ↓", "Other → ack ↓"]},
    ]


def synthesis_section(report):
    rows = []
    labels = {"prior": "Prior control", "level": "Volume only", "native": "Native emphasis", "sham": "Sham"}
    for key, label in labels.items():
        entry = report["results"][key]
        counts = Counter(entry["v6"]["counts"])
        rates = [entry["v6"]["strict_rate"], entry["v6_both"]["both"], entry["pitch"]["both"]]
        if (report["listeners"] or sum(counts.values()) != 48 or rates[0]["rate"] != counts["win"] / 48
                or any(r["sentences"] != 24 or r["n"] != 48 for r in rates)):
            raise ValueError("Unexpected speech detector counts")
        detail = f'{counts["win"]}/48 wins · {counts["tie"]} tied · {counts["missing"]} missing'
        rows.append(row(key, [r["rate"] for r in rates], [r["ci95"] for r in rates], detail=detail, label=label))
    return {"id": "native_emphasis", "rows": rows, "label": "Voice emphasis", "baseline": "level",
            "metrics": ["Detector win", "Both words", "Both pitch changes"]}


def dialogue_sections(report):
    spec = read("dialogue_protocol")
    source = ROOT / "dialogue_protocol.json"
    labels = {
        "text": "Text only", "full/scope/audio": "Earlier filter", "frozen/audio": "Frozen bridge",
        "joint_1/audio": "Epoch 1", "joint_2/audio": "Epoch 2", "joint_2/permuted": "Swapped audio",
        "joint_2/zero": "Zero audio", "joint_2/no_prior": "No context",
    }
    if (report["stage"] != "development" or report["primary"] != spec["primary"]
            or report["protocol"] != hashlib.sha256(source.read_bytes()).hexdigest()
            or set(report["comparisons"]) != set(spec["comparators"])):
        raise ValueError("Different HCRC dialogue comparison")
    arms = report["arms"] | {"full/scope/audio": report["scope"]}
    rates = ("request_precision", "request_recall", "instruction_to_request", "other_to_request", "other_to_ack")
    pair_rows, risk_rows = [], []
    for key, label in labels.items():
        arm = arms[key]
        all_turns, pairs = arm["all"], arm["strict"]["primary"]
        both, covered = pairs["both_right"], pairs["both_covered"]
        if (all_turns["n"] != 5401 or pairs["n"] != 98 or not 0 <= both <= covered <= 98
                or not math.isclose(pairs["strict_rate"], both / 98, abs_tol=1e-5)):
            raise ValueError("Unexpected development samples or inconsistent abstentions")
        detail = f"{both}/98 · {covered} pairs answered"
        pair_rows.append(row(key, [both / 98, pairs["rank"], covered / 98], detail=detail, label=label))
        risk_rows.append(row(key, [all_turns[field] for field in rates], label=label,
                             detail=f'{all_turns["request_calls"]} confirmation requests across 5,401 turns'))
    return [
        {"id": "open_pair", "label": "Three choices", "rows": pair_rows,
         "metrics": ["Both right", "Ranking", "Both answered"]},
        {"id": "open_risk", "label": "False alarms", "rows": risk_rows,
         "metrics": ["Precision", "Recall", "Instructions → request", "Other → request", "Other → ack"]},
    ]


def qwen_sections(report, split="dev"):
    if report["part"] != split:
        raise ValueError("Unexpected Qwen split")
    arms = report["arms"]
    ref = "text_without_audio"
    metrics = pair_metrics(arms, ref)
    labels = {"audio": "Trained adapter", "text_without_audio": "Text only",
              "same_length_zero_content": "Zero audio", "untrained_projector": "Untrained",
              "permuted_same_text_role": "Swapped clips"}
    if arms.keys() != labels.keys():
        raise ValueError("Missing audio adapter controls")
    panels = []
    titles = [("qwen", "Qwen rank", "rank"), ("consume", "Qwen answers", "greedy_both")]
    for chart, label, metric in titles:
        rows = []
        def measure(value, field=metric):
            return value["rank_accuracy"] if field == "rank" else value["greedy_both"] / value["pairs"]

        for name, title in labels.items():
            scores = [measure(arms[name][k]) for k in PAIR_FILTERS]
            entry = row(name, scores, label=title)
            if name == "audio":
                effect = report["audio_minus_control"][ref]["speaker"][metric]
                if not math.isclose(effect["delta"], scores[0] - measure(arms[ref]["primary"]), abs_tol=1e-7):
                    raise ValueError("Mismatched raw audio effect")
                entry["paired"] = [effect["ci95"], None, None, None, None]
            entry["control"] = name != "audio"
            rows.append(entry)
        panels.append({"id":chart, "label":label, "metrics":metrics, "rows":rows, "baseline":ref})
    events = arms["audio"]["predicted_request"]["instruct"]["n"]
    rows = []
    for name, title in labels.items():
        arm = arms[name]
        if not events or arm["predicted_request"]["instruct"]["n"] != events:
            raise ValueError("Different instruction sets")
        rows.append(row(name, [arm["greedy_instruction_requests"] / events], label=title))
    panels.append({"id":"qwen_app", "label":"False requests ↓", "metrics":[f"Instructions · {events}"],
                   "rows":rows, "baseline":ref})
    return panels


def prune_section(data):
    settings = read("pruning_protocol")
    if data["protocol"] != hashlib.sha256((ROOT / "pruning_protocol.json").read_bytes()).hexdigest():
        raise ValueError("Inconsistent pruning protocol")
    entries = []
    for name, label in (("prefix", "First six"), ("even", "Evenly spaced"), ("greedy", "Selected six")):
        path = data["routes"][name]
        item = data["audit"][name]
        expected = sum(weight * item[k] for k, weight in settings["metric"].items())
        if (len(path) != settings["layers"] or sorted(set(path)) != path or min(path) < 0
                or max(path) >= settings["initial_layers"] or not math.isclose(expected, item["score"])):
            raise ValueError("Invalid pruning comparison")
        entries.append(row(name, [item["score"], item["centered_cosine"], item["tick_delta_cosine"]],
                           label=label, detail="Blocks " + ", ".join(str(k + 1) for k in path), signed=True))
    return {"id": "prune", "label": "Six layers", "unit": "cosine",
            "rows": entries, "metrics": ["Combined", "State", "80 ms change"]}


def compact_section(reports):
    rows = []
    parts = ("mean", "cremad", "ravdess")
    for kind, study in reports.items():
        if (
            study["split"] != "validation"
            or study["seeds"] != [17, 29, 43]
            or study["protocol"]
            != hashlib.sha256(
                (
                    ROOT
                    / (
                        {
                            "distill": "distill_protocol.json",
                            "prune": "pruning_protocol.json",
                        }[kind]
                    )
                ).read_bytes()
            ).hexdigest()
        ):
            raise ValueError("Compact model protocol changed")
        prefix = "Guided" if kind == "distill" else "Pruned"
        matched = "extra training" if kind == "distill" else "first six"
        for role, control in (("primary", matched), ("secondary", "original")):
            comparison = study["comparisons"][role]
            effects = [comparison["scores"][k] for k in parts]
            if not {comparison["candidate"], comparison["reference"]} <= study[
                "arms"
            ].keys() or any(
                not math.isclose(
                    x["candidate"] - x["reference"], x["delta"], abs_tol=1e-10
                )
                for x in effects
            ):
                raise ValueError("Unmatched compact models")
            rows.append(
                row(
                    kind + "_" + role,
                    [x["delta"] for x in effects],
                    [x["paired95"] for x in effects],
                    label=prefix + " − " + control,
                    signed=True,
                )
            )
    return {
        "id": "small",
        "label": "Compact · dev",
        "unit": "pp",
        "metrics": ["Mean", "CREMA-D", "RAVDESS"],
        "rows": rows,
    }


def yap_sections(report):
    if (
        report["conversations"] != 16
        or report["pauses"] != 3556
        or report["windows"] != 6266
    ):
        raise ValueError("Missing YAP audio")
    summary = [row("smart", [report["reference_smart"]["auc"], None, None, None])]
    effects = []
    events = ("filled_pause", "overlap", "word_end")
    counts = {}
    for name, arm in report["models"].items():
        turn = arm["turn"]
        for key in events:
            stats = arm["events"][key]
            count = (stats["ticks"], stats["positives"])
            if counts.setdefault(key, count) != count:
                raise ValueError("Unequal YAP targets")
        summary.append(
            row(name, [turn["auc"], *[arm["events"][k]["ap"] for k in events]])
        )
        deltas = [turn[k] for k in ("vs_v5", "vs_smart")]
        if any(p["teams"] != report["conversations"] for p in deltas):
            raise ValueError("Missing calls in YAP comparison")
        effects.append(
            row(
                name,
                [x["delta_team"] for x in deltas],
                [x["ci95"] for x in deltas],
                signed=True,
            )
        )
    return [
        {
            "id": "yap_scale",
            "label": "YAP · pauses",
            "metrics": [
                "Next speaker · AUC",
                "Filler · AP",
                "Overlap · AP",
                "Word end · AP",
            ],
            "rows": summary,
        },
        {
            "id": "yap_delta",
            "label": "YAP · calls",
            "unit": "pp",
            "metrics": ["vs v5", "vs Smart Turn"],
            "rows": effects,
        },
    ]


def alert_section(report):
    entries = []
    levels = ("conservative", "expanded")
    data = [report["results"][k]["phrase"] for k in levels]
    if any(d["recordings"] != 13 or d["calls"] <= 0 for d in data):
        raise ValueError("Missing spontaneous clips")
    for name, label in (
        ("listeners", "Listener trained"),
        ("timing", "Timing model"),
        ("duration", "Longest word"),
        ("expresso", "Acted speech"),
        ("rotated", "Rotated scores"),
    ):
        scores = []
        for d in data:
            arm = d["models"][name]
            if not math.isclose(arm["correct"] / d["calls"], arm["rate"], abs_tol=1e-9):
                raise ValueError("Alert denominator changed")
            scores.append(arm["rate"])
        entries.append(row(name, scores, label=label))
    return {
        "id": "alerts",
        "label": "Local alerts",
        "metrics": [
            f"{k.title()} · {d['calls']}" for k, d in zip(levels, data, strict=True)
        ],
        "rows": entries,
    }


def rejudge_section(report):
    if (
        report["pairs"],
        report["renders"],
        report["unique_pcm"],
        report["verified_word_scores"],
    ) != (48, 432, 275, 2039):
        raise ValueError("Incomplete synthesis replay")
    entries = []
    for key, label in (
        ("expresso", "Acted speech"),
        ("listeners", "Listener trained"),
        ("blend", "Combined"),
        ("timing", "Timing model"),
    ):
        blocks = [
            report["results"][key][arm] for arm in ("native", "level", "prior", "sham")
        ]
        scores = [b["strict_rate"] for b in blocks]
        if any(
            s["n"] != 48
            or s["sentences"] != 24
            or not math.isclose(s["rate"], b["counts"].get("win", 0) / 48)
            for b, s in zip(blocks, scores, strict=True)
        ):
            raise ValueError("Invalid contrast count")
        entries.append(
            row(
                key,
                [s["rate"] for s in scores],
                [s["ci95"] for s in scores],
                label=label,
            )
        )
    return {
        "id": "rejudge",
        "label": "Emphasis detectors",
        "metrics": ["Native", "Level", "Prior", "Sham"],
        "rows": entries,
    }


def capacity_section(reports):
    parts = ("mean", "cremad", "ravdess")
    entries = []
    for report in reports:
        expected = {0.6:"partial232", 1:"medium232"}[report["listener_weight"]]
        if (report["split"] != "validation" or report["seeds"] != [17, 29, 43]
                or set(report["arms"]) != {expected, "scale_" + expected}):
            raise ValueError("Unmatched capacity controls")
        data = [report["scores"][x] for x in parts]
        if any(not math.isclose(x["candidate"] - x["reference"], x["delta"], abs_tol=1e-8) for x in data):
            raise ValueError("Inconsistent change")
        entries.append(row(expected, [t["delta"] for t in data], [t["paired95"] for t in data],
                           label="18M vs 10M · " + expected, signed=True))
    return {"id":"capacity", "label":"Size · dev", "unit":"pp", "metrics":["Mean", "CREMA-D", "RAVDESS"], "rows":entries}


def map_sections(report, split="dev"):
    if report["part"] != split:
        raise ValueError("Unexpected Map Task split")
    arms = report["results"]["target"]["arms"]
    keys = PAIR_FILTERS
    labels = {"text_duration_role": "Words + time + role", "alpha157_exchanged": "Swapped clips",
              "alpha157_random": "Shuffled labels", "alpha157_reversed": "Time reversed",
              "frames": "Acoustics", "timing": "Timing + levels", "prosody20": "Pitch + energy"}
    metrics = pair_metrics(arms, "text_duration_role")
    rank, both = [], []
    for arm, scores in arms.items():
        rank.append(row(arm, [scores[k]["rank_accuracy"] for k in keys], label=labels.get(arm)))
        both.append(row(arm, [scores[k]["both_right"] / scores[k]["pairs"] for k in keys], label=labels.get(arm)))
    return [
        {"id": k, "label": title, "rows": rows, "metrics": metrics, "baseline": "text_duration_role"}
        for k, title, rows in (("map", "Map Task · rank", rank), ("map_both", "Map Task · both", both))
    ]


def held_map_sections(bridge, answers):
    temporal = (ROOT / "map_bridge_lock.json").read_bytes()
    lock = json.loads(temporal)
    audio = read("qwen_lock")
    if (bridge["sealed"] != hashlib.sha256(temporal).hexdigest()
            or bridge["sealed"] != audio["temporal"]
            or bridge["protocol"] != lock["protocol"]
            or bridge["results"]["target"]["selected"] != lock["selected"]
            or audio["dev"] != hashlib.sha256((ROOT / "qwen_dev.json").read_bytes()).hexdigest()
            or answers["job"] != read("qwen_dev")["job"]
            or answers["epoch"] != audio["selected"] or answers["trials"]):
        raise ValueError("Frozen Map Task controls required")
    panels = map_sections(bridge, "test") + qwen_sections(answers, "test")
    if panels[0]["metrics"] != panels[2]["metrics"]:
        raise ValueError("Different held pair counts")
    return [p | {"id": p["id"] + "_test", "caption_key": p["id"]} for p in panels]


def frozen_section():
    doc, baseline = read("linear_dev"), read("reference")["development"]
    if doc["split"] != "validation":
        raise ValueError("Expected development data")
    rows = []
    for name in doc["encoders"]:
        cells = [doc[corpus]["models"][name] for corpus in ("cremad", "ravdess")]
        if name == "v5" and any(abs(cell["WA"] - baseline[corpus]["v5_linear"]["WA"]) > 1e-8
                                for corpus, cell in zip(("cremad", "ravdess"), cells, strict=True)):
            raise ValueError("Unmatched v5 control")
        rows.append(row(name, [v["WA"] for v in cells], [v["ci95"] for v in cells]))
    return {"id": "linear", "label": "Frozen", "metrics": ["CREMA-D", "RAVDESS"], "rows": rows}


def speech_transfer(fillers, ivie, involvement, spanish):
    pairs = fillers["by_context"]["primary"]
    tick = ivie["scores"]["0"]
    meetings = [involvement["primary"], involvement["all_speakers_mixed_audio"],
                involvement["individual_headsets"]["all_speakers"]]
    trials = spanish["new_clips"]["zero_shot"]
    if (fillers["n_pairs"] != 444 or any(m["all"]["episodes"] != 16 for m in pairs.values())
            or any((v["n"], v["groups"]) != (13, 7) for v in tick.values())
            or [(m["scored"], m["groups"]) for m in meetings] != [(114, 5), (485, 14), (485, 14)]
            or spanish["new_clips"]["n"] != 3316 or any(v["sources"] != 14 for v in trials.values())):
        raise ValueError("Changed evaluation population")
    pair_labels = {"chosen": "10M · chosen", "v5": "v5", "frames": "Acoustics", "unit117": "117 h",
                   "unit232": "232 h", "natural157": "157 h", "rehearse157": "157 h · replay"}
    pair_metrics = ["all", "Words", "Repetitions", "Laughter", "Breath"]
    pair_rows = []
    for key, label in pair_labels.items():
        values = [pairs[key][kind] for kind in pair_metrics]
        if sum(v["n"] for v in values[1:]) != values[0]["n"] or values[0]["n"] != fillers["n_pairs"]:
            raise ValueError("Unmatched podcast controls")
        pair_rows.append(row(key, [v["macro"] for v in values], [v["ci95"] for v in values], label=label))
    ivie_labels = {"alpha157": "alpha157", "chosen": "10M · chosen", "v5": "v5", "raw": "Acoustics",
                   "unit232": "232 h", "natural157": "157 h", "codes": "Token codes", "prevalence": "Prevalence"}
    ivie_metrics = ["syllable_prominence", "rhythmic_boundary", "hesitation_or_speech_error"]
    tick_rows = [row(k, [tick[m]["models"][k]["macro"] for m in ivie_metrics], label=v)
                 for k, v in ivie_labels.items()]
    reactions = {"chosen": "10M · chosen", "live": "10M · int8", "v5": "v5", "previous": "alpha157",
                 "resume": "10M · continued", "labels_only": "Labels only", "energy": "Energy", "duration": "Duration"}
    meeting_rows = [row(k, [m["models"][k]["auc"] for m in meetings],
                        [m["models"][k]["ci95"] for m in meetings], label=v) for k, v in reactions.items()]
    models = {"guided_medium232_29": "10M · chosen", "v5": "v5", "labels_medium_29": "Labels only",
              "resume_medium232_29": "10M · continued"}
    spanish_rows = [row(k, [trials[m]["models"][k]["source_macro_rho"] for m in ("valence", "arousal")],
                        label=v, signed=True) for k, v in models.items()]
    return [
        {"id": "filler_pairs", "label": "Podcast fillers", "metrics": ["All pairs", *pair_metrics[1:]],
         "rows": pair_rows, "baseline": "v5"},
        {"id": "ivie_cues", "label": "IViE cues", "metrics": ["Prominence", "Boundary", "Hesitation"],
         "rows": tick_rows, "baseline": "v5"},
        {"id": "meeting_amusement", "label": "Amusement", "metrics": ["5 · mix", "14 · mix", "14 · headset"],
         "rows": meeting_rows, "baseline": "v5"},
        {"id": "spanish_va", "label": "Spanish", "metrics": ["Valence", "Arousal"], "rows": spanish_rows,
         "baseline": "v5", "unit": "spearman"},
    ]


def continuous_sections(benchmark, alerts, graph):
    names = {
        "gamma_int8": "10M · int8",
        "small_temporal": "10M · float",
        "large_temporal": "18M · float",
        "v5_temporal": "v5 · retrained",
        "v5_native": "v5 · original",
        "small_linear": "10M · linear",
        "v5_linear": "v5 · linear",
        "past_5s": "5 s earlier",
    }
    primary = {"id": "stream_ami", "label": "Continuous speech", "metrics": ["Mean AP", "Filled pause", "Laugh"]}
    sparse = {"id": "stream_filler", "label": "Filler alerts", "metrics": ["Precision", "Recall", "Lowest team precision"]}
    sbc = {"id": "stream_sbc", "label": "By end of span", "metrics": ["Mean AP", "Filled pause", "Laugh"]}
    boundaries = {"id": "stream_bounds", "label": "Timing F1",
                  "metrics": ["Filler · label", "Filler · live", "Laugh · label", "Laugh · live"]}
    charts = [primary, sparse, sbc, boundaries]
    for chart in charts:
        chart.update(rows=[], baseline="v5_temporal")
    for key, label in names.items():
        deployed = key == "gamma_int8"
        measured = graph["meetings"]["test"] if deployed else None
        panel = measured["metrics"] if deployed else benchmark["test"][key]
        laugh, filler = (panel["events"][k] for k in ("laugh", "filled_pause"))
        if (len(panel["by_team"]) != 5 or abs((laugh["ap"] + filler["ap"]) / 2 - panel["macro"]) > 1e-8
                or filler["aligned"]["2"]["reference"] != 4832 or laugh["aligned"]["2"]["reference"] != 703):
            raise ValueError("Changed meeting population")
        primary["rows"].append(row(key, [panel["macro"], filler["ap"], laugh["ap"]], label=label, detail="5 teams"))
        boundaries["rows"].append(row(key, [d[k]["2"]["f1"] for d in (filler, laugh)
                                             for k in ("aligned", "delivered")], label=label, detail="±160 ms"))
        if key == "past_5s":
            continue
        target = (graph["transfer"] if deployed else benchmark["sbc"][key])["delivered"]
        if target["examples"] != 8780 or len(target["by_team"]) != 11:
            raise ValueError("Changed SBC transfer population")
        sbc["rows"].append(row(key, [target["macro"], *target["ap"][::-1]], label=label, detail="11 recordings"))
        if deployed or key in alerts["results"]:
            test = measured["alerts"] if deployed else alerts["results"][key]
            stats = test["filled_pause"]
            data = stats["metrics"]
            if data["reference"] != 4832 or test["laugh"]["cut"] is not None:
                raise ValueError("Changed deployment task")
            ci = stats["intervals" if deployed else "ci95"]
            sparse["rows"].append(row(key, [data["precision"], data["recall"], data["worst_team_precision"]],
                [ci["precision"], ci["recall"], None], label=label,
                detail=f'{data["matched"]:,}/{data["predicted"]:,} hits · {data["false_per_minute"]:.3f} false/min'))
    return charts


def span_sections(doc):
    sbc = {"laugh": "Laugh", "filler": "Filler", "inhale": "Inhale", "lengthening": "Stretch",
           "cutoff": "Cutoff", "appeal": "Appeal"}
    ami = {"uncertain": "Uncertain", "partial_agree": "Partial agree", "disfluent_hesit": "Hesitation"}
    groups = [11] * 6 + [5, 5, 2]
    labels = {"gamma232_units_linear": "10M · linear", "v5_linear": "v5 · linear",
              "v5_specialized": "v5 · specialist", "gamma232_units_both": "Both codes",
              "gamma232_units_delivery": "Delivery", "gamma232_units_speech": "Speech", "duration": "Duration"}
    cues = doc["cues"]
    if (doc["split"] != "test" or doc["n_held"] != 11217 or doc["n_train"] != 23614
            or set(cues) != set(sbc | ami) or [cues[k]["groups"] for k in sbc | ami] != groups):
        raise ValueError("Changed annotated span set")
    charts = []
    for key, title, fields in [("span_cues", "Speech cues", {}), ("span_sbc", "Santa Barbara", sbc),
                               ("span_ami", "AMI teams", ami)]:
        rows = []
        for model, label in labels.items():
            metrics = [doc["macro"][model][m] for m in ("ap", "auc")]
            averaged = [sum(c["methods"][model][m] for c in cues.values()) / len(cues) for m in ("ap", "auc")]
            if any(not math.isclose(actual, recorded) for actual, recorded in zip(averaged, metrics, strict=True)):
                raise ValueError("Averaging differs from unweighted cue mean")
            values = [cues[k]["methods"][model]["ap"] for k in fields] or metrics
            rows.append(row(model, values, label=label, detail="AP · given spans" if fields else "9 cues"))
        charts.append({"id": key, "label": title, "baseline": "v5_linear", "rows": rows,
                       "metrics": list(fields.values()) or ["Mean AP", "Mean AUC"]})
    return charts


def phone_forecast(doc):
    data = doc["results"]
    tests = [data["expanding"]["panels"]["all"], data["expanding"]["panels"]["new_onset"],
             data["transport"]["panels"]["all"]]
    if (doc["provenance"]["sha256"]["experiments/encoder_v6/turn_warning_plan.json"]
            != hashlib.sha256((ROOT / "turn_warning_plan.json").read_bytes()).hexdigest()
            or [(x["calls"], x["scored"]) for x in tests] != [(214, 2864), (210, 2057), (125, 1667)]):
        raise ValueError("Different response forecast population")
    labels = {"joint": "Current voice", "past": "Voice history", "lag": "Prior turn",
              "base": "Words + acoustics", "log_history_words": "ASR + logs",
              "v5": "Add v5", "partial9": "Add 10M"}
    charts = []
    for name, title, metric, measure, units, factor in (
        ("phone_forecast", "Next response", "call_brier", "brier_reduction", "brier", 1),
        ("phone_action", "Warnings", "call_net_value_per100", "net_value_gain_per100", "utility", .01),
    ):
        rows = []
        for p in tests:
            delta = p["arms"]["joint"][metric] - p["arms"]["past"][metric]
            if not math.isclose(delta * (-1 if units == "brier" else 1),
                                p["gains"]["joint_over_past"][measure]["estimate"], abs_tol=1e-9):
                raise ValueError("Different benefit estimated for these calls")
        for arm, label in labels.items():
            values = [p["arms"][arm][metric] * factor if arm in p["arms"] else None for p in tests]
            rows.append(row(arm, values, label=label, detail="By call · 1 rater", signed=True))
        charts.append({"id": name, "label": title, "baseline": "past", "metrics": ["All", "Onset", "Later dates"],
                       "rows": rows, "unit": units})
    return charts


def phone_training(doc):
    if (doc["plan"] != hashlib.sha256((ROOT / "lego_crossfit_plan.json").read_bytes()).hexdigest()
            or read("lego_crossfit_plan")["base"] != hashlib.sha256((ROOT / "lego_eval.json").read_bytes()).hexdigest()
            or sum(k["predictions"] for k in doc["folds"]) != 4832 or len(doc["folds"]) != 6
            or doc["primary"] != ["cue_plus_joint", "cue"]):
        raise ValueError("Changed phone training plan")
    labels = {"cue_plus_joint": "Controls + 18M", "cue": "Controls", "cue_plus_shift": "Controls + lag",
              "cue_plus_v5": "Controls + v5", "context_level": "Context + loudness",
              "rms": "Loudness · RMS", "context": "Context", "joint_only": "Only 18M"}
    panels = []
    for key, title, subsets, metrics in (
        ("lego_crossfit", "Call transfer", ["all", "adjacent_turns"], ["All", "Adjacent"]),
        ("lego_crossfit_repeat", "Same ASR transfer", ["equal_asr", "equal_asr_within_25pct_duration"], ["All", "Length match"]),
    ):
        groups = []
        for name in subsets:
            part = doc["results"][name]
            base = read("lego_eval")["subsets"][name]
            if (part["calls"] != base["calls"] or part["pairs"] != base["pairs"]
                    or part["arms"]["rms"] != base["arms"]["rms"]):
                raise ValueError("Changed phone labels or pair coverage")
            entry = part["arms"]
            if not math.isclose(entry["cue_plus_joint"]["score"] - entry["cue"]["score"],
                                part["comparisons"]["cue_plus_joint-cue"]["delta"], abs_tol=1e-9):
                raise ValueError("Incorrect phone gain")
            groups.append(entry)
        rows = [row(k, [p[k]["score"] for p in groups], [p[k]["interval95"] for p in groups],
                    label=label, detail="6 folds · by call") for k, label in labels.items()]
        panels.append({"id": key, "label": title, "rows": rows, "baseline": "cue", "metrics": metrics})
    return panels


def phone_sections(doc):
    lock = read("lego_predictions")
    if (doc["lock"] != hashlib.sha256((ROOT / "lego_predictions.json").read_bytes()).hexdigest()
            or lock["plan"] != doc["plan"]
            or doc["plan"] != hashlib.sha256((ROOT / "lego_plan.json").read_bytes()).hexdigest()
            or doc["calls"] != 302 or sum(doc["ratings"].values()) != 4832):
        raise ValueError("Unexpected phone inputs")
    labels = {"joint": "18M · joint", "v5": "v5", "partial12": "18M · parent",
              "partial9": "10M", "expand18": "27M", "shifted": "18M · shifted",
              "rms": "Loudness · RMS", "position": "Later turn", "length": "Duration"}
    sections = []
    for key, title, dimensions in (
        ("lego_voice", "Call anger", [("all", 134, 19590), ("adjacent_turns", 122, 398)]),
        ("lego_repeat", "Repeated ASR", [("equal_asr", 86, 701), ("equal_asr_within_25pct_duration", 69, 362)]),
        ("lego_nearby", "Nearby turns", [("nearby_length", 106, 350)]),
    ):
        arrays = []
        for name, count, pairs in dimensions:
            part = doc["subsets"][name]
            if (part["calls"], part["pairs"]) != (count, pairs):
                raise ValueError("Changed call subset")
            for arm in ("v5", "rms"):
                difference = part["comparisons"]["joint-" + arm]
                if (not math.isclose(part["arms"]["joint"]["score"] - part["arms"][arm]["score"], difference["delta"], abs_tol=1e-10)
                        or sum(difference[f] for f in ["wins", "ties", "losses"]) != count):
                    raise ValueError("Incorrect call contrast")
            arrays.append(part["arms"])
        metrics = {"lego_voice": ["All · 134 calls", "Adjacent · 122 calls"],
                   "lego_repeat": ["All · 86 calls", "Length match · 69 calls"],
                   "lego_nearby": ["Correct order"]}[key]
        rows = [row(k, [a[k]["score"] for a in arrays], [a[k]["interval95"] for a in arrays],
                    label=caption, detail="Single rater") for k, caption in labels.items()]
        sections.append({"id": key, "label": title, "rows": rows, "baseline": "v5", "metrics": metrics})
    return sections


def podcast_paper(doc):
    plan = read("nv_paper_plan")
    if (doc["plan"] != hashlib.sha256((ROOT / "nv_paper_plan.json").read_bytes()).hexdigest()
            or doc["actors"] != 24 or doc["clips"] != 1440
            or doc["primary"] != plan["primary"] or plan["primary"] != ["joint", "frozen12"]
            or set(doc["prior_supervised_exposure"]) != {"v5"}):
        raise ValueError("Changed actor transfer inputs")
    labels = {"joint": "18M joint", "frozen12": "18M frozen", "emotion2vec_base": "emotion2vec · local",
              "partial9": "10M adapted", "partial12": "18M adapted", "expand18": "27M grown",
              "serial": "27M serial", "fork": "27M split"}
    panels = []
    for stage, title in (("clip", "Random clips"), ("speaker", "Unseen actors")):
        part = doc[stage]
        models = part["models"]
        if set(models) != set(labels) | {"v5"} or {
                k: (v["clips"], v["actors"]) for k, v in part["posthoc_v4_exposure"].items()
        } != {"trained": (960, 16), "calibration": (180, 3), "untouched": (300, 5)}:
            raise ValueError("Missing actor overlap audit")
        rows = []
        for key, label in labels.items():
            scores = models[key]
            cmp = part["comparisons"]["frozen12"]["all"][key]
            if (len(scores["seeds"]) != 5 or any(
                not math.isclose(scores[m], sum(x[m] for x in scores["seeds"]) / 5, abs_tol=1e-9)
                for m in PAPER_METRICS) or not math.isclose(
                    scores["WA"] - models["frozen12"]["WA"], cmp["delta_reference_wa"], abs_tol=1e-9)):
                raise ValueError("Inconsistent transfer scores")
            rows.append(row(key, [scores[m] for m in PAPER_METRICS], [cmp["wa_ci95"], None, None],
                            label=label, detail="5 seeds · 24 actors"))
        if stage == "clip":
            rows.append(row("published", [doc["published"][k] for k in PAPER_METRICS],
                            label="Ma et al. · paper", detail="ACL 2024 · other splits"))
        panels.append({"id": "nv_paper_" + stage, "label": title, "rows": rows,
                       "baseline": "frozen12", "metrics": ["Accuracy", "Macro recall", "Weighted F1"]})
    return panels


def interview_sections(doc):
    lock = read("slue_predictions")
    if (doc["predictions"] != hashlib.sha256((ROOT / "slue_predictions.json").read_bytes()).hexdigest()
            or doc["protocol"] != lock["plan"] or doc["selected"] != read("paths_dev")["selected"]
            or doc["summary"] != lock["summary"] or sum(doc["counts"].values()) != 3553
            or doc["primary"] != ["selected_plus_words", "words"]):
        raise ValueError("Changed interview protocol or membership")
    labels = {
        "selected_plus_words": "Transcript + 18M",
        "words": "Transcript model",
        "v5_plus_words": "Transcript + v5",
        "misaligned_plus_words": "Transcript + shifted 18M",
        "selected": "Voice · 18M",
        "misaligned": "Voice · shifted 18M",
        "v5": "Voice · v5",
        "acoustic_frames": "Acoustic features",
        "seconds": "Clip length",
        "frozen12": "Frozen · 18M",
        "partial9": "Adapted · 10M",
        "partial12": "Parent · 18M",
        "serial": "Deeper · 27M",
        "fork": "Two paths · 27M",
    }
    voice = ["selected", "v5", "partial9", "frozen12", "partial12", "serial", "fork", "seconds", "misaligned"]
    fused = [*doc["primary"], "v5_plus_words", "misaligned_plus_words", "selected", "v5"]
    panels = []
    for key, title, arms, groups in (
        ("slue_voice", "Voice only", voice, [("all", 32, 91182), ("same_recording", 32, 8523)]),
        ("slue_fusion", "Add voice", fused, [("all", 32, 91182), ("same_recording", 32, 8523)]),
        ("slue_hard", "Similar text scores", fused, [("words_score_gap_at_most_025", 32, 3043)]),
        ("slue_negative", "Negative · neutral", fused, [("negative_vs_neutral", 26, 17790)]),
    ):
        subset = []
        for name, count, pairs in groups:
            part = doc["results"][name]
            if (part["speakers"], part["pairs"]) != (count, pairs) or part["arms"]["selected"] != part["arms"][doc["selected"]]:
                raise ValueError("Unmatched speaker comparison")
            delta = part["comparisons"]["-".join(arms[:2])]
            diff = part["arms"][arms[0]]["score"] - part["arms"][arms[1]]["score"]
            if (not math.isclose(diff, delta["delta"], abs_tol=1e-10)
                    or sum(delta[x] for x in ("wins", "losses", "ties")) != count):
                raise ValueError("Inconsistent speaker contrast")
            subset.append(part["arms"])
        metrics = ["All pairs", "Same recording"] if len(groups) == 2 else ["Correct order"]
        rows = [row(k, [s[k]["score"] for s in subset], [s[k]["interval95"] for s in subset],
                    label=labels[k], detail=f"{groups[0][1]} speaker IDs") for k in arms]
        panels.append({"id": key, "label": title, "rows": rows, "baseline": arms[1], "metrics": metrics})
    return panels


def natural_voice_sections(doc):
    manifest = read("nv_selected")
    if (doc["lock"] != hashlib.sha256((ROOT / "nv_selected.json").read_bytes()).hexdigest()
            or doc["selected"] != manifest["selected"] or doc["supervision"] != "automatic"
            or doc["resample"] != "paired_recording" or doc["phase"] != "hold"):
        raise ValueError("Unregistered podcast evaluation")
    names = {"partial12": "18M · last six", "expand18": "27M · six new", "partial9": "10M · last five",
             "frozen12": "18M · frozen", "v5": "v5 · frozen", "acoustic_frames": "Frames"}
    panels = []
    for group, key, title, count in [("all", "nv_all", "Podcast · all", 11939),
                                     ("unseen_utterances", "nv_fresh", "Podcast · unseen", 8801)]:
        s = doc[group]
        if s["clips"] != count or s["arms"].keys() != names.keys():
            raise ValueError("Incomplete dimension study")
        rows = []
        for name, label in names.items():
            v = s["arms"][name]
            if v["documents"] != s["documents"] or not math.isclose(v["score"], sum(v["by_document"][:2])/2):
                raise ValueError("Inconsistent recording weights")
            rows.append(row(name, [v["score"], *v["by_document"]], label=label,
                            detail=f'{s["documents"]} recordings', signed=True))
        panels.append({"id": key, "label": title, "unit": "spearman", "rows": rows, "baseline": "partial9",
                       "metrics": ["Mean V/A", "Valence", "Arousal", "Dominance"]})
    return panels


def path_panel(doc, group):
    repeat = doc["phase"] == "repeat_hold"
    selection = read("paths_dev") if repeat else doc
    labels = {"partial12": "18M · initial", "joint": "18M · joint", "serial": "27M · serial", "fork": "27M · split"}
    arms = selection["all"]["arms"]
    if (
        selection["phase"] != "dev"
        or selection["primary"] != ["fork", "serial"]
        or labels.keys() != arms.keys()
        or doc["selected"] != selection["selected"]
        or max(labels, key=lambda k: arms[k]["score"]) != doc["selected"]
        or (
            repeat
            and (
                not doc["exploratory"]
                or doc["development"]
                != hashlib.sha256((ROOT / "paths_dev.json").read_bytes()).hexdigest()
            )
        )
    ):
        raise ValueError("Unexpected encoder selection")
    data = doc[group]
    if (
        data["arms"].keys() != arms.keys()
        or data["clips"] <= 0
        or doc["live_default"]
        or doc["supervision"] != "auto_labels_NaturalVoices"
    ):
        raise ValueError("Incomplete training comparison")
    rows = []
    for key in sorted(labels, key=lambda k: k != doc["selected"]):
        result = data["arms"][key]
        if result["documents"] != data["documents"] or not math.isclose(
            result["score"], sum(result["by_document"][:2]) / 2
        ):
            raise ValueError("Inconsistent recording weights")
        rows.append(
            row(
                key,
                [result["score"], *result["by_document"]],
                signed=True,
                label=labels[key],
                detail=f"{data['documents']} recordings",
            )
        )
    split = "Repeat" if repeat else "Dev"
    subset = "unseen" if group == "unseen_utterances" else "all"
    return {
        "id": f"paths_{doc['phase']}_{subset}",
        "label": f"Paths · {split} · {subset}",
        "unit": "spearman",
        "metrics": ["Mean V/A", "Valence", "Arousal", "Dominance"],
        "rows": rows,
        "baseline": "partial12",
    }


def packaged_shift(doc):
    if (doc["first"] != hashlib.sha256((ROOT / "zed_result.json").read_bytes()).hexdigest()
            or len(set(doc["order"])) != 8 or max(doc["closed"]["official_max_abs_error"].values()) > 1e-8):
        raise ValueError("Unmatched ZED replay")
    rows = []
    for key, label in [("recent", "Latest 1.28 s"), ("prefix", "Full history")]:
        v = doc["open"][key]
        match = doc["vs_previous"][key]
        if match["ticks"] != 12186 or not 0 <= match["changed"] <= match["ticks"]:
            raise ValueError("Incomplete packaged replay")
        rows.append(row(key, [v["mean"], doc["closed"]["arms"][key]["EDER"], v["outside"]], label=label,
                        detail=f'{match["changed"]} changed after quantization'))
    return {"id": "zed_quantized", "label": "ZED · int8", "unit": "percent", "rows": rows,
            "baseline": "prefix", "metrics": ["All eight ↓", "Four only ↓", "Outside set ↓"]}


def shift_sections(first, audit):
    expected = hashlib.sha256((ROOT / "zed_result.json").read_bytes()).hexdigest()
    if audit["first"] != expected or audit["model"] != first["selected"] + "_local":
        raise ValueError("Mismatched shift audit")
    main = {"guided_medium232": "10M · transition", "same_arch_v5_retrained": "v5 · transition",
            "raw_retrained": "Raw · transition", "unit232": "10M · pretrained", "scale232": "18M · pretrained",
            "grow18": "27M · pretrained", "circular_half_roll": "Misaligned", "always_neutral": "Neutral",
            "v5_causal_prefix": "v5 · prefix"}
    short = {"guided_medium232_local": "10M · short", "v5_local": "v5 · short",
             "guided_medium232_causal_prefix": "10M · prefix", "v5_causal_prefix": "v5 · prefix",
             "guided_medium232": "10M · transition", "always_neutral": "Neutral"}
    output = []
    for group, title, models, reference in [("primary", "ZED · first test", main, "v5_causal_prefix"),
                                            ("local", "ZED · readout", short, "v5_local")]:
        entries = []
        for arm, label in models.items():
            for lag, key in [("0", "EDER"), ("1", "late")]:
                parts = audit["lags"][lag]["by_arm"][arm]
                if not math.isclose(sum(parts[k] for k in ("miss", "false_alarm", "wrong_emotion")), first["arms"][arm][key]):
                    raise ValueError("Incomplete error accounting")
            parts = audit["lags"]["0"]["by_arm"][arm]
            entries.append(row(arm, [first["arms"][arm]["EDER"], parts["miss"], parts["false_alarm"],
                                     parts["wrong_emotion"], first["arms"][arm]["late"]], label=label))
        output.append({"id": "zed_" + group, "label": title, "unit": "percent", "rows": entries, "baseline": reference,
                       "metrics": ["Time wrong ↓", "Missed", "False alarm", "Confusion", "+80 ms ↓"]})
    contrasts = []
    for key, label in [("", "All"), ("angry", "Angry"), ("happy", "Happy"), ("sad", "Sad")]:
        pair = []
        for lag in ["0", "1"]:
            result = audit["lags"][lag]["local_minus"]["v5_local"]
            local = audit["lags"][lag]["by_arm"]
            if (result["speakers"], result["n"]) != (73, 180) or not math.isclose(
                local[audit["model"]]["error"] - local["v5_local"]["error"], result["mean"]
            ):
                raise ValueError("Unpaired readout scores")
            pair.append(result["event_types"][key] if key else result)
        contrasts.append(row(key or "all", [p["mean"] for p in pair], [p["ci95"] for p in pair],
                             label=f'{label} · {pair[0]["n"]}', signed=True))
    output.append({"id": "zed_lag", "label": "ZED · paired error", "unit": "pp", "rows": contrasts,
                   "metrics": ["Same tick", "80 ms later"]})
    return output


def tone_memory(dev, replay):
    expected = hashlib.sha256((ROOT / "context_protocol.json").read_bytes()).hexdigest()
    for doc, kind, n, groups in ((dev, "development", 108, 17), (replay, "replay", 280, 280)):
        if ((doc["design"], doc["panel"], doc["n"], doc["clusters"]) != (expected, kind, n, groups)
                or doc["source"] != dev["source"] or doc["model"] != dev["model"]):
            raise ValueError("Unmatched memory studies")
        rates = doc["heads"]["live"]["accuracy"]
        if not math.isclose(rates["010"]["mean"] - rates["000"]["mean"], rates["reset_encoder_alone"]["mean"], abs_tol=1e-9):
            raise ValueError("Unpaired memory effect")
    labels = {"000": "Continuous", "010": "Memory", "100": "Features", "001": "Pooling",
              "011": "Memory + pool", "110": "Memory + features", "101": "Features + pool", "111": "All three"}
    display = []
    for arm, label in labels.items():
        values, intervals, counts = [], [], []
        for doc in (replay, dev):
            head = doc["heads"]["live"]
            item = head["accuracy"][arm]
            hits = head["correct"][arm]
            if not 0 <= hits <= doc["n"] or (doc is replay and not math.isclose(item["mean"], hits / doc["n"])):
                raise ValueError("Invalid replay count")
            values.append(item["mean"])
            intervals.append(item["ci95"])
            counts.append(f'{hits}/{doc["n"]}')
        display.append(row(arm, values, intervals, label=label, detail=label+" · "+" · ".join(counts)))
    return {"id":"tone_memory", "label":"Periodic Tone Encoder Memory Reset", "unit":"percent", "rows":display, "baseline":"000",
            "metrics":["VocalAffectBench replay", "Acted streams · actor mean"]}


def vocal_affect(data):
    primary = data["primary"]
    external = {
        "hopper_audio_perception_1": "Hopper", "oruk_resonance_2": "Oruk Resonance",
        "gemini_3_8_flash": "Gemini 3.8 Flash", "gemini_3_5_flash": "Gemini 3.5 Flash",
        "hume_prosody": "Hume Prosody", "tr_qwen3_5_omni_plus": "Qwen 3.5 Omni Plus",
        "tr_voxtral_small": "Voxtral Small", "modal_inkling": "Modal Inkling",
        "inworld_voice_profile": "Inworld", "openai_realtime": "OpenAI Realtime",
    }
    local = {"guided_medium232": "9.77M · selected", "v5": "v5", "labels_medium": "Labels only",
             "resume_medium232": "Continued", "medium232": "Original", "rehearse157": "157 h"}
    if (primary != "guided_medium232_live_full" or data["clips"] != 280
            or external.keys() != data["published"].keys() or len(data["local"]) != 24):
        raise ValueError("Changed benchmark scope")
    entries = data["local"] | data["published"]
    for k, r in entries.items():
        n = 279 if k == "hume_prosody" else 280
        if r["scored"] != n or r["correct"]/n != r["accuracy"]:
            raise ValueError("Check external support")
    classes = list(entries[primary]["recall"])
    scores, controls = [], []
    for key, label in {primary: "9.77M · selected", "v5_live_full": "v5 · live", **external}.items():
        m = entries[key]
        values = [m["accuracy"], *(m["recall"][k] for k in classes)]
        detail = f'{m["correct"]}/{m["scored"]} · ' + ("Published" if key in external else "Local")
        scores.append(row(key, values, [m["ci95"]] + [None]*len(classes), detail=detail, label=label))
        scores[-1]["control"] = key != primary
    for key, label in local.items():
        predictions = [entries[f"{key}_{setting}"] for setting in ("live_full", "raw_full", "live_windows", "raw_windows")]
        controls.append(row(key, [p["accuracy"] for p in predictions], [p["ci95"] for p in predictions], label=label))
    return [
        {"id": "vocal_affect", "label": "VocalAffectBench", "rows": scores, "baseline": "v5_live_full",
         "metrics": ["Accuracy", *(k.title() for k in classes)]},
        {"id": "vocal_windows", "label": "Window length", "rows": controls, "caption_key": "vocal_affect",
         "metrics": ["Live head", "Actor head", "Live · 3.84 s", "Actor · 3.84 s"]},
    ]


def held_affect(doc):
    selected = doc["primary"]
    labels = {
        selected: "9.77M · selected", "v5_raw": "v5 · raw", "v5_calibrated": "v5 · live",
        "causal": "v5 · linear", "emotion2vec": "emotion2vec · linear", "labels_medium_29": "9.77M · labels only",
        "medium232_29": "9.77M · original", "resume_medium232_29": "9.77M · continued",
        "rehearse157_29": "9.77M · 157 h", "v5_balanced": "v5 · refitted", "v5_heard": "v5 · listener fit",
    }
    panels = [doc["mean"], *(doc["acted"][k] for k in ("cremad", "ravdess", "cremad_agreed"))]
    actors, gains, votes = [], [], []
    for key, label in labels.items():
        if key in doc["mean"]["accuracy"]:
            actors.append(row(key, [a["accuracy"][key] for a in panels],
                              [a["ci95"][key] for a in panels], label=label))
            actors[-1]["control"] = key != selected
            if key != selected:
                comparisons = [a["comparisons"][key] for a in panels]
                gains.append(row(key, [a["delta"] for a in comparisons], [a["ci95"] for a in comparisons],
                                 label=label, signed=True))
        source = doc["listener"].get(key) or doc["listener_controls"].get(key)
        if source:
            tag = key + "_balanced" if key in doc["listener"] else key
            if (source["accuracy"] != doc["perceived"]["accuracy"][tag]
                    or source["n"] != doc["perceived"]["n"] or source["n"] != 991):
                raise ValueError("Mismatched listener estimates")
            values = [source[k] for k in ("accuracy", "nonneutral_recall", "neutral_false_positive")]
            votes.append(row(key, values, label=label))
            votes[-1]["control"] = key != selected
    metrics = ["Mean accuracy", "CREMA-D", "RAVDESS", "CREMA-D agreed"]
    return [
        {"id": "affect_test", "label": "Two-corpus test", "rows": actors, "metrics": metrics, "baseline": "v5_raw"},
        {"id": "affect_gains", "label": "Paired gains", "rows": gains, "metrics": metrics, "unit": "pp"},
        {"id": "heard_test", "label": "Listener votes", "rows": votes, "baseline": "v5_calibrated",
         "metrics": ["Accuracy", "Non-neutral recall", "Neutral false alarms ↓"]},
    ]


def fine_section():
    report = read("development")
    if report["phase"] != "development":
        raise ValueError("Expected tuning results")
    rows = []
    for name, rec in report["families"].items():
        if rec["eligible"]:
            scores = [rec["mean"][key] for key in ("WA", "cremad", "ravdess", "majority")]
            rows.append(row(name, scores, detail=rec["best_dev"]))
    rows.sort(key=lambda r: -r["values"][0])
    return {"id": "fine", "label": "Fine-tuned", "metrics": ["Mean WA", "CREMA-D", "RAVDESS", "CREMA-D votes"],
            "rows": rows}


def turn_section():
    ami, yap = {}, {}
    base = read("turn_67")
    for path in sorted(ROOT.glob("turn_*.json")):
        result = read(path.stem)
        if any(result.get(key) != base[key] for key in ("held", "train", "protocol")):
            continue
        for name, v in result["models"].items():
            if not name.startswith("smart_"):
                merge(ami, name, (v["auc"], v["brier"]))
    reference = read("yap_67")
    for path in sorted(ROOT.glob("yap_*.json")):
        result = read(path.stem)
        if any(result.get(key) != reference[key] for key in ("protocol", "inputs", "training")):
            continue
        for name, v in {"smart": result["reference_smart"], **result["models"]}.items():
            v = v.get("turn", v)
            merge(yap, name, (v["auc"], v["brier"]))
    names = sorted(ami.keys() | yap.keys(), key=lambda k: (k not in LABELS, k))
    rows = []
    for name in names:
        a = ami.get(name, [None, None])
        b = yap.get(name, [None, None])
        rows.append(row(name, [a[0], b[0], a[1], b[1]]))
    return {"id": "turn", "label": "Speaker change",
            "metrics": ["AMI · AUC", "Open Yap · AUC", "AMI · Brier ↓", "Open Yap · Brier ↓"], "rows": rows}


def pair_section():
    rows = {}
    reports = matched_reports("ranking_*", "ranking_locked_dev", ["phase", "label_source", "v5", "retain_v5"])
    tasks = ["hesitation", "urgency"]
    for result in reports:
        if (result["phase"] != "validation" or result["label_source"] != "Astra"
                or [result[k]["n"] for k in tasks] != [263, 124]):
            raise ValueError("Different ranking protocol")
        for name in result["urgency"]["models"]:
            records = [result[k]["models"][name] for k in tasks]
            merge(rows, name, row(name, [v["accuracy"] for v in records], [v["ci95"] for v in records]))
    return {"id": "rank", "label": "Ranking", "metrics": ["Hesitation · 263", "Urgency · 124"],
            "rows": list(rows.values())}


def event_section():
    rows, identities, base = {}, {}, read("events_67")
    for path in sorted(ROOT.glob("events_*.json")):
        data = read(path.stem)
        if any(data.get(key) != base[key] for key in ("held_sha", "training_sha", "protocol", "split")):
            continue
        for name, event in data["models"].items():
            if name.endswith("_2"):
                values = [event[k]["average_precision"] for k in ("filled_pause", "word_end", "overlap", "laugh")]
                model = name.removesuffix("_2")
                merge(identities, model, "frames" if model == "frames" else data["encoders"][model])
                original = rows.setdefault(name, row(model, values))
                if any(abs(x - y) > 1e-6 for x, y in zip(original["values"], values, strict=True)):
                    raise ValueError(f"Different event scores for {model}")
    ordered = sorted(rows.values(), key=lambda r: (not r["control"], r["id"]))
    return {"id": "event", "label": "Events", "metrics": ["Filled pause", "Word end", "Overlap", "Laughter"],
            "rows": ordered}


def matched_reports(pattern, reference, keys):
    base = read(reference)
    for path in sorted(ROOT.glob(pattern + ".json")):
        result = read(path.stem)
        if all(result.get(k) == base[k] for k in keys):
            yield result


def discrete_section():
    events = ("filled_pause", "word_end", "overlap", "laugh", "reparans")
    modes = {"continuous": "Hidden", "event": "Event", "both": "Speech + delivery",
             "speech": "Speech", "delivery": "Delivery"}
    rows = {}
    for data in matched_reports("discrete_*", "discrete_67", ["protocol", "training", "held", "split"]):
        for name, model in data["models"].items():
            for mode, label in modes.items():
                key = name + "." + mode
                scores = [model["scores"][mode][event]["average_precision"] for event in events]
                merge(rows, key, row(key, scores, label=f"{name} · {label}"))
    return {"id": "discrete", "label": "Token IDs", "rows": list(rows.values()),
            "metrics": ["Filled pause", "Word end", "Overlap", "Laughter", "Repair"]}


def recency_section():
    keys = ["protocol", "recency_protocol", "gap_ticks", "order", "split"]
    readouts = {"prefix": "All history", "trailing_32": "Last 32", "periodic_32": "Rolling 32",
                "hidden_reset_32": "Restart 32", "fresh_32": "Fresh 32",
                "known_span": "Known span", "independent_reset": "Separate clips"}
    rows = {}
    for data in matched_reports("recency_*", "recency_117", keys):
        for name, model in data["models"].items():
            sets = (model["cremad"]["after_change"], model["ravdess"]["after_change"],
                    model["cremad"]["listener_after_change"])
            for mode, title in readouts.items():
                key = name + "." + mode
                ref = [subset["models"][mode] for subset in sets]
                merge(rows, key, row(key, [v["accuracy"] for v in ref], [v["ci95"] for v in ref],
                                     detail=key, label=name + " · " + title))
    return {"id": "recency", "label": "Tone change", "rows": list(rows.values()),
            "metrics": ["CREMA-D", "RAVDESS", "CREMA-D votes"]}


def feedback_section(name, baseline, label):
    rows = {}
    keys = ["protocol", "training_sha", "held_sha", "split"]
    if name == "transfer":
        keys.append("transfer")
    for data in matched_reports("feedback*", baseline, keys):
        counts = [data[k]["pairs"] for k in ("matched", "duration_matched")]
        for key, standard in data["matched"]["models"].items():
            pair = [standard, data["duration_matched"]["models"][key]]
            merge(rows, key, row(key, [v["accuracy"] for v in pair], [v["ci95"] for v in pair]))
    return {"id": name, "label": label, "rows": list(rows.values()),
            "metrics": [f"Word · {counts[0]}", f"Word + duration · {counts[1]}"]}


def token_sections():
    word = read("lexical117")
    tone = read("token_affect117")
    removal = read("erasure117")
    if (any(d["split"] != "validation" for d in (word, tone, removal))
            or word["train"] != removal["ami_train"] or word["held"] != removal["ami_held"]):
        raise ValueError("Token reports cover different evaluation data")
    words, tones, codes = [], [], []
    for key, rec in word["models"].items():
        if key.endswith("_shifted"):
            continue
        shifted = word["models"].get(key + "_shifted", {})
        words.append(row(key, [rec["macro"], rec["top1"], rec["top5"], shifted.get("macro")],
                         [rec["ci95"], None, None, shifted.get("ci95")]))
    panels = [("cremad", "assignment"), ("ravdess", "assignment"), ("cremad", "listener"),
              ("cremad", "recognition"), ("ravdess", "recognition")]
    labels = ["CREMA-D pair", "RAVDESS pair", "Listener pair", "CREMA-D class", "RAVDESS class"]
    for key in tone["cremad"]["assignment"]["models"]:
        fields = [tone[a][b]["models"][key] for a, b in panels]
        tones.append(row(key, [v["accuracy"] for v in fields], [v["ci95"] for v in fields]))
    for key in removal["encoders"]:
        item = key + "_tone"
        fields = [removal[a][b]["models"][item] for a, b in panels]
        rec = removal["lexical"][item]
        codes.append(row(key, [rec["macro"], *[v["accuracy"] for v in fields]],
                         [rec["ci95"], *[v["ci95"] for v in fields]]))
    return [
        {"id": "word", "label": "Word identity", "metrics": ["Macro recall", "Top 1", "Top 5", "Shifted"], "rows": words},
        {"id": "tone", "label": "Emotion matching", "metrics": labels, "rows": tones},
        {"id": "ablation", "label": "Tone codes", "metrics": ["Word recall ↓", *labels], "rows": codes},
    ]


def portable_section(report, key, label):
    if report["split"] != "validation":
        raise ValueError("Expected development-only tone decoders")
    rows = []
    for name, arm in {"continuous": report["continuous"], **report["models"]}.items():
        held = arm["cremad"]
        rows.append(row(name, [held["WA"], arm["ravdess"]["WA"], held["listener_majority"]["accuracy"],
                               arm.get("ami", {}).get("top1")], label=name.replace("_", " ")))
    return {"id": key, "label": label, "metrics": ["CREMA-D", "RAVDESS", "CREMA-D votes", "AMI agreement"], "rows": rows}


def window_sections():
    timing = read("later117")
    earlier = read("window117")
    decoder = read("decode117")
    if len({data["encoder"] for data in (timing, earlier, decoder)}) != 1:
        raise ValueError("Expected the same encoder for the tone tables")
    if earlier["train"] != timing["train_sha"] or earlier["held"] != timing["held_sha"]:
        raise ValueError("Inconsistent AMI meeting panels")
    rows = []
    for name in earlier["selection"]["candidates"]:
        word = [earlier["lexical"][k][name] for k in ("0", "1")]
        match = [earlier[k]["assignment"]["models"][name] for k in ("cremad", "ravdess")]
        rows.append(row(name, [r["macro"] for r in word] + [r["accuracy"] for r in match],
                        [r["ci95"] for r in word + match], label=name.removesuffix("_tone").replace("_", " · ")))
    later = []
    for name, values in timing["panels"]["other"]["curves"].items():
        peak = values.index(max(values))
        offset = timing["offsets"][peak]
        later.append(row(name, [values[0], values[peak], values[-1]], detail=f"Peak at +{80 * offset} ms",
                         label=name.removesuffix("_tone").replace("_", " · ")))
    result = [
        {"id": "window", "label": "Tone smoothing", "rows": rows,
         "metrics": ["Seen words ↓", "Other words ↓", "CREMA-D match", "RAVDESS match"]},
        {"id": "later", "label": "Word timing", "rows": later, "metrics": ["Aligned ↓", "Peak ↓", "+1280 ms ↓"]},
        portable_section(decoder, "portable", "Tone decoder"),
    ]
    if (ROOT / "balance117.json").exists():
        result.append(portable_section(read("balance117"), "balanced", "Decoder mixes"))
    return result


def decode_sections():
    methods = {"q2-placement/loop": "Q2 · loop placement", "q2-placement/optimized": "Q2 · optimized placement",
               "q2-residency/loop": "Q2 · streamed", "q2-residency/optimized": "Q2 · resident",
               "q4-prefill/loop": "Q4 · checkpoint", "q4-prefill/optimized": "Q4 · append"}
    arms = {}
    with (ROOT.parent / "decode/paired/metrics.csv").open() as handle:
        for rec in csv.DictReader(handle):
            arm, suite = rec["arm"], rec["suite"]
            if arm not in methods or suite not in ("live", "control"):
                continue
            if int(rec["samples"]) != (110 if suite == "control" else 8):
                raise ValueError("Incomplete paired decoder comparison")
            merge(arms, (arm, suite), rec)
    times, actions = [], []
    for key, label in methods.items():
        control = arms[key, "control"]
        seconds = [float(arms[key, suite][metric + "_s_" + percentile])
                   for metric in ("first_phrase", "prime_to_phrase")
                   for suite in ("control", "live") for percentile in ("p50", "p95")]
        if not all(math.isfinite(v) and v >= 0 for v in seconds):
            raise ValueError("Bad decoder timing")
        times.append({"id": key, "label": label, "control": False, "values": seconds, "intervals": [None]*len(seconds)})
        values = [int(control[field])/110 for field in ("action_hits", "action_and_policy_hits")]
        actions.append(row(key, values, label=label))
    labels = [f"{kind} {pct} ↓" for kind in ("Text", "Replay", "Text + prime", "Replay + prime")
              for pct in ("p50", "p95")]
    return [
        {"id": "decoder", "label": "First phrase", "metrics": labels, "rows": times, "unit": "seconds"},
        {"id": "actions", "label": "Actions", "metrics": ["Action", "Action and policy"], "rows": actions},
    ]


WORD_ROWS = {
    "shape": "Word shape",
    "duration": "Timing",
    "raw": "Acoustics + timing",
    "v5": "v5 + timing",
    "frozen_v6": "v6 frozen + timing",
    "alpha157": "v6 tuned + timing",
    "codes": "4 IDs + timing",
    "only_codes": "4 IDs only",
    "alpha157_raw": "v6 + acoustics + timing",
}


def focus_section(doc):
    rows = []
    for key, label in WORD_ROWS.items():
        item = doc["systems"][key]
        source = item["aligned"]
        all_pairs = source["all"]
        if (all_pairs["count"], all_pairs["covered"], all_pairs["decisive"], all_pairs["ties"]) != (860, 860, 415, 445):
            raise ValueError("Incomplete aligned target coverage")
        if sum(fold["count"] for fold in source["excluded_actors"].values()) != 860:
            raise ValueError("Wrong number of held-out comparisons")
        values = [all_pairs[x] for x in ("balanced", "non_tie", "tie")]
        values.extend([source["same_words"]["balanced"], source["across_speakers"]["balanced"],
                       item["localization"]["aligned"]["accuracy"]])
        rows.append(row(key, values, label=label))
    return {"id": "focus", "label": "Emphasis", "rows": rows,
            "metrics": ["Balanced", "Distinct", "Tie", "Same script", "Different speakers", "Marked word"]}


def confidence_section(doc):
    labels = {"gap": "Top two · gap", "max": "Top score", "odds": "Top two · odds",
              "evidence": "All other words", "single": "Exactly one"}
    points = []
    for key, label in labels.items():
        fit, trial = doc["calibration"]["arms"][key], doc["unseen_text"][key]
        if ((fit["requested"], fit["unmarked"], fit["baseline_fires"]) != (527, 193, 8)
                or (trial["requested"], trial["unmarked"]) != (69, 129)
                or trial["cut"] != fit["cut"]):
            raise ValueError("Unmatched emphasis thresholds or examples")
        values = [trial["correct_calls"] / trial["requested"], trial["baseline_fires"] / trial["unmarked"],
                  fit["correct_calls"] / fit["requested"], fit["correct_calls"] / fit["requested_calls"]]
        detail = f'{trial["correct_calls"]} / 69 · {trial["baseline_fires"]} / 129'
        points.append(row(key, values, detail=detail, label=label))
    return {"id": "confidence", "label": "Cue selection", "rows": points,
            "metrics": ["Marked · hits", "Unmarked · alerts ↓", "Fit · hits", "Fit · precision"]}


def word_delivery(ivie, packet):
    paired = ivie["paired"]
    if (paired["n"], paired["groups"], ivie["scope"]) != (13, 7, "ivie_spontaneous_reused"):
        raise ValueError("Expected the fixed IViE recording set")
    systems = (("new", "V6 · 232 h"), ("original", "V6 · 157 h"), ("timing", "Timing only"),
               ("duration", "Duration"), ("shifted", "Shifted voice"))
    comparison = []
    for key, label in systems:
        value = paired["models"][key]
        comparison.append(row(key, [value["macro"]], label=label) | {"control": key != "new",
            "paired": [value["delta_ci95"]]})
    clocks = [packet["clocks"][key] for key in ("bounded_whisper_base.en", "cached_ctc")]
    names = (("acoustic", "V6 · 232 h"), ("timing", "Timing only"), ("length", "Duration"), ("rotated", "Rotated score"))
    for key, data in zip((1862, 1416), clocks, strict=True):
        files = data["recordings"]
        if (set(files) != set(ivie["coverage"]) or sum(r["scored"] for r in files.values()) != key
                or sum(r["marked"] for r in files.values()) != 737):
            raise ValueError("Missing note alignment data")
        selected = data["profiles"]["expanded"]
        outputs = [r["emitted"]["expanded"] for r in files.values()]
        if sum(o["n"] for o in outputs) != selected["n"] or selected["n"] <= 0:
            raise ValueError("Wrong number of selected spans")
        for name, _ in names:
            if sum(o[name]["hits"] for o in outputs) != selected["counts"][name]["hits"]:
                raise ValueError("Wrong number of hits")
    ap, precision = [], []
    for name, label in names:
        per_clock = [d["word_ap"]["models"][name] for d in clocks]
        counts = [d["profiles"]["expanded"] for d in clocks]
        ap.append(row(name, [p["macro"] for p in per_clock], label=label) | {"control": name != "acoustic",
            "paired": [p["delta_ci95"] for p in per_clock]})
        precision.append(row(name, [p["counts"][name]["hits"] / p["n"] for p in counts], label=label)
                         | {"control": name != "acoustic"})
    return [
        {"id": "word_compare", "label": "Word stress", "metrics": ["AP · CTC"], "unit": "ap",
         "baseline": "original", "rows": comparison},
        {"id": "word_packet", "label": "Packed words", "metrics": ["Whisper AP", "CTC AP"], "unit": "ap",
         "baseline": "timing", "rows": ap},
        {"id": "word_highlight", "label": "Selected spans", "metrics": [f"{l} · {d['profiles']['expanded']['n']}"
          for l, d in zip(("Whisper", "CTC"), clocks, strict=True)], "baseline": "timing", "rows": precision},
    ]


def isolated_memory(study):
    from statistics import median

    info = study["summary"]
    if info["passed"] or not info["exact"] or not info["memory"] or info["unique_recordings"] != 1:
        raise ValueError("Unexpected isolated-worker outcome")
    rows = []
    for name, key, label in (("A", "baseline", "In process"), ("B", "bounded", "Isolated ASR")):
        values = []
        for duration, scope in ((0, "full"), (600, "prefix")):
            group = [r for r in study["launches"] if r["duration"] == duration and r["arm"] == name]
            frozen = info["identities"][str(duration)]
            if len(group) != 2 or any(r[k] != v for r in group for k, v in frozen.items()):
                raise ValueError("Incomplete paired worker evidence")
            rss = median(r["guard"]["sum_rss_bytes"] for r in group) / 2**20
            if abs(rss - info[scope][key + "_median"]["simultaneous_peak_mib"]) > 1e-5:
                raise ValueError("Inconsistent process memory reading")
            values.append(rss)
        rows.append({"id": key, "label": label, "values": values, "intervals": [None, None],
                     "detail": label, "control": key == "baseline"})
    return {"id": "new_memory", "metrics": ["19 min ↓", "First 10 min ↓"], "label": "ASR process",
            "unit": "mib", "rows": rows, "baseline": "baseline"}


def note_resources(study):
    from statistics import median

    launches = study["launches"]
    info = study["summary"]
    if len(launches) != 12 or not info["passed"] or info["unique_recordings"] != 1:
        raise ValueError("Expected six matched note comparisons on one recording")
    for i in range(0, len(launches), 2):
        a, b = launches[i:i + 2]
        if a["duration"] != b["duration"] or {a["arm"], b["arm"]} != {"A", "B"}:
            raise ValueError("Missing paired note run")
    for run in launches:
        expected = info["identities"][str(run["duration"])]
        if any(run[key] != expected[key] for key in ("files", "mel", "transcript", "word_count")):
            raise ValueError("Inconsistent note outputs")
    rss, elapsed = [], []
    for arm, name, label in (("A", "baseline", "Full spectrogram"), ("B", "bounded", "Chunked features")):
        peaks, times = [], []
        for duration, scope in ((0, "full"), (600, "prefix")):
            group = [r for r in launches if r["arm"] == arm and r["duration"] == duration]
            if len(group) != (4 if scope == "full" else 2):
                raise ValueError("Missing one or more note trials")
            peaks.append(median(r["stages"]["finish"][1] / 2**20 for r in group))
            times.append(median(r["guard"]["elapsed_s"] for r in group))
            record = info[scope][name + "_median"]
            if any(abs(a - b) > 1e-6 for a, b in ((peaks[-1], record["peak_mib"]), (times[-1], record["wall_s"]))):
                raise ValueError("Note measurements disagree with saved medians")
        model = {"id": name, "label": label, "control": arm == "A", "intervals": [None, None], "detail": label}
        rss.append(model | {"values": peaks})
        elapsed.append(model | {"values": times})
    common = {"metrics": ["19 min ↓", "First 10 min ↓"], "baseline": "baseline"}
    return [
        common | {"id": "note_rss", "label": "Peak memory", "unit": "mib", "rows": rss},
        common | {"id": "note_wall", "label": "Elapsed time", "unit": "seconds", "rows": elapsed},
    ]


def long_sections(data):
    ids = {"turn": "Full history", "cap128": "Trim after 10.24 s",
           "rolling": "1.28 s stride", "stride32": "2.56 s stride"}
    meetings = data["meetings"]
    if (data["seconds"] != 600 or data["split"] != "validation" or data["threads"] != 1 or len(meetings) != 5
            or len({m["team"] for m in meetings}) != 5 or len({m["meeting"] for m in meetings}) != 5):
        raise ValueError("Expected five independent ten-minute development trials")
    results, timing = [], []
    for key, label in ids.items():
        values = [m["modes"][key] for m in meetings]
        if not all(v["ticks"] == 7500 and v["tokens"] == 7498 for v in values):
            raise ValueError("Different input length or delay")
        events = []
        for event in ("filled_pause", "word_end", "overlap", "laugh"):
            scores = [v["events"][event]["ap"] for v in values if v["events"][event]["ap"] is not None]
            events.append(sum(scores) / len(scores) if scores else None)
        results.append(row(key, events, label=label))
        durations = [(v["compute_ms"] - v["readout_ms"]) / 1000 for v in values]
        if any(t <= 0 or not math.isfinite(t) for t in durations):
            raise ValueError("Missing streaming times")
        size = max(v["max_state_bytes"] for v in values) / 1e6
        timing.append({"id": key, "label": label, "values": [sum(durations) / 5, *durations],
                       "intervals": [None] * 6, "control": key == "turn",
                       "detail": f"{label} · {size:.2f} MB max state"})
    return [
        {"id": "long", "label": "Long notes", "rows": results, "unit": "ap",
         "metrics": ["Filled pause", "Word end", "Overlap", "Laughter"]},
        {"id": "note_speed", "label": "Note speed", "rows": timing, "unit": "seconds",
         "metrics": ["Mean ↓", *(m["meeting"] + " ↓" for m in meetings)]},
    ]


def listener_sections(doc):
    retained = read("pragsim_protocol")["retained"]
    data = doc["sessions"]
    splits = ["EN2", "EN1", "ES"]
    labels = ["English 2", "English 1", "Spanish"]
    readers = {"EN1": 187, "EN2": 197, "ES": 200}
    alias = {"seconds": "Duration", "frames": "Acoustics", "v5": "v5"}

    def compare(identifier, title, metrics, entries, matched=False):
        field = "accuracy" if matched else "pearson"
        rows = []
        for name in dict.fromkeys(k for entry in entries for k in entry):
            results = [entry.get(name, {}) for entry in entries]
            line = row(name, [v.get(field) for v in results], [v.get("ci95") for v in results],
                       label=alias.get(name), signed=not matched)
            line["paired"] = [v.get("vs_v5_ci95") for v in results]
            line["control"] = name in alias
            rows.append(line)
        return {"id": identifier, "label": title, "rows": rows, "metrics": metrics,
                "unit": "percent" if matched else "correlation"}

    def gather(session, scoring, group):
        sample = data[session][scoring][group]
        count = readers[session] if group == "human" else retained[session]
        if (sample["n"] != count or data[session]["n"] != retained[session]
                or {"v5", "medium232"} - sample["models"].keys()):
            raise ValueError("Wrong listener subset")
        return sample["models"]

    modes = ["cosine", "uniform", "shuffled"]
    paired = [doc["matched"][m] for m in modes]
    if doc["ratings"] != 5147 or any(r["pairs"] != 41 or r["vote_for_imitation"] != 37 for r in paired):
        raise ValueError("Changed listener trials")
    return [
        compare("prag", "All readings", labels + [f"320 ms · {s}" for s in labels] + [f"Shuffled · {s}" for s in labels],
                [gather(k, mode, "all") for mode in modes for k in splits]),
        compare("prag_human", "Human voices", labels, [gather(k, "cosine", "human") for k in splits]),
        compare("prag_pair", "Same speaker", ["80 ms", "320 ms", "Shuffled"],
                [r["models"] for r in paired], matched=True),
        compare("prag_transfer", "Fitted scores", ["English 2", "Spanish", "English 2 · human", "Spanish · human"],
                [gather(k, "fit", group) for group in ("all", "human") for k in ("EN2", "ES")]),
    ]


def continuation_sections():
    root = ROOT.parent / "reasoning"
    lock = (root / "stress_epd_lock.json").read_bytes()
    report = (root / "stress_epd_readout.json").read_bytes()
    verdict = json.loads((root / "stress_epd_verdict.json").read_text())
    data = json.loads(report)
    arms = ["incremental", "raw", "reference"]
    records = read("epd_reference")["outputs"] | read("epd_recognized")["outputs"]
    if (data["prediction_lock"] != hashlib.sha256(lock).hexdigest()
            or verdict["readout"] != hashlib.sha256(report).hexdigest()
            or not verdict["identical_asr_surfaces"]
            or json.loads(lock)["inputs"] != {arm: records[arm]["sha256"] for arm in arms}):
        raise ValueError("Unmatched continuation predictions")
    methods = {"neutral": "Text only", "randomized": "Random focus", "other": "Swapped audio",
               "position": "Position", "peak": "Peak only", "contrast": "Contrast rule"}
    trials = []
    pairs = []
    for key, label in methods.items():
        rows = [data[arm]["methods"][key] for arm in arms]
        trials.append(row(key, [r["accuracy"] for r in rows], label=label))
        if key != "randomized":
            for r in rows:
                if (r["n"] != 550 or r["pairs"] != 275 or r["both_right"] > r["both_decided"]
                        or not math.isclose(r["accuracy"], (r["correct"] + (550 - r["answered"]) / 2) / 550)):
                    raise ValueError("Wrong abstention accounting or unpaired clauses")
            pairs.append(row(key, [r["both_right"] / 275 for r in rows], label=label))
    lifts = []
    for key, prefix, suffix, label in [("words", "", "", "ASR words"),
                                        ("projected", "projected_", "_projected", "Mapped to reference")]:
        d = data[prefix + "incremental_minus_raw"]
        scores = [data[arm + suffix]["methods"]["contrast"]["accuracy"] for arm in arms[:2]]
        if d["clusters"] != 46 or not math.isclose(d["delta"], scores[0] - scores[1]):
            raise ValueError("Incorrect paired timing contrast")
        lifts.append(row(key, [d["delta"]], [d["ci95"]], label=label, signed=True))
    metrics = ["Aligned Whisper", "Raw Whisper", "Reference text"]
    return [
        {"id": "epd", "label": "Which ending?", "rows": trials, "metrics": metrics, "baseline": "neutral"},
        {"id": "epd_both", "label": "Both correct", "rows": pairs, "metrics": metrics},
        {"id": "epd_delta", "label": "Timing gain", "rows": lifts, "metrics": ["Paired gain"], "unit": "pp"},
    ]


def control_sections(doc):
    systems = read("pragsim_controls_protocol")["systems"]
    panels = []
    for key, title, choices in [
        ("prag_adjust", "Within condition", [("cosine", "Human"), ("uniform", "320 ms"),
                                             ("ridge_train_human_only", "Fit on humans")]),
        ("prag_swap", "Source swap", [("shuffled", "Swapped"), ("cosine", "Matched")]),
    ]:
        labels, sources = [], []
        for session, count, label in [("EN2", 197, "English 2"), ("ES", 200, "Spanish")]:
            human = doc["sessions"][session]["human"]
            if human["n"] != count:
                raise ValueError("Different human listener sample")
            for mode, group in choices:
                labels.append(label + " · " + group)
                sources.append(human[mode])
        rows = []
        for name in systems:
            series = [entry[name] for entry in sources]
            entry = row(name, [r["partial_r"] for r in series], [r["ci95"] for r in series],
                        label="Acoustics" if name == "frames" else None, signed=True)
            entry["paired"] = [r["vs_v5_ci95"] for r in series]
            rows.append(entry)
        panels.append({"id": key, "label": title, "rows": rows, "metrics": labels, "unit": "correlation"})
    return panels


def timing_sections(doc):
    names = {"raw": "Whisper base.en", "teacher": "Wav2Vec2 CTC", "student": "v6 timing head"}
    scores, times = [], []
    reference = doc["stress"]["raw"]
    for key, title in names.items():
        item = doc["stress"][key]
        if (item["clips"], item["pairs"], item["reference_words"]) != (218, 99, 1444) or any(
            item[k] != reference[k] for k in ("word_edits", "asr_exact", "word_error_rate")
        ):
            raise ValueError("Expected identical transcripts across timing systems")
        values = [item["first_max"], item["top1_accuracy"], item["pair_both_peaks_correct"] / item["pairs"],
                  item["called"] / item["clips"], item["conditional"]]
        scores.append(row(key, values, label=title, detail=f'{title} · {item["called"]} / {item["clips"]} above threshold'))
        if key != "raw":
            values = doc["teacher_cached_ms" if key == "teacher" else "student_ms"]
            if len(values) != 2 or not 0 < values[0] <= values[1] < math.inf:
                raise ValueError("Missing timing data")
            times.append({"id": key, "label": title, "values": values, "intervals": [None, None], "control": key == "teacher"})
    return [
        {"id": "clock_speed", "label": "Time to align", "rows": times, "unit": "ms", "metrics": ["p50 ↓", "p95 ↓"]},
        {"id": "clock", "label": "Stressed word", "rows": scores,
         "metrics": ["First peak", "Ties split", "Both readings", "Coverage", "When issued"]},
    ]


def packet_section(doc):
    meetings = doc["meetings"]
    if (doc["seconds"], doc["split"], doc["words"], len(meetings)) != (600, "validation", "ami_reference", 5):
        raise ValueError("Unexpected meeting windows")
    events = ("filled_pause", "word_end", "overlap", "laugh", "reparans")
    values = {"continuous": [], "byte_only": []}
    for event in events:
        scores = {k: [] for k in values}
        for meeting in meetings:
            pair = [meeting[k][event] for k in values]
            if any(pair[0][field] != pair[1][field] for field in ("ticks", "positives")):
                raise ValueError("Mismatched event labels")
            if (pair[0]["ap"] is None) != (pair[1]["ap"] is None):
                raise ValueError("Different event support")
            if pair[0]["ap"] is not None:
                for k in values:
                    scores[k].append(meeting[k][event]["ap"])
        for k, results in scores.items():
            values[k].append(sum(results) / len(results) if results else None)
    return {"id": "note_bytes", "label": "Packet replay", "unit": "ap",
            "rows": [row("continuous", values["continuous"], label="Continuous"),
                     row("byte_only", values["byte_only"], label="Decoded IDs")],
            "metrics": ["Filled pause", "Word end", "Overlap", "Laughter", "Repair · 1 meeting"]}


def packed_section(doc):
    rows = []
    for context, name in (("turn", "Full turn"), ("note", "Bounded")):
        for timing, clock in (("native", "Whisper"), ("spoken", "Numbers"), ("ctc", "CTC")):
            entry = doc["results"][context][timing]
            metrics, info = entry["all"], entry["packet"]
            if ([metrics[f] for f in ("count", "decisive", "ties")] != [860, 415, 445]
                    or info["utterances"] != 198 or info["words"] != 1652 or info["max_error"] > 1e-5):
                raise ValueError("Incomplete decoded focus coverage")
            rows.append(row(f"{context}_{timing}", [metrics[k] for k in ("balanced", "non_tie", "tie")] +
                            [metrics["covered"] / metrics["count"]], label=f"{name} · {clock}"))
    return {"id": "packed", "label": "Whisper + bytes", "rows": rows,
            "metrics": ["Balanced", "Distinct", "Tie", "Coverage"]}


def release_transfer(data):
    labels = {"guided_medium232_29": "10M · streamed", "guided_medium232": "10M · refit",
              "scale232": "18M · refit", "joint": "18M · joint"}
    if data["wide"]:
        labels.update(continued="18M · continued", wide="72M · wide")
    if set(labels) != set(data["models"]):
        raise ValueError("Missing frozen actor controls")
    rows = []
    for key, name in labels.items():
        m = data["models"][key]["metrics"]
        scores = [m["actor_raw"]["acted"], m["acted"], m["listener"], m["neutral_fp"]]
        if ([s["n"] for s in scores[:3]] != [1776, 1776, 991]
                or [s["speakers"] for s in scores[:3]] != [23, 23, 18]):
            raise ValueError("Mismatched actor or listener cohorts")
        rows.append(row(key, [s["mean"] for s in scores],
                        [[s["lo"], s["hi"]] for s in scores], label=name))
        rows[-1]["control"] = key == "guided_medium232_29"
    return {"id": "release_transfer", "label": "Affect readouts", "rows": rows,
            "metrics": ["Actor · raw", "Actor · calibrated", "Listener", "Neutral false alarms ↓"]}


def prefix_panel(data):
    scores = data["metrics"]
    n, valid = scores["n"], scores["nonempty_pairs"]
    if data["pilot"] or (n, valid, data["prefix_tokens"]) != (32, 24, 143):
        raise ValueError("Unexpected revised prompt cohort")
    rows = []
    for name, title in (("cold", "Full prefill"), ("restore", "Restore prefix")):
        arm = scores["arms"][name]
        times = [arm[k] for k in ("median_ttft_ms", "median_total_ms")]
        if not 0 < times[0] < times[1] < math.inf or arm["empty"] != n - valid:
            raise ValueError("Incomplete latency data")
        rows.append({"id": name, "label": title, "values": times, "intervals": [None, None],
                     "control": name == "cold", "detail": f'{arm["empty"]} empty · {n} requests'})
    return {"id": "revision_cache", "label": "Revised speech", "unit": "ms", "rows": rows,
            "metrics": ["First token ↓", "Total time ↓"]}


def eq_panels(report, options, audit):
    if (report["candidate"] != ["joint", "situated"] or report["baseline"] != ["v5", "situated"]
            or report["trajectory"]["n"] != 2265 or report["prediction_lock"] != audit["predictions"]):
        raise ValueError("Changed SpeechEQ population or candidates")
    reference = options["evaluation"]["reference"]
    keys = ["trajectory", "turn4", "turn6"]
    metrics = ["Both correct", "Turn 4", "Turn 6"]

    def series(model, name, label):
        stats = report["scores"][model][name]
        if (stats["dialogues"] != 2265 or len(stats["seed_hits"]) != 3 or
                not math.isclose(sum(stats["seed_hits"]) / (3 * 2265), stats["trajectory"])):
            raise ValueError("Inconsistent SpeechEQ predictions")
        detail = "3 orders" if stats["order_sensitive"] else f'{stats["seed_hits"][0]:,} / 2,265'
        return row(model if name == "situated" else name, [stats[k] for k in keys], label=label, detail=detail)

    primary = [series(model, "situated", label) for model, label in [
        ("joint", "18M"), ("partial9", "10M"), ("v5", "v5"), ("acoustic_frames", "Acoustics")]]
    controls = [series(model, name, label) for model, name, label in [
        ("joint", "calm", "Lower arousal"), ("joint", "warm_calm", "Warmer + calmer"),
        ("probes", "longer", "Longer clip"), ("joint", "steady", "Match own voice"),
        ("joint", "situated", "Context rule"), ("joint", "borrowed", "Swapped context"),
        ("joint", "rapport", "Mirror user"), ("joint", "reversed", "Reverse rule")]]
    differences = []
    for arm, label, comparison in [
        ("v5", "vs v5", report["trajectory"]), ("partial9", "vs 10M", report["controls"]["partial9/situated"]),
        ("borrowed", "vs swapped context", report["controls"]["joint/borrowed"]),
        ("duration", "vs longer clip", audit["contrasts"]["duration"]),
        ("calm", "vs lower arousal", audit["contrasts"]["calm"]),
    ]:
        differences.append(row(arm, [comparison["delta"]], [comparison["interval95"]],
                               label=label, detail=f'+{comparison["wins"]} · −{comparison["losses"]}', signed=True))
    paper = [row(name, [reference[name][i] for i in (2, 0, 1)], label=label, detail="Table 2") for name, label in [
        ("qwen3_omni_30b", "Qwen3-Omni 30B"), ("emodes_qwen3_30b", "Qwen3 · descriptive"),
        ("emonum_qwen3_30b", "Qwen3 · numeric")]]
    paper.append(series("joint", "situated", "Local · 18M"))
    contrast = audit["conditions"]["calm"]
    if (contrast["unstable"] or
            sum(contrast[key]["calm"]["n"] for key in ("same", "opposite")) != 4530):
        raise ValueError("Check the arousal split")
    directions = [row(name, [contrast[k][name]["turn_accuracy"] for k in ("same", "opposite", "balanced")],
                      label=label) for name, label in [
        ("calm", "Lower arousal"), ("duration", "Longer clip"), ("situated", "18M"),
        ("steady", "Match own voice"), ("partial9", "10M"), ("v5", "v5"), ("borrowed", "Swapped context")]]
    return [
        {"id": "seq_primary", "label": "Two decisions", "metrics": metrics, "rows": primary},
        {"id": "seq_ablate", "label": "Shortcuts", "metrics": metrics, "rows": controls},
        {"id": "seq_deltas", "label": "18M gain", "metrics": ["Both correct"], "unit": "pp", "rows": differences},
        {"id": "seq_direction", "label": "Arousal split", "metrics": ["Lower · 3,728", "Higher · 802", "Balanced"], "rows": directions},
        {"id": "seq_paper", "label": "Paper reference", "metrics": metrics, "rows": paper},
    ]


def overlap_panel(wave, audit):
    rows = []
    for tag, label, score in [
        ("all", "All questions", wave["all"]),
        ("train", "Drop train matches", audit["without_train_dev"]),
        ("detected", "Drop all matches", audit["without_detected"]),
        ("broad", "Drop all candidates", audit["without_prefilter"]),
        ("task", "Drop affected tasks", audit["without_affected_tasks"]),
        ("vocal", "No vocal affect", wave["omit_all_vocal_affect"]),
    ]:
        arms, n = score["arms"], score["n"]
        if not all(math.isclose(x["accuracy"], x["correct"] / n) for x in arms.values()):
            raise ValueError("Overlapping clip exclusion totals differ")
        rows.append(row(tag, [arms[key]["accuracy"] for key in ("primary", "baseline")], label=label, detail=f"{n:,} questions"))
    return {"id": "ears_overlap", "label": "Audio reuse", "metrics": ["10M route", "v5 route"], "rows": rows}


def instruction_panels(doc):
    group = doc["held"]["blind"]
    n = group["pairs"]
    if (doc["primary"], doc["condition"], doc["contender"], doc["comparator"], n) != (
        "blind", "shared", "guided_hand", "hand", 120
    ):
        raise ValueError("Unexpected instruction comparison")
    arms = [("guided_hand", "10M + cues"), ("hand", "Hand-built cues"), ("timing", "Timing"),
            ("v5", "v5 + timing"), ("guided", "10M + timing"), ("front", "Input + timing"),
            ("exchange_clock", "Swap timing"), ("exchange_rest", "Swap other cues"), ("words", "Words only")]
    conditions = [group["conditions"][key] for key in ("shared", "recognized")]
    for c in conditions:
        if c["columns"] != ["both", "order", "correct", "coverage", "tie"]:
            raise ValueError("Unexpected action columns")
    both, ordering = [], []
    for key, name in arms:
        rows = [c["arms"][key] for c in conditions]
        for b, r, hits, valid, ties in rows:
            if not (0 <= b <= valid <= n and 0 <= ties <= valid and ties / 2 <= r <= valid - ties / 2
                    and 2 * b <= hits <= b + n):
                raise ValueError("Inconsistent instruction support")
        detail = f"{n} pairs · {rows[1][3]} aligned after ASR"
        for output, index in ((both, 0), (ordering, 1)):
            item = row(key, [values[index] / n for values in rows], label=name, detail=detail)
            output.append(item | {"control": key != doc["contender"]})
    return [{"id": key, "label": title, "rows": rows, "baseline": doc["comparator"],
             "metrics": ["Given words", "Recognized words"]}
            for key, title, rows in (("iud_both", "Both actions", both), ("iud_order", "Action ranking", ordering))]


def spoken_qa_panels(result):
    primary, strata, review = [], [], []
    n, exact = result["asr"]["n"], result["asr"]["exact"]
    questions = result["delivery"]["distinct_questions"]
    if (n, exact, questions) != (108, 68, 36):
        raise ValueError("Unexpected SD-QA population")
    groups = result["strata"]["asr"]
    for arm, label in (("guarded", "Full voice cues"), ("text", "Transcript"), ("compact", "Compact cues")):
        item = result["arms"][arm]
        pieces = [groups[k][arm] for k in ("exact", "edited")]
        if (item["n"] != n or [p["n"] for p in pieces] != [exact, n - exact]
                or sum(p["first_hit"] for p in pieces) != item["first_hit"]
                or sum(item["review_" + k] for k in "CWODAE") != n):
            raise ValueError("Inconsistent speech QA scores")
        primary.append(row(arm, [item["first_hit"] / n], label=label,
                           detail=f'{item["first_hit"]}/{n} · {questions} questions'))
        strata.append(row(arm, [p["first_hit"] / p["n"] for p in pieces], label=label,
                          detail=" · ".join(f'{p["first_hit"]}/{p["n"]}' for p in pieces)))
        review.append(row(arm, [item["review_" + k] / n for k in "CDW"], label=label,
                          detail=f'{n} clips · agent review'))
    return [
        {"id": "vqa_first", "label": "Spoken QA", "rows": primary, "metrics": ["First answer hit"]},
        {"id": "vqa_asr", "label": "Transcript errors", "rows": strata, "metrics": ["Exact ASR", "ASR edits"]},
        {"id": "vqa_blind", "label": "Answer quality", "rows": review,
         "metrics": ["Correct", "Echo / clarify", "On-topic error"]},
    ]


def asr_panels(data, cohort):
    n, words, brief_n, brief_words = {"ami": (99, 1612, 20, 32), "map": (96, 1773, 48, 71)}[cohort]
    dataset = {"ami": "AMI", "map": "Map Task"}[cohort]
    names = {"live": "Whisper · 1 thread", "default": "Whisper · default", "gamma_text": "Stream + 10M clock"}
    clocks, quality, short, costs = [], [], [], []
    for key, label in names.items():
        system = data["systems"][key]
        main = system["main"]
        brief = system["brief"]["counts"]
        combined = system["all"]
        counts = main["counts"]
        clock = main["ms"]
        if (counts["n"], counts["ref"], brief["n"], brief["ref"]) != (n, words, brief_n, brief_words):
            raise ValueError("Changed main or brief clip set")
        if (combined["counts"]["n"] != n + brief_n or combined["counts"]["ref"] != words + brief_words
                or combined["counts"]["edits"] != counts["edits"] + brief["edits"]):
            raise ValueError("Missing, repeated or mismatched clips")
        timing = [clock[which][q] for which in ("ready", "final_from_lexical_end") for q in ("median", "p95")]
        if (not 0 <= timing[0] <= timing[1] or any(not math.isclose(v - u, 160, abs_tol=.001)
                                                   for u, v in zip(timing[:2], timing[2:], strict=True))):
            raise ValueError("Shifted clock origin")
        aggregate = [combined["ms"][metric]["total"] / 1000 for metric in ("cpu", "service")]
        if not all(math.isfinite(x) and x > 0 for x in aggregate):
            raise ValueError("Invalid ASR resources")
        base = {"id": key, "label": label, "control": key != "gamma_text"}
        clocks.append(base | {"values": timing, "intervals": [None] * 4,
                              "detail": f"{n} main excerpts · last word + 160 ms to cutoff"})
        costs.append(base | {"values": aggregate, "intervals": [None] * 2,
                             "detail": f'{n + brief_n} clips · {combined["audio_s"]:.1f} s of input'})
        quality.append(row(key, [counts["edits"] / words, counts["both"] / words,
                                counts["filler_hits"] / counts["fillers"] if counts["fillers"] else None,
                                counts["short_hits"] / counts["short"] if counts["short"] else None],
                           detail=f'{counts["edits"]} edits · {counts["both"]}/{words} words timed', label=label))
        short.append(row(key, [brief["edits"] / brief_words, brief["exact"] / brief_n],
                         detail=f'{brief["edits"]} edits · {brief["exact"]}/{brief_n} exact', label=label))
        quality[-1]["control"] = short[-1]["control"] = base["control"]
    return [
        {"id": cohort + "_asr_time", "label": dataset + " · time", "rows": clocks, "unit": "ms",
         "metrics": ["Cutoff p50 ↓", "Cutoff p95 ↓", "Last word p50 ↓", "Last word p95 ↓"]},
        {"id": cohort + "_asr_accuracy", "label": dataset + " · words", "rows": quality,
         "metrics": ["Word error ↓", "Both ends ±80 ms", "Fillers", "Short words"]},
        {"id": cohort + "_asr_brief", "label": dataset + " · brief", "rows": short,
         "metrics": ["Word error ↓", "Normalized exact"]},
        {"id": cohort + "_asr_cost", "label": dataset + " · CPU", "rows": costs, "unit": "seconds",
         "metrics": ["CPU time ↓", "Active wall time ↓"]},
    ]


def delivery_panels(doc, plan):
    focus, voice = (doc["parts"][k] for k in ("focus", "voice"))
    all_tasks = {**focus["tasks"], **voice["tasks"]}
    combined = doc["all"]
    if (combined["n"], combined["groups"]) != (1200, 1186):
        raise ValueError("Changed EARS Delivery support")
    labels = {"primary": "10M + decoders", "baseline": "v5 + basic cues", "shuffled": "Shuffled audio",
              "silent": "Random draw"}
    if set(combined["arms"]) != set(labels):
        raise ValueError("Changed comparison arms")
    for group, counts in plan["counts"].items():
        group_result = doc["sets"][group]
        if group_result["n"] != 400 or any(all_tasks[k]["n"] != n for k, n in counts.items()):
            raise ValueError("Changed question counts")
        for arm in labels:
            if sum(all_tasks[k]["arms"][arm]["correct"] for k in counts) != group_result["arms"][arm]["correct"]:
                raise ValueError("Inconsistent task totals")
    for name, part in doc["parts"].items():
        if set(part["tasks"]) != set(plan["parts"][name]) or part["summary"]["n"] != 600:
            raise ValueError("Changed decoder tasks")
    levels, parts, deltas = [], [], []
    for arm, label in labels.items():
        score = combined["arms"][arm]
        correct = [doc["sets"][k]["arms"][arm]["correct"] for k in ("compare_delivery", "prosody", "vocal_affect")]
        if score["correct"] != sum(correct) or not math.isclose(score["accuracy"], sum(correct) / 1200):
            raise ValueError("Inconsistent delivery totals")
        levels.append(row(arm, [score["accuracy"]], label=label, detail=f'{sum(correct)}/1200'))
        parts.append(row(arm, [v / 400 for v in correct], label=label, detail=" · ".join(map(str, correct))))
        if arm != "primary":
            comparison = combined["primary_minus"][arm]
            won, lost = comparison["improved"], comparison["lost"]
            if won - lost != combined["arms"]["primary"]["correct"] - score["correct"]:
                raise ValueError("Changed paired ledger")
            deltas.append(row(arm, [comparison["delta"]], [comparison["ci95"]], f"+{won} · −{lost}",
                              label="vs " + label, signed=True))
    levels.append(row("uniform", [combined["chance"]], label="Expected chance", detail="By option count"))
    for arm, label, value in [("omni", "Qwen3-Omni · 30B", .596), ("decibel", "Decibel · 30B", .641),
                              ("dcn", "Dialog-DCN-1 · 7B", .956), ("dcn_moe", "Dialog-DCN-1 · 30B", .963)]:
        levels.append(row(arm, [value], label=label, detail="Published · PolyAI"))
    result = [
        {"id": "ears_all", "label": "Delivery", "metrics": ["All 1,200"], "rows": levels},
        {"id": "ears_sets", "label": "Breakdown", "metrics": ["Comparisons", "Prosody", "Vocal affect"], "rows": parts},
        {"id": "ears_delta", "label": "Paired effect", "unit": "pp", "metrics": ["Difference"], "rows": deltas},
    ]
    for part, code, name, names in [
        (voice, "voice", "Voice · model", {"energy": "Energy", "acoustics": "Acoustics", "baseline": "v5",
         "primary": "10M", "scale": "18M · original", "adapted": "18M · adapted", "stack": "Mean of four"}),
        (focus, "focus", "Focus · model", {"lexical": "Words only", "energy": "Energy", "baseline": "Basic cues",
         "acoustic": "Full acoustics", "gamma": "10M focus", "timing": "Timing", "matched_timing": "Timing + acoustics",
         "primary": "10M + acoustics", "shifted": "Shifted emphasis", "tick_primary": "10M · tick timing",
         "tick_matched_timing": "Timing · tick"})]:
        scores = part["summary"]["arms"]
        values = [row(k, [scores[k]["accuracy"]], label=v, detail=f'{scores[k]["correct"]}/600') for k, v in names.items()]
        result.append({"id": "ears_" + code, "label": name, "metrics": ["All 600"], "rows": values})
    for part, code, label, names, control in [
        (voice, "affect", "Voice · task", ["Style pair", "Emotion", "Sounds like", "Effort", "Sarcasm",
                                         "Sarcastic", "Rate", "Hesitation", "Whisper"], "v5"),
        (focus, "tasks", "Focus · task", ["Emphasis pair", "Focus", "In context", "Correction", "List ended",
                                         "Stress", "Question"], "Basic cues")]:
        values = []
        for name, display in zip(plan["parts"]["voice" if part is voice else "focus"], names, strict=True):
            item = part["tasks"][name]
            values.append(row(name, [item["arms"][k]["accuracy"] for k in ("baseline", "primary")] + [item["chance"]],
                              label=display, detail=f'{item["arms"]["primary"]["correct"]}/{item["n"]} · 10M route'))
        result.append({"id": "ears_" + code, "label": label, "metrics": [control, "10M route", "Chance"], "rows": values})
    return result


def style_panels(report):
    if (len(report["actors"]) != 4 or sum(report["actors"].values()) != 1113
            or any(k % 7 for k in report["actors"].values())):
        raise ValueError("Invalid style support")
    styles, comparisons = [], []
    labels = {"energy": "Energy", "causal42": "Acoustics", "v5": "v5", "small": "10M · selected",
              "large": "18M · original", "joint": "18M · adapted"}
    for arm, label in labels.items():
        items = report["arms"][arm]["expressions"]
        single, pair, tie = [items[k] for k in ("matched_seven", "within_actor", "repeat_style")]
        if [x["n"] for x in (single, pair, tie)] != [1113, 1908, 3816]:
            raise ValueError("Invalid comparison support")
        styles.append(row(arm, [single["correct"] / single["n"]], label=label,
                          detail=f'{single["correct"]}/{single["n"]} · 7 styles'))
        comparisons.append(row(arm, [x["correct"] / x["n"] for x in (pair, tie)], label=label,
                               detail=" · ".join(f'{x["correct"]}/{x["n"]}' for x in (pair, tie))))
    return [
        {"id": "delivery_expresso", "label": "Expresso · style", "metrics": ["Held actor"], "rows": styles},
        {"id": "delivery_pairs", "label": "Expresso · pairs", "metrics": ["Matched words", "True ties"],
         "rows": comparisons},
    ]


def language_panels(corpora, spec):
    labels = {"duration_rms": "Duration + level", "causal42": "Acoustics", "v5": "v5",
              "guided_medium232": "10M · selected", "joint": "18M · adapted", "continued": "18M · extended",
              "wide": "72M · extended", "emotion2vec_base": "emotion2vec · local"}
    sizes = spec["archives"]
    seeds = sorted(spec["folds"]["seeds"])
    names = corpora["emodb"]["clip"]["models"].keys()
    if names != labels.keys() and names != (labels.keys() - {"wide", "continued"}):
        raise ValueError("Missing model support")
    results, transfer = [], {k: [] for k in labels if k in names}
    for name, other, idx, label in (("emodb", "urdu", "language_de", "German"), ("urdu", "emodb", "language_ur", "Urdu")):
        group, paper = [], [row("published", [spec["published_pct"][name][k] / 100 for k in PAPER_METRICS],
                                label="Ma et al.", detail="Published · Tables 3–4")]
        for arm, direction in transfer.items():
            values = []
            for mode in ("speaker", "clip", "transfer"):
                models = corpora[name][mode]["models"]
                if models.keys() != names:
                    raise ValueError("Different model support")
                stats = models[arm]
                cross = mode == "transfer"
                target = sizes[other if cross else name]
                n = sum(target["per_class"][:spec["transfer"]["classes"]]) if cross else target["n"]
                if (stats["clips"] != n or stats["speakers"] != target["speakers"]
                        or sorted(t["seed"] for t in stats["repeats"]) != seeds):
                    raise ValueError("Unexpected language support")
                if cross:
                    direction.append(stats["ensemble"]["WA"])
                else:
                    scores = stats["overall"]
                    if any(not math.isclose(sum(r[k] for r in stats["repeats"]) / len(seeds), scores[k])
                           for k in PAPER_METRICS):
                        raise ValueError("Invalid pooled score")
                    values.append(scores["WA"])
                    if mode == "clip":
                        paper.append(row(arm, [scores[k] for k in PAPER_METRICS], label=labels[arm],
                                         detail=f'{n} clips · 5 runs'))
            group.append(row(arm, values, label=labels[arm], detail=f'{sizes[name]["speakers"]} speaker IDs'))
        results.extend([
            {"id": idx, "label": label + " · splits", "metrics": ["Held speaker", "Random clips"], "rows": group},
            {"id": idx + "_paper", "label": label + " · paper", "metrics": PAPER_METRICS, "rows": paper},
        ])
    results.append({"id": "language_transfer", "label": "Cross-language", "metrics": ["German → Urdu", "Urdu → German"],
                    "rows": [row(arm, v, label=labels[arm], detail="4 shared classes") for arm, v in transfer.items()]})
    return results


def identity_panel(data):
    rows = []
    for name, title, clips, ids in (("urdu", "Urdu", 400, 29), ("emodb", "German", 535, 10)):
        item = data[name]
        clip, held = item["clip"], item["speaker"]
        seeds = {f["seed"] for f in clip}
        if ((item["clips"], item["speakers"]) != (clips, ids)
                or len(seeds) != 5 or len(clip) != 5 or len(held) != 5 or {f["seed"] for f in held} != seeds
                or any(f["shared"] or f["absent_class"] or f["train_mode"] != f["train_speaker_mode"] for f in held)):
            raise ValueError("Invalid split for speaker control")
        lookup = "train_speaker_mode"
        values = [sum(f[k] for f in group) / len(group) for group, k in ((clip, "train_mode"), (clip, lookup), (held, lookup))]
        rows.append(row(name, values, label=title, detail=f'{item["single_emotion_speakers"]}/{ids} IDs · one label'))
    return {"id": "language_id", "label": "Identity shortcut", "rows": rows,
            "metrics": ["Majority · clips", "ID · clips", "ID · held speakers"]}


def fragment_panel(data):
    labels = {"control": "Keep empty turn", "omit": "Delete empty turn", "join": "Join user fragments"}
    rows = []
    for name, title in labels.items():
        item = data["aggregate"][name]
        final = item["final"]
        if (item["count"], final["count"]) != (26, 13):
            raise ValueError("Different replay prompts")
        counts = [group[k] / group["count"] for k in ("empty", "leaks") for group in (item, final)]
        rows.append(row(name, counts, label=title))
        rows[-1]["control"] = name != "join"
    return {"id": "fragment_join", "label": "Silent turns", "rows": rows,
            "metrics": ["Empty ↓", "Final empty ↓", "Leaks ↓", "Final leaks ↓"]}


def runtime_panels(data):
    models = data["models"]
    labels = {"guided_medium232": "10M · guided", "scale232": "18M · scale", "joint": "18M · joint"}
    if "wide" in models:
        labels.update(continued="18M · continued", wide="72M · wide")
    if set(models) != set(labels) or len({item["rows"] for item in models.values()}) != 1:
        raise ValueError("Different replay cohorts")
    speeds, scores = [], []
    for name, title in labels.items():
        item = models[name]
        clock, metrics = item["runtime"], item["absolute"]
        parts = [metrics["actor_raw"]["acted"], metrics["acted"], metrics["listener"]]
        if ((clock["ticks"], clock["files"]) != (59874, 1776)
                or [(p["n"], p["speakers"]) for p in parts] != [(1776, 23), (1776, 23), (991, 18)]):
            raise ValueError("Mismatched frames or voters")
        times = [clock["tick_ms"][q] for q in ("p50", "p95", "p99")] + [clock["readout_ms"]["p50"]]
        if not 0 < times[0] <= times[1] <= times[2] < math.inf or not 0 < times[3] < math.inf:
            raise ValueError("Invalid packet latency")
        detail = f'{item["bytes"] / 1e6:.2f} MB · {clock["misses_80ms"]} updates over 80 ms'
        speeds.append({"id": name, "label": title, "values": times, "intervals": [None] * 4,
                       "control": name == "guided_medium232", "detail": detail})
        scores.append(row(name, [p["mean"] for p in parts] + [item["drift"]["listener"]["argmax_agreement"]],
                          [[p["lo"], p["hi"]] for p in parts] + [None], detail=detail, label=title))
        scores[-1]["control"] = speeds[-1]["control"]
    return [
        {"id": "stream_tick", "label": "Update time", "rows": speeds, "unit": "ms",
         "metrics": ["p50 ↓", "p95 ↓", "p99 ↓", "Readout p50 ↓"]},
        {"id": "stream_wave", "label": "Stream accuracy", "rows": scores,
         "metrics": ["Raw actor", "Calibrated actor", "Listener", "Live vs float agreement"]},
    ]


def live_pause(data):
    modes = data["modes"]
    labels = {"smart": "Smart Turn", "fixed608": "Silence · 608 ms", "confirm": "Smart + 608 ms",
              "adaptive": "10M · conservative", "adaptive-fast": "10M · fast"}
    if set(modes) != set(labels):
        raise ValueError("Incomplete live controls")
    ids = [r["id"] for r in modes["smart"]["files"]]
    if len(ids) != 10 or len(set(ids)) != len(ids):
        raise ValueError("Expected 10 distinct AMI turns")
    rows = []
    for name, label in labels.items():
        files = modes[name]["files"]
        stats = modes[name]["stats"]
        if [r["id"] for r in files] != ids or any(
            sum(r[k] for r in files) != stats[k] for k in ("clean", "valid", "early")
        ):
            raise ValueError("Inconsistent live evidence")
        counts = [stats["clean"], stats["valid"], sum(r["endpoints"] > 1 for r in files),
                  sum(r["barge"] > 0 for r in files), stats["early"]]
        rows.append(row(name, [x / len(ids) for x in counts], label=label))
        rows[-1]["control"] = not name.startswith("adaptive")
    return {"id": "live_pause", "label": "Reply timing", "rows": rows,
            "metrics": ["Clean turn", "Any reply", "Split turn ↓", "Barge-in ↓", "Early audio ↓"]}


SUITES = {
    **conversation_suites,
    **reasoning_suites,
    **decision_suites,
    **delivery_suites,
    **trial_suites,
    **field_suites,
    **staging_suites,
    **advance_suites,
    "Vocal Affect Bench": ("vocal_transfer", "vocal_recall", "vocal_duration"),
    "Learned speech prompts": ("prompt_pairs", "prompt_emotion"),
    "Strategy development": ("action_dev", "action_dev_controls", "reft_dev", "reft_dev_controls", "reft_dev_scripts"),
    "English transfer": ("savee_shared", "savee_actors", "savee_clips"),
    "Polish transfer": ("polish_width",),
    "Causal WavLM": ("wavlm_loss", "wavlm_majority", "wavlm_history", "wf_ticks"),
    "Persian transfer": ("shemo_frozen", "shemo_recall"),
    "Persian supervised": (
        "shemo_speaker",
        "shemo_clip",
        "shemo_provided",
        "shemo_model_recall",
        "shemo_balanced",
    ),
    "Morgan transfer": ("wf_morgan", "wf_open", "calm_neutral"),
    "Response controls": ("reply_centroids", "reply_guidance"),
    "Speech to replies": ("reply_ablation", "reply_tokens", "reply_direction"),
    "Listener scaling": ("hearing_loss", "hearing_controls", "hearing_agreement", "hearing_cost"),
    "Translation loss": ("korean_joint",),
    "Stress training": ("stress_calibration",),
    "CPU decoding": ("cpu_speech", "cpu_text", "cpu_first"),
    "Greek transfer": ("greek_held", "greek_design", "greek_identity", "greek_center"),
    "Listening history": ("ref_history", "ref_loss", "ref_majority"),
    "Korean contrast": ("fork_words", "fork_quality", "fork_readers"),
    "0.8B adaptation": ("reply_decision", "reply_generation", "reply_useful", "reply_scale"),
    "On-device reply": ("native_first", "native_whole", "native_exact"),
    "Interruption": ("cut_count", "cut_speed"),
    "French": ("cafe_role", "cafe_power"),
    "Voice identity": ("hide_id", "hide_cost"),
    "Word emphasis": ("stress_readers", "stress_match"),
    "StyleTalk": ("style_dyads", "style_cost"),
    "9B adaptation": ("tuned_choice", "tuned_say", "tuned_audit"),
    "Dialogue memory": ("action_pair", "action_turn"),
    "Action tokens": ("request_labels", "request_match"),
    "Playback timing": ("voice_stream", "voice_warm", "voice_stress"),
    "Reply steering": ("guided_use", "guided_risk", "guided_select", "guided_words"),
    "Tone tokens": ("pooled_listen", "pooled_lm", "pooled_review", "delivery_rank", "delivery_use"),
    "Voice transfer": ("personal_tone", "personal_code"),
    "Listener transfer": ("mc_actor", "mc_offset", "bn_offset", "growth_depth"),
    "Decoder size": ("scale_answers", "scale_words", "scale_review", "scale_ground"),
    "Russian": ("russian_probe", "russian_rate"),
    "Speaker history": ("previous_turns",),
    "Interview transfer": ("dt_fill", "dt_ap", "dt_alerts", "dt_laugh", "dt_ami"),
    "Bengali": ("bn_transfer", "bn_contrast", "bn_cost"),
    "Encoder scale": ("pw_split", "pw_speakers", "exits_loss", "exits_time", "exits_quality", "merged_loss"),
    "Korean intent": ("prosem_pair", "prosem_rank", "prosem_nuisance", "prosem_qwen",
                      "prosem_reader", "prosem_prompt", "ko_pitch_mix", "ko_pitch_ablation"),
    "Translation": ("ko_generation", "ko_translate_loss", "ko_translate_words", "apple_wall", "apple_tokens"),
    "Question orders": ("binding_native", "binding_restricted", "binding_reader", "binding_format", "binding_phrases", "bias_scores", "bias_readers", "bias_orders"),
    "Paced voice replay": ("paced_clock", "paced_voice", "paced_valid", "paced_same", "paced_endpoint"),
    "Growing the encoder": ("growth_votes", "growth_italy", "growth_transfer"),
    "HumDial": ("humdial_unrestricted", "humdial_choices", "humdial_leak"),
    "English replies": (
        "english_rank", "english_free", "english_reverse", "english_prompts", "english_pairs",
        "english_use", "english_ground", "english_supported", "english_usable_scripts"
    ),
    "Fourier synthesis": ("fft_mean", "fft_p95"),
    "Readouts": ("adaptation_accuracy", "adaptation_loss", "adaptation_domain",
                 "depth_risk", "depth_exit", "depth_italian", "depth_clock", "depth_deployed"),
    "Width": ("width_dev", "width_time", "width_hold", "width_paper_speaker", "width_paper_clip",
              "width_lego", "width_lego_crossfit", "width_slue", "width_slue_words"),
    "Encoder": ("clip", "speaker", "repeat", "scale", "capacity", "small", "prune", "linear", "fine", "affect_test", "affect_gains", "heard_test", "release_transfer"),
    "Conversation": ("stream_ami", "stream_filler", "stream_sbc", "stream_bounds", "span_cues", "filler_pairs", "ivie_cues", "meeting_amusement", "spanish_va", "span_sbc", "span_ami", "turn", "yap_scale", "yap_delta", "french_h", "french_pairs", "rhap_words", "rank", "event", "recency", "feedback", "transfer"),
    "Tokens": ("discrete", "word", "tone", "ablation", "window", "later", "portable", "balanced"),
    "Recognition": ("ami_asr_time", "ami_asr_accuracy", "ami_asr_brief", "ami_asr_cost",
                     "map_asr_time", "map_asr_accuracy", "map_asr_brief", "map_asr_cost",
                     "asr_pilot_cost", "asr_pilot_delay", "asr_pilot_text"),
    "Recorded calls": ("call_answer", "call_delay", "call_errors", "call_asr", "call_cost", "call_readers"),
    "Compression": tuple(
        f"packet_{measurement}_{width}"
        for width in ("10M", "18M")
        for measurement in ("ami", "delay", "sbc", "wait", "storage", "rate", "error")
    ),
    "Italian": ("ita_zero", "ita_loss", "ita_consensus", "ita_surprise", "ita_labels", "ita_paper", "ita_archive",
                "ita_probe", "ita_expressed", "ita_training_loss"),
    "Words": ("focus", "confidence", "packed", "clock", "clock_speed", "long", "note_speed", "note_bytes", "note_rss", "note_wall", "new_memory"),
    "Delivery": ("live_pause", "fragment_join", "revision_cache", "stream_tick", "stream_wave", "word_compare", "word_packet", "word_highlight"),
    "Listeners": ("prag", "prag_human", "prag_pair", "prag_transfer", "prag_adjust", "prag_swap", "libri", "libri_top", "libri_gate"),
    "Emphasis": ("listener_head", "listener_budget", "listener_transfer", "timing_ivie", "listener_cal", "rhap", "alerts"),
    "Languages": ("language_id", "language_de", "language_de_paper", "language_ur", "language_ur_paper", "language_transfer"),
    "EARS": ("ears_all", "ears_sets", "ears_delta", "ears_voice", "ears_focus", "ears_affect", "ears_tasks", "ears_overlap"),
    "SpeechEQ": ("seq_primary", "seq_ablate", "seq_deltas", "seq_direction", "seq_paper"),
    "External": ("delivery_expresso", "delivery_pairs", "vocal_affect", "vocal_windows", "tone_memory", "zed_primary", "zed_local", "zed_lag", "zed_quantized"),
    "Calls": ("iud_both", "iud_order", "vqa_first", "vqa_asr", "vqa_blind", "lego_voice", "lego_repeat", "lego_nearby", "lego_crossfit", "lego_crossfit_repeat", "phone_forecast", "phone_action"),
    "RAVDESS": ("nv_paper_clip", "nv_paper_speaker",
                "rav_heard_loss", "rav_heard_top", "rav_heard_repeat", "rav_heard_control", "rav_heard_crema",
                "live_heard", "live_loss", "live_listener_speed"),
    "Interviews": ("slue_voice", "slue_fusion", "slue_hard", "slue_negative"),
    "Natural affect": ("coraa", "coraa_delta", "nv_all", "nv_fresh", "paths_dev_all", "paths_dev_unseen",
                       "paths_repeat_hold_all", "paths_repeat_hold_unseen"),
    "Meaning": ("epd", "epd_both", "epd_delta"),
    "Map Task · dev": ("map", "map_both", "qwen", "consume", "qwen_app", "open_pair", "open_risk", "turn_actions", "turn_scope"),
    "Map Task · test": ("map_test", "map_both_test", "qwen_test", "consume_test", "qwen_app_test"),
    "Reply": ("decoder", "actions", "native_emphasis", "rejudge", "pitchcheck"),
}


def panels():
    paper = read("paper_comparison")
    result = [paper_section(paper, "clip"), paper_section(paper, "speaker"), frozen_section(),
              fine_section(), turn_section(), pair_section(), event_section(), discrete_section(),
              recency_section(), *token_sections(), *window_sections(), *decode_sections()]
    latest = next((name for name in ("paper_depth", "paper_distill", "paper_scale")
                   if (ROOT / f"{name}.json").exists()), None)
    if latest:
        report = read(latest)
        result[2:2] = [repeat_section(paper, report), scale_section(report)]
    elif (ROOT / "paper_repeated.json").exists():
        result.insert(2, repeat_section(paper, read("paper_repeated")))
    for key, file, title in [("feedback", "feedback117", "AMI replies"), ("transfer", "feedback_icsi", "ICSI replies")]:
        if (ROOT / (file + ".json")).exists():
            result.append(feedback_section(key, file, title))
    result.extend([focus_section(read("focus")), confidence_section(read("confidence")),
                   packed_section(read("focus_pipeline")),
                   *reversed(timing_sections(read("alignment_transfer"))),
                   *long_sections(read("long_dev157")), packet_section(read("packet_dev157")),
                   *listener_sections(read("pragsim")), *control_sections(read("pragsim_controls")),
                   *continuation_sections(), *map_sections(read("map_bridge_dev"))])
    result.extend(qwen_sections(read("qwen_dev")))
    if (ROOT / "qwen_test.json").exists():
        result.extend(held_map_sections(read("map_bridge_test"), read("qwen_test")))
    sized = [read(name) for name in ("capacity", "capacity_medium") if (ROOT / f"{name}.json").exists()]
    if sized:
        result.append(capacity_section(sized))
    if (ROOT / "pruning.json").exists():
        result.append(prune_section(read("pruning")))
    if (ROOT / "libri.json").exists():
        result.extend(listener_emphasis(read("libri")))
    if (ROOT / "dialogue_dev.json").exists():
        result.extend(dialogue_sections(read("dialogue_dev")))
    if (ROOT / "turn_fusion_dev.json").exists():
        result.extend(turn_sections(read("turn_fusion_dev")))
    if (ROOT.parent / "synthesis/focus_native.json").exists():
        result.append(synthesis_section(read("../synthesis/focus_native")))
    if (ROOT / "listener_conversation.json").exists():
        result.extend(trained_emphasis(read("listener_focus"), read("listener_conversation")))
    if (ROOT / "coraa.json").exists():
        result.extend(coraa_sections(read("coraa")))
    if (ROOT / "listener_transfer.json").exists():
        result.extend(calibration_sections(read("listener_calibration"), read("listener_transfer")))
    if (ROOT / "rhapsodie.json").exists():
        result.append(french_prominence(read("rhapsodie")))
    more = {k: read("capacity_" + k) for k in ("distill", "prune") if (ROOT / f"capacity_{k}.json").exists()}
    if more:
        result.append(compact_section(more))
    if (ROOT / "yap_scale.json").exists():
        result.extend(yap_sections(read("yap_distill" if (ROOT / "yap_distill.json").exists() else "yap_scale")))
    if (ROOT / "note_peaks.json").exists():
        result.append(alert_section(read("note_peaks")))
    if (ROOT / "listener_synthesis.json").exists():
        result.append(rejudge_section(read("listener_synthesis")))
    if (ROOT / "disfluency.json").exists():
        result.extend(french_events(read("disfluency")))
    if (ROOT / "word_disfluency.json").exists():
        result.append(french_word_probe(read("word_disfluency")))
    waveform = ROOT.parent / "synthesis" / "focus_waveform.json"
    if waveform.exists():
        result.append(secondary_pitch(json.loads(waveform.read_bytes())))
    if (ROOT / "affect_test.json").exists():
        result.extend(held_affect(read("affect_test")))
    if (ROOT / "vocal_affect.json").exists():
        result.extend(vocal_affect(read("vocal_affect")))
    if (ROOT / "context_replay.json").exists():
        result.append(tone_memory(read("context_development"), read("context_replay")))
    if (ROOT / "zed_audit.json").exists():
        result.extend(shift_sections(read("zed_result"), read("zed_audit")))
    if (ROOT / "zed_int8.json").exists():
        result.append(packaged_shift(read("zed_int8")))
    if (ROOT / "nv_hold.json").exists():
        result.extend(natural_voice_sections(read("nv_hold")))
    for report in ("paths_dev", "paths_repeat"):
        if (ROOT / f"{report}.json").is_file():
            doc = read(report)
            result.extend(path_panel(doc, group) for group in ("all", "unseen_utterances"))
    if (ROOT / "slue_eval.json").is_file():
        result.extend(interview_sections(read("slue_eval")))
    if (ROOT / "nv_paper_eval.json").is_file():
        result.extend(podcast_paper(read("nv_paper_eval")))
    if (ROOT / "lego_eval.json").is_file():
        result.extend(phone_sections(read("lego_eval")))
    if (ROOT / "lego_crossfit.json").is_file():
        result.extend(phone_training(read("lego_crossfit")))
    if (ROOT / "turn_warning_results.json").is_file():
        result.extend(phone_forecast(read("turn_warning_results")))
    if (ROOT / "continuous_graph.json").is_file():
        result.extend(continuous_sections(
            read("continuous_events_test"), read("continuous_delivery_test"), read("continuous_graph")
        ))
    if (ROOT / "conversation_test.json").is_file():
        result.extend(span_sections(read("conversation_test")))
    transfer = ("fillers", "ivie", "involvement", "spanish")
    if all((ROOT / f"{name}.json").is_file() for name in transfer):
        result.extend(speech_transfer(*(read(name) for name in transfer)))
    note_data = ROOT.parent / "decode/note/results.json"
    if note_data.is_file():
        result.extend(note_resources(json.loads(note_data.read_bytes())))
    if (ROOT / "note_delivery.json").exists():
        result.extend(word_delivery(read("ivie_gamma232"), read("note_delivery")))
    if note_data.with_name("process_results.json").is_file():
        result.append(isolated_memory(read("../decode/note/process_results")))
    if (ROOT / "release_parent_test.json").is_file():
        result.append(release_transfer(read("release_parent_test")))
    if (ROOT / "fragment_proof.json").is_file():
        result.append(fragment_panel(read("fragment_proof")))
    if (ROOT / "revision_cache.json").is_file():
        result.append(prefix_panel(read("revision_cache")))
    if (ROOT / "multilingual_ids.json").is_file():
        result.append(identity_panel(read("multilingual_ids")))
    runtime = "runtime_wide" if (ROOT / "runtime_wide.json").is_file() else "runtime_parent"
    if (ROOT / f"{runtime}.json").is_file():
        result.extend(runtime_panels(read(runtime)))
    if (ROOT / "gap_live.json").is_file():
        result.append(live_pause(read("gap_live")))
    if (ROOT / "prosem_qwen_test.json").is_file():
        probe, model = read("prosem_test"), read("prosem_qwen_test")
        for part, document in (("", probe), ("qwen_", model)):
            lock = ROOT / f"prosem_{part}predictions.json"
            if (document["predictions"] != hashlib.sha256(lock.read_bytes()).hexdigest()
                    or document["plan"] != hashlib.sha256((ROOT / "prosem_plan.json").read_bytes()).hexdigest()):
                raise ValueError("Unverified Korean study receipt")
        result.extend(korean(probe, model))
    if (ROOT / "italian_probe_test.json").is_file():
        trial = read("italian_probe_test")
        for key, name in (("protocol", "italian_plan"), ("selection", "italian_probe_predictions")):
            if trial[key] != hashlib.sha256((ROOT / f"{name}.json").read_bytes()).hexdigest():
                raise ValueError("Unverified Italian probe receipt")
        result.extend(italian_probes(trial))
    if (ROOT / "intonation_test.json").is_file():
        doc = read("intonation_test")
        lock = ROOT / "intonation_predictions.json"
        if doc["result"]["predictions"] != hashlib.sha256(lock.read_bytes()).hexdigest():
            raise ValueError("Unverified pitch probe receipt")
        result.extend(intonation(doc["result"]))
    if (ROOT / "prosem_translation_test.json").is_file():
        doc = read("prosem_translation_test")
        for study in ("bytes", "capacity"):
            lock = ROOT / f"prosem_translation_{study}_predictions.json"
            if doc["locks"][study] != hashlib.sha256(lock.read_bytes()).hexdigest():
                raise ValueError("Unverified translation receipt")
        result.extend(translations(doc))
    if (ROOT / "apple_threads_dev.json").is_file():
        first, second = read("apple_dev"), read("apple_threads_dev")
        for key, sha in (("apple_plan", first["stamp"]["plan"]), ("apple_threads_plan", second["settings"]["protocol"])):
            if sha != hashlib.sha256((ROOT / f"{key}.json").read_bytes()).hexdigest():
                raise ValueError("Unverified Apple benchmark protocol")
        result.extend(apple_decode(first, second))
    if (ROOT / "humdial_test.json").is_file():
        doc = read("humdial_test")
        for tag in ("plan", "predictions", "audit"):
            if doc[tag] != hashlib.sha256((ROOT / f"humdial_{tag}.json").read_bytes()).hexdigest():
                raise ValueError("Unverified bilingual assessment")
        result.extend(humdial(doc))
    if (ROOT / "binding_test.json").is_file():
        study = read("binding_test")
        design = hashlib.sha256((ROOT / "binding_plan.json").read_bytes()).hexdigest()
        expected = {
            f"{k}_predictions": hashlib.sha256((ROOT / f"binding_{k}_predictions.json").read_bytes()).hexdigest()
            for k in ("mechanism", "capacity")
        }
        if study["plan"] != design or study["stage"] != "test" or study["result"]["stamps"] != expected:
            raise ValueError("Question task predictions changed")
        result.extend(binding(study["result"]))
        if (ROOT / "binding_calibration.json").is_file():
            adjustment = read("binding_calibration")
            protocol = read("binding_calibration_plan")
            if adjustment["plan"] != hashlib.sha256((ROOT / "binding_calibration_plan.json").read_bytes()).hexdigest() or protocol["base"] != {"binding_plan": design, "binding_test": hashlib.sha256((ROOT / "binding_test.json").read_bytes()).hexdigest()}:
                raise ValueError("Question calibration inputs changed")
            result.extend(bias(adjustment))
    if (ROOT / "audio_call_dev.json").is_file():
        doc = read("audio_call_dev")
        if hashlib.sha256((ROOT / "audio_call_predictions.json").read_bytes()).hexdigest() != doc["sealed"]:
            raise ValueError("Paced replay inputs changed")
        result.extend(playback(doc))
    if (ROOT / "reply_test.json").is_file():
        doc = read("reply_test")
        expected = {
            key: hashlib.sha256((ROOT / f"reply_{key}_predictions.json").read_bytes()).hexdigest()
            for key in ("mechanism", "capacity")
        }
        plan = hashlib.sha256((ROOT / "reply_plan.json").read_bytes()).hexdigest()
        if doc["locks"] != expected or doc["design"] != plan:
            raise ValueError("Changed reply experiment inputs")
        result.extend(english(doc))
        review_path = ROOT.parent / "policy/reply/score.json"
        if review_path.is_file():
            review = json.loads(review_path.read_bytes())
            locks = expected | {"test": hashlib.sha256((ROOT / "reply_test.json").read_bytes()).hexdigest()}
            if review["binding"]["locks"] != locks:
                raise ValueError("Masked grades refer to different replies")
            result.extend(masked(review, doc))
    synth = ROOT.parent / "synthesis/fourier"
    if (synth / "primary.json").is_file():
        doc = json.loads((synth / "primary.json").read_bytes())
        if doc["protocol_sha256"] != hashlib.sha256((synth / "protocol.json").read_bytes()).hexdigest():
            raise ValueError("Unverified vocoder assessment")
        result.extend(fourier(doc))
    actions = ROOT.parent / "policy/iud/score.json"
    if actions.is_file():
        result.extend(instruction_panels(json.loads(actions.read_bytes())))
    qa = ROOT.parent / "policy" / "spoken" / "test.json"
    if qa.is_file():
        result.extend(spoken_qa_panels(json.loads(qa.read_bytes())))
    style = ROOT.parent / "ears" / "voice_reference.json"
    if style.is_file():
        result.extend(style_panels(json.loads(style.read_bytes())))
    ears = ROOT.parent / "ears"
    if (ears / "delivery_results.json").is_file():
        report = json.loads((ears / "delivery_results.json").read_bytes())
        if hashlib.sha256((ears / "prediction_lock.json").read_bytes()).hexdigest() != report["lock"]:
            raise ValueError("Unverified EARS receipt")
        result.extend(delivery_panels(report, json.loads((ears / "plan.json").read_bytes())))
    if (ears / "crema_recheck.json").is_file():
        result.append(overlap_panel(json.loads((ears / "crema_overlap.json").read_bytes()),
                                    json.loads((ears / "crema_recheck.json").read_bytes())))
    eq = ROOT.parent / "speech_eq"
    if (eq / "sensitivity.json").is_file():
        result.extend(eq_panels(*(json.loads((eq / (kind + ".json")).read_bytes())
                                  for kind in ("results", "plan", "sensitivity"))))
    recovery = ROOT.parent / "decode/live_asr/gamma/recovery"
    if (recovery / "confirmation.json").is_file():
        result.extend(asr_panels(json.loads((recovery / "confirmation.json").read_bytes()), "ami"))
    if (recovery / "external.json").is_file():
        report = json.loads((recovery / "external.json").read_bytes())
        if report["stage"] != "external" or report["paired_digests"]["controls"] != {
            "clips": 144, "same_output": 144, "same_text": 144
        }:
            raise ValueError("Different Map Task controls")
        result.extend(asr_panels(report, "map"))
    pilot = recovery.parent / "cpu/replication/development.json"
    if pilot.is_file():
        result.extend(pilot_panels(json.loads(pilot.read_bytes())))
    if (ROOT / "spoken_test.json").is_file():
        result.extend(call_panels(read("spoken_test")))
    if (ROOT / "packet_test.json").is_file():
        result.extend(packet_panels(read("packet_test")))
    if (ROOT / "italian_initial.json").is_file():
        result.extend(italian_panels(read("italian_initial"), read("italian_plan")))
    if (ROOT / "rav_ratings_initial_test.json").is_file():
        result.extend(ratings_panels(read("rav_ratings_initial_test")))
    for tag in ("multilingual_expanded", "multilingual_parents"):
        if (ROOT / f"{tag}.json").is_file():
            result.extend(language_panels(read(tag)["corpora"], read("multilingual_plan")))
            break
    if (ROOT / "adaptation_test.json").is_file():
        result.extend(adapted(read("adaptation_test")))
    if (ROOT / "listener_growth_test.json").is_file():
        trial = read("listener_growth_test")
        if trial["source"] != hashlib.sha256((ROOT / "listener_growth_predictions.json").read_bytes()).hexdigest():
            raise ValueError("Unverified listener predictions")
        result.extend(growth(trial))
    if (ROOT / "depth_test.json").is_file():
        result.extend(depth_charts(read("depth_test")))
    if (ROOT / "depth_runtime_test.json").is_file():
        result.extend(deployed(read("depth_runtime_test")))
    result.extend(width_charts(ROOT))
    result.extend(transfer_charts(ROOT))
    result.extend(followups(ROOT))
    result.extend(listening_charts(ROOT))
    result.extend(evidence_charts(ROOT))
    result.extend(dialogue_charts(ROOT))
    result.extend(scaling_charts(ROOT))
    result.extend(wave_charts(ROOT))
    result.extend(listening_checks_charts(ROOT))
    result.extend(persian_charts(ROOT))
    result.extend(response_transfer_charts(ROOT))
    result.extend(strategy_charts(ROOT))
    result.extend(conversation_charts(ROOT))
    result.extend(reasoning_charts(ROOT))
    result.extend(decision_charts(ROOT))
    result.extend(delivery_charts(ROOT))
    result.extend(trial_charts(ROOT))
    result.extend(field_charts(ROOT))
    result.extend(staging_charts(ROOT))
    result.extend(advance_charts(ROOT))
    captions = json.loads(Path(__file__).with_suffix(".json").read_text())
    groups = {key: label for label, members in SUITES.items() for key in members}
    return [s | {"caption": captions[s.get("caption_key", s["id"])], "group": groups[s["id"]]} for s in result]


def build(destination):
    source = Path(__file__).with_suffix(".html").read_text()
    data = json.dumps(panels(), ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    destination.parent.mkdir(exist_ok=True, parents=True)
    destination.write_text(source.replace("%%REPORT%%", data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("out/encoder_v6/progress.html"))
    build(parser.parse_args().out)
