import argparse
import json
from collections import Counter
from pathlib import Path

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


def row(name, values, intervals=None, detail="", label=None):
    intervals = intervals or [None] * len(values)
    if len(intervals) != len(values) or any(x is not None and not 0 <= x <= 1 for x in values):
        raise ValueError(f"Invalid chart data for {name}")
    if any(pair and not (0 <= pair[0] <= pair[1] <= 1) for pair in intervals):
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
    rows, base = {}, read("events_67")
    for path in sorted(ROOT.glob("events_*.json")):
        data = read(path.stem)
        if any(data.get(key) != base[key] for key in ("held_sha", "training_sha", "protocol", "split")):
            continue
        for name, event in data["models"].items():
            if name.endswith("_2"):
                values = [event[k]["average_precision"] for k in ("filled_pause", "word_end", "overlap", "laugh")]
                merge(rows, name, row(name.removesuffix("_2"), values))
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


def panels():
    paper = read("paper_comparison")
    result = [paper_section(paper, "clip"), paper_section(paper, "speaker"), frozen_section(),
              fine_section(), turn_section(), pair_section(), event_section(), discrete_section(),
              recency_section()]
    if (ROOT / "paper_repeated.json").exists():
        result.insert(2, repeat_section(paper, read("paper_repeated")))
    for key, file, title in [("feedback", "feedback117", "AMI replies"), ("transfer", "feedback_icsi", "ICSI replies")]:
        if (ROOT / (file + ".json")).exists():
            result.append(feedback_section(key, file, title))
    captions = json.loads(Path(__file__).with_suffix(".json").read_text())
    return [section | {"caption": captions[section["id"]]} for section in result]


def build(destination):
    source = Path(__file__).with_suffix(".html").read_text()
    data = json.dumps(panels(), ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    destination.parent.mkdir(exist_ok=True, parents=True)
    destination.write_text(source.replace("%%REPORT%%", data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("out/encoder_v6/progress.html"))
    build(parser.parse_args().out)
