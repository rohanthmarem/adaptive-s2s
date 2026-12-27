import json
import subprocess
from collections import Counter, defaultdict
from zipfile import ZipFile

import numpy as np
from reasoning_gap_data import (
    CACHE,
    EXPERIMENT,
    PLAN_HASH,
    ROOT,
    TICK,
    annotation_archive,
    atomic,
    checked,
    digest,
    fingerprint,
    require,
    script_hashes,
    write_json,
)
from reasoning_gap_features import FEATURES, prepare, read, records_for
from reasoning_gap_fit import MODELS, cue_counts, fit
from reasoning_gap_model import ARMS, choices, predict
from reasoning_gap_reference import reference
from reasoning_gap_score import PRIMARY, Group, summarize

DEV = EXPERIMENT / "gap_development.json"
LOCK = EXPERIMENT / "gap_predictions.json"
SCORES = EXPERIMENT / "gap_results.json"
FILES = (
    "data",
    "features",
    "model",
    "fit",
    "match",
    "trigger",
    "reference",
    "replay",
    "score",
    "study",
)
PREFIX = ("vad", "raw", "v5", "small", "large", "gamma_int8", "past", "shift")


def provenance():
    return {
        "scripts": script_hashes(*FILES),
        "plan": PLAN_HASH,
        "checks": digest(EXPERIMENT / "gap_checks_plan.json"),
        "numpy": np.__version__,
        "features": digest(FEATURES),
    }


def committed(path):
    data = subprocess.check_output(
        ["git", "show", "HEAD:" + str(path.relative_to(ROOT))],
        cwd=ROOT,
        timeout=4,
        stdin=subprocess.DEVNULL,
    )
    require(path.read_bytes() == data, f"Commit {path.name} before continuing")
    return json.loads(data)


def forecast(row, key, models):
    values = read(row, key, *PREFIX)
    outputs = choices(values, models)
    cue = predict((values["small"],), models["cue"])
    return outputs | {"filler": cue}


def score_forecasts(rows, forecasts, selected=None):
    groups = defaultdict(Group)
    cue = Counter()
    with ZipFile(annotation_archive()) as source:
        for row, key in rows:
            x = read(row, key, "stops", "limits", "ticks")
            output = forecasts(row, key)
            require(
                row.split == ("validation" if selected is None else "test"),
                "Scoring stage mismatch",
            )
            ref = reference(source, row, sealed=selected is not None)
            cue.update(
                cue_counts(output.pop("filler"), ref.cue_target(x["ticks"] * TICK))
            )
            groups[row.team].add(row, ref, x["stops"], x["limits"], output)
    return summarize(groups, selected) | {"cue": dict(cue)}


def develop():
    require(
        not LOCK.exists() and not SCORES.exists(), "Development closed after freeze"
    )
    require(not DEV.exists(), "Already calibrated")
    models, evidence = fit()
    report = score_forecasts(
        records_for("validation"), lambda row, key: forecast(row, key, models)
    )
    write_json(
        DEV, {"inputs": provenance(), "training": evidence, "validation": report}
    )
    print_summary(report)


def print_summary(report):
    print("handovers", report["coverage"]["handover"], flush=True)
    print("static", report["macro"]["fixed"][3], flush=True)
    for name in ("vad", "raw", "v5", "small", "large", PRIMARY):
        row = report["operating_points"][name]
        print(name, [(r["selected"], r["macro"]) for r in row.values()], flush=True)
    print("criterion", report["criterion"], flush=True)


def frozen_dev():
    dev = committed(DEV)
    require(dev["inputs"] == provenance(), "Stale development lock")
    return dev


def lock():
    require(not SCORES.exists(), "Cannot replace held predictions")
    dev = frozen_dev()
    checked(MODELS, dev["training"]["weights"])
    rows = records_for("test")
    with np.load(MODELS, allow_pickle=False) as params:
        models = {key: params[key] for key in params.files}
    files = {}
    count = 0
    for row, key in rows:
        predictions = forecast(row, key, models)
        path = row.file("decisions")
        atomic(path, lambda f, result=predictions: np.savez(f, **result))
        files[row.meeting] = digest(path)
        count += len(predictions["fixed"])
    require(len(files) == 20, "Incomplete held lock")
    metadata = {
        "inputs": provenance(),
        "dev": digest(DEV),
        "test_meetings": len(files),
        "test_candidates": count,
        "arms": ARMS,
        "fields": PREFIX,
        "predictions": fingerprint(files),
    }
    write_json(CACHE / "decision_files.json", files)
    write_json(LOCK, metadata)
    print("sealed", count, digest(LOCK), flush=True)


def frozen_rows():
    dev = frozen_dev()
    archive = committed(LOCK)
    rows = records_for("test")
    files = json.loads((CACHE / "decision_files.json").read_bytes())
    require(
        archive["dev"] == digest(DEV)
        and archive["inputs"] == provenance()
        and archive["predictions"] == fingerprint(files)
        and len(rows) == len(files) == 20,
        "Held lock mismatch",
    )
    for row, _ in rows:
        checked(row.file("decisions"), files[row.meeting])
    return rows, dev["validation"]["selected"]


def frozen_output(row, key):
    with np.load(row.file("decisions"), allow_pickle=False) as handle:
        return {name: handle[name] for name in handle.files}


def score():
    rows, selected = frozen_rows()
    result = score_forecasts(rows, frozen_output, selected)
    write_json(SCORES, {"inputs": provenance(), "lock": digest(LOCK), "test": result})
    print_summary(result)


def run(stage, budget):
    if stage == "features":
        prepare(budget)
    elif stage == "develop":
        develop()
    elif stage == "lock":
        lock()
    elif stage == "score":
        score()
    elif stage == "audit":
        from reasoning_gap_audit import audit

        audit()
    else:
        raise ValueError("Unknown endpoint stage")
