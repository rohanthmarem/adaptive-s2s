import json
import re
from collections import Counter, defaultdict
from zipfile import ZipFile

import numpy as np
import reasoning_gap_study as original
from reasoning_gap_data import (
    ACTIONS,
    CACHE,
    EXPERIMENT,
    HORIZON,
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
from reasoning_gap_diagnostics import (
    PLAN,
    PROTOCOL,
    PROTOCOL_SHA,
    TRANSFER,
    Tracked,
    compact,
    compare,
    constrain,
    indices,
    packed_choices,
    three,
)
from reasoning_gap_features import read, records_for
from reasoning_gap_fit import MODELS, crossfit, cue_counts
from reasoning_gap_model import ARMS, FITS, WEIGHTS, Moments, blocks, required
from reasoning_gap_reference import reference
from reasoning_gap_replay import observations
from reasoning_gap_score import summarize

DEV = EXPERIMENT / "gap_secondary_development.json"
LOCK = EXPERIMENT / "gap_secondary_predictions.json"
SCORES = EXPERIMENT / "gap_secondary_results.json"
WEIGHT_FILE = CACHE / "secondary.npz"
FILES = CACHE / "secondary_files.json"


def write_report(path, report):
    text = json.dumps(report, sort_keys=True, indent=2, allow_nan=False)
    text = re.sub(r"\[[\d,eE.+\s-]+\]", lambda m: re.sub(r"\s+", "", m.group()), text)
    require(
        json.loads(text) == json.loads(json.dumps(report)), "Report serialization drift"
    )
    atomic(path, lambda stream: stream.write((text + "\n").encode()))


def provenance():
    return {
        "inputs": original.provenance(),
        "original_dev": digest(original.DEV),
        "secondary": PROTOCOL_SHA,
        "scripts": script_hashes("secondary", "diagnostics", "online", "callback"),
    }


def frozen_primary():
    checked(original.DEV, PLAN["primary_dev_sha256"])
    require(original.committed(PROTOCOL) == PLAN, "Uncommitted secondary plan")
    first = original.frozen_dev()
    require(first["validation"]["criterion"]["all_pass"], "Callback condition not met")
    return first


def weights(path, checksum):
    checked(path, checksum)
    with np.load(path, allow_pickle=False) as handle:
        return {name: handle[name] for name in handle.files}


def idle_targets(ref, stops, limits):
    waits = np.broadcast_to(np.asarray(ACTIONS), (len(stops), len(ACTIONS)))
    observed = observations(ref, stops, limits, waits)
    accepted = observed["valid"] & (observed["duration"] >= HORIZON)
    return np.where(
        accepted, np.maximum(0, HORIZON - observed["delay"]) / HORIZON, 0
    ).astype(np.float32)


def fit(first, train):
    rows = records_for("train")
    outcomes, cues, totals = {}, {}, Counter()
    with ZipFile(annotation_archive()) as source:
        for row, key in rows:
            require(row.split == "train", "Only train meetings may be fitted")
            ref = reference(source, row)
            x = read(row, key, "stops", "limits", "ticks")
            outcomes[row.meeting] = idle_targets(ref, x["stops"], x["limits"])
            cues[row.meeting] = ref.cue_target(x["ticks"] * TICK)[:, None].astype(
                np.float32
            )
            totals[row.team] += len(x["stops"])
    cue, oof, folds = crossfit(rows, totals, cues)
    require(
        folds == train["team_folds"] and sum(totals.values()) == train["triggers"],
        "Original folds changed",
    )
    np.testing.assert_array_equal(cue, first["cue"])
    models = {"cue": cue}
    for arm in FITS:
        stats = None
        for row, key in rows:
            data = read(row, key, *required(arm))
            x = blocks(data, arm, oof[row.meeting])
            if stats is None:
                stats = Moments.empty(tuple(b.shape[1] for b in x), len(ACTIONS))
            stats.add(x, outcomes[row.meeting], 1 / totals[row.team])
        require(np.isclose(stats.mass, len(totals)), "Team weighting drift")
        w = first[arm].copy()
        w[:, len(ACTIONS) :] = (w[:, len(ACTIONS) :] + stats.fit()) / 2
        models[arm] = w
        del stats
    atomic(WEIGHT_FILE, lambda stream: np.savez(stream, **models))
    return models, {
        "weights": digest(WEIGHT_FILE),
        "linear_identity": "average_two_ridge_solutions_with_identical_design_and_penalty",
        "original": train["weights"],
        "team_folds": folds,
        "triggers": sum(totals.values()),
        "teams": len(totals),
        "meetings": len(rows),
    }


def forecast(row, key, models, packed, prices):
    data = read(row, key, "vad", "raw", "small", "gamma_int8")
    return original.forecast(row, key, models) | packed_choices(data, packed, prices)


def evaluate(rows, outputs, primary, selected=None):
    development = selected is None
    targets = primary["selected"]
    columns = indices(targets)
    base, groups = defaultdict(Tracked), defaultdict(Tracked)
    cue = Counter()
    with ZipFile(annotation_archive()) as source:
        for row, key in rows:
            require(
                row.split == ("validation" if development else "test"), "Phase mismatch"
            )
            a, b = outputs(row, key)
            packed = {
                name: b.pop(name) for name in ["packed_" + arm for arm in TRANSFER]
            }
            np.testing.assert_array_equal(a.pop("filler"), b["filler"])
            x = read(row, key, "stops", "limits", "ticks")
            ref = reference(source, row, sealed=not development)
            cue.update(cue_counts(b.pop("filler"), ref.cue_target(x["ticks"] * TICK)))
            args = (row, ref, x["stops"], x["limits"])
            base[row.team].add(*args, a)
            base[row.team].quantized(*args, a, packed, columns)
            groups[row.team].add(*args, b)
    one, two = ([side[k] for k in sorted(side)] for side in (base, groups))
    for arm in ARMS:
        np.testing.assert_allclose(
            three(one, arm).mean(0)[:, :2], primary["macro"][arm], atol=1e-8, rtol=0
        )
    if development:
        selected = constrain({arm: three(two, arm).mean(0) for arm in ARMS})
    result = summarize(groups, selected)
    require(
        result["coverage"] == primary["coverage"] and dict(cue) == primary["cue"],
        "Different reference population",
    )
    result["criterion"]["descriptive_only"] = True
    result["cue"] = dict(cue)
    return result, compare(one, two, targets, selected)


def develop():
    require(
        not any(
            path.exists()
            for path in (DEV, original.LOCK, LOCK, original.SCORES, SCORES)
        ),
        "Endpoint development closed",
    )
    first = frozen_primary()
    source = weights(MODELS, first["training"]["weights"])
    compressed, sizes = compact(source)
    models, training = fit(source, first["training"])
    prices = WEIGHTS[indices(first["validation"]["selected"])]

    def output(row, key):
        return original.forecast(row, key, source), forecast(
            row, key, models, compressed, prices
        )

    result, extras = evaluate(records_for("validation"), output, first["validation"])
    write_report(
        DEV,
        {
            "inputs": provenance(),
            "training": training,
            "storage_bytes": sizes,
            "validation": result,
            "diagnostics": extras,
        },
    )
    original.print_summary(result)


def frozen_dev():
    first = frozen_primary()
    dev = original.committed(DEV)
    require(dev["inputs"] == provenance(), "Stale secondary freeze")
    return first, dev


def lock():
    require(
        not original.SCORES.exists() and not SCORES.exists(),
        "Cannot overwrite held predictions",
    )
    first, dev = frozen_dev()
    original.lock()
    source = weights(MODELS, first["training"]["weights"])
    compressed, sizes = compact(source)
    require(sizes == dev["storage_bytes"], "Packing changed")
    models = weights(WEIGHT_FILE, dev["training"]["weights"])
    prices = WEIGHTS[indices(first["validation"]["selected"])]
    files, count = {}, 0
    for row, key in records_for("test"):
        path = row.file("secondary_decisions")
        result = forecast(row, key, models, compressed, prices)
        atomic(path, lambda stream, payload=result: np.savez(stream, **payload))
        files[row.meeting] = digest(path)
        count += len(result["fixed"])
    require(
        len(files) == 20
        and count == json.loads(original.LOCK.read_bytes())["test_candidates"],
        "Incomplete alternative lock",
    )
    write_json(FILES, files)
    write_json(
        LOCK,
        {
            "inputs": provenance(),
            "original_lock": digest(original.LOCK),
            "dev": digest(DEV),
            "test_candidates": count,
            "test_meetings": len(files),
            "arms": ARMS,
            "additional": ["packed_" + arm for arm in TRANSFER],
            "prices": prices.tolist(),
            "predictions": fingerprint(files),
        },
    )
    print("secondary sealed", count, digest(LOCK), flush=True)


def frozen_rows():
    first, dev = frozen_dev()
    lock = original.committed(LOCK)
    rows, primary = original.frozen_rows()
    files = json.loads(FILES.read_bytes())
    require(
        lock["inputs"] == provenance()
        and lock["dev"] == digest(DEV)
        and lock["original_lock"] == digest(original.LOCK)
        and lock["predictions"] == fingerprint(files)
        and len(files) == len(rows) == 20
        and primary == first["validation"]["selected"],
        "Stale secondary predictions",
    )
    for row, _ in rows:
        checked(row.file("secondary_decisions"), files[row.meeting])
    return rows, primary, dev["validation"]["selected"]


def read_outputs(row, key):
    with np.load(row.file("secondary_decisions"), allow_pickle=False) as payload:
        return original.frozen_output(row, key), {
            name: payload[name] for name in payload.files
        }


def score():
    rows, primary, selected = frozen_rows()
    original.score()
    first = json.loads(original.SCORES.read_bytes())
    require(first["test"]["selected"] == primary, "Changed primary selection")
    result, extras = evaluate(rows, read_outputs, first["test"], selected)
    write_report(
        SCORES,
        {
            "inputs": provenance(),
            "lock": digest(LOCK),
            "original_results": digest(original.SCORES),
            "test": result,
            "diagnostics": extras,
        },
    )
    original.print_summary(result)
