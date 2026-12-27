import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np

from adaptive_s2s.focus_cue import FocusCue, peak
from adaptive_s2s.word_focus import FEATURES as TIMING, WordFocus, encoder_digest
from scripts.v6_libri_features import FEATURES, TICKS, group, inventory
from scripts.v6_libri_score import affine, moment, spans
from scripts.v6_listener_focus import (
    CONTROL, DEST, FIT, LOCK, PRIMARY, digest, fit, load_models, scores, without,
)

DESIGN = LOCK.with_name("listener_calibration_protocol.json")
SPEC = json.loads(DESIGN.read_bytes())
CONFIG = SPEC["calibration"]


def folds(names):
    count = CONFIG["group_count"]
    if len(set(names)) != len(names) or len(names) < count:
        raise ValueError("Need unique readers in every fold")

    def order(reader):
        return hashlib.sha256((CONFIG["reader_seed"] + reader).encode()).digest()

    readers = sorted(names, key=order)
    return [readers[i::count] for i in range(count)]


def threshold(gaps, rate):
    if (not 0 < rate < 1 or gaps.ndim != 1 or len(gaps) < 1
            or not np.all(np.isfinite(gaps)) or not np.all((-1 <= gaps) & (gaps <= 254))
            or np.any(gaps != np.floor(gaps))):
        raise ValueError("Expected integer peak gaps per turn")
    limit = math.floor(len(gaps) * rate)
    return max(0, int(np.sort(gaps)[-limit - 1]))


def budgets(group_ids, outer, predict):
    sample = [predict((outer, inner), [inner]) for inner in group_ids if inner != outer]
    gaps = np.concatenate(sample)
    return {k: threshold(gaps, rate) for k, rate in CONFIG["rates"].items()}


def split_stats(target, lengths, codes):
    sizes, starts = spans(lengths, len(target))
    if len(codes) != len(target):
        raise ValueError("Misaligned turns")
    results = []
    for size, start in zip(sizes, starts, strict=True):
        candidate = peak(codes[start:start + size])
        if candidate is None:
            results.append((-1, False, 0.))
            continue
        word, gap = candidate
        vote = float(target[start + word])
        results.append((gap, vote > 0 and vote == target[start:start + size].max(), vote))
    return results


def metrics(records):
    selected = [(right, vote) for fired, right, vote in records if fired]
    votes = [v for _, v in selected]
    matched = sum(int(hit) for hit, _ in selected)
    return {
        "turns": len(records), "fired": len(selected), "correct": matched,
        "coverage": len(selected) / len(records), "matched_rate": matched / len(records),
        "no_vote": sum(v == 0 for v in votes),
        "top": matched / len(selected) if selected else None,
        "mean_vote": sum(votes) / len(votes) if selected else None,
    }


def fitted_timing(head, moments):
    cols = [*range(TIMING + 1), -1]
    weights, bias = affine(moments[np.ix_(cols, cols)], FIT["penalty"])
    values = np.zeros_like(head.weights)
    values[:TIMING] = FIT["slope"] * weights
    return WordFocus(head.width, values, FIT["slope"] * (bias - FIT["center"]), head.lag)


def replay_by_fold(records, decisions):
    combined = []
    reader_scores = {}
    for fold, held in enumerate(records):
        for reader, scores_by_turn in held.items():
            if reader in reader_scores:
                raise ValueError("Repeated evaluation reader")
            selected = [(gap > decisions[fold], correct, value) for gap, correct, value in scores_by_turn]
            reader_scores[reader] = metrics(selected)
            combined.extend(selected)
    out = metrics(combined)
    measured = [row["top"] for row in reader_scores.values() if row["top"] is not None]
    out["readers_with_fires"] = len(measured)
    out["macro_top"] = float(np.mean(measured)) if measured else None
    out["macro_coverage"] = float(np.mean([row["coverage"] for row in reader_scores.values()]))
    out["by_reader"] = reader_scores
    return out


def inputs():
    from scripts.v6_libri_bench import metadata, verify

    if any(digest(LOCK.with_name(name + ".json")) != value for name, value in SPEC["starting_point"].items()):
        raise ValueError("Listener inputs changed")
    table, _, meta = inventory()
    groups = group(table)
    source = json.loads(LOCK.with_name("libri.json").read_bytes())
    for name in ("raw", "alpha157"):
        if verify(groups, meta, name, None) != source["versions"][name]:
            raise ValueError("Reader features changed")
    return {r: metadata(table, stems)[:2] for r, stems in groups.items()}


def calibrate(head, readers):
    from scripts.v6_libri_bench import matrix

    groups = folds(list(readers))
    totals = []
    for names in groups:
        total = 0.
        for r in names:
            total += moment(matrix(r, "alpha157"), readers[r][0])
        totals.append(total)
    all_readers = sum(totals)
    ids = range(len(groups))

    def predict(model, index):
        rows = {}
        for name in groups[index]:
            with np.load(FEATURES / "alpha157" / f"{name}.npz", allow_pickle=False) as archive:
                mask = archive["focus"] > 0
            codes = scores(model, matrix(name, "alpha157"), mask)
            rows[name] = split_stats(*readers[name], codes)
        return rows

    def gaps(excluded, held):
        if not set(held) <= set(excluded):
            raise ValueError("Reused reader during inner calibration")
        train = without(all_readers, sum(totals[i] for i in excluded))
        model = fit(head, train)[PRIMARY]
        return np.asarray([gap for i in held for rows in predict(model, i).values() for gap, _, _ in rows])

    locked, output = [], []
    for i in ids:
        locked.append(budgets(ids, i, gaps))
        output.append(predict(fit(head, without(all_readers, totals[i]))[PRIMARY], i))
        print("fold", i, locked[-1], flush=True)
    nested = {key: replay_by_fold(output, [cut[key] for cut in locked]) for key in CONFIG["rates"]}
    learned = np.asarray([gap for rows in output for items in rows.values() for gap, _, _ in items])
    final = {name: threshold(learned, fraction) for name, fraction in CONFIG["rates"].items()}
    return {"held_cuts": locked, "outer": nested, "deploy_cuts": final, "folds": groups}, fitted_timing(head, all_readers)


def package(report, timing):
    timing.save(DEST / "timing.npz", TICKS)
    projection = DEST / "focus.npz"
    shutil.copyfile(DEST / f"{PRIMARY}.npz", projection)
    checks = {}
    for name, cut in report["deploy_cuts"].items():
        path = DEST / (name + ".json")
        data = {
            "version": 1, "projection": digest(projection), "encoder": encoder_digest(TICKS),
            "training": digest(LOCK.with_name("listener_focus.json")), "calibration": digest(DESIGN),
            "min_gap_exclusive": cut, "source": "reader_oof", "requested_coverage": CONFIG["rates"][name],
        }
        path.write_text(json.dumps(data, indent=2) + "\n")
        if FocusCue.load(path, TICKS).threshold != cut:
            raise ValueError("Failed to read calibrated profile")
        checks[name] = digest(path)
    return {"profiles": checks, "timing": digest(DEST / "timing.npz"), "design": digest(DESIGN),
            "code": digest(Path(__file__)), "calibration": report}


def read_heads():
    record = json.loads(LOCK.with_name("listener_calibration.json").read_bytes())
    if (record["design"] != digest(DESIGN) or record["code"] != digest(Path(__file__))
            or record["timing"] != digest(DEST / "timing.npz")):
        raise ValueError("Mismatch in learned timing control")
    heads = load_models()
    heads["timing"] = WordFocus.load(DEST / "timing.npz", TICKS)
    if heads["timing"].weights[TIMING:].any():
        raise ValueError("Acoustic weights in timing-only model")
    profiles = {}
    for name, sha in record["profiles"].items():
        path = DEST / (name + ".json")
        if digest(path) != sha:
            raise ValueError("Changed listener threshold")
        profiles[name] = FocusCue.load(path, TICKS)
    return heads, profiles


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    original = load_models()[CONTROL]
    study = package(*calibrate(original, inputs()))
    args.out.write_text(json.dumps(study, indent=2, allow_nan=False) + "\n")
    for k, result in study["calibration"]["outer"].items():
        print(k, study["calibration"]["deploy_cuts"][k], result["fired"], result["correct"], result["no_vote"])
