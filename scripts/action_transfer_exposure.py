import argparse
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import action_transfer_contour as c
import action_transfer_draft as draft
import action_transfer_readout as ro
import numpy as np
from action_transfer_audit import speakers
from action_transfer_icsi import digest
from action_transfer_stage import atomic, audio_path

TARGET = c.OUT / "exposure.json"


def followup(spans, track, cut, trace):
    if cut % draft.FRAME_MS:
        raise ValueError("Not a decision frame")
    start = cut // draft.FRAME_MS
    tail = trace[track, start : start + ro.HORIZON // draft.FRAME_MS]
    if len(tail) * draft.FRAME_MS != ro.HORIZON:
        return {"censored": True}
    nearby = [x for x in spans if x[2] == track and x[0] < cut + ro.HORIZON and x[1] > cut]
    known = [x for x in nearby if x[4] in {"complete", "incomplete", "backchannel", "wait"}]
    return {
        "censored": False,
        "manual_ongoing": any(x[0] < cut for x in known),
        "manual_new_start": any(x[0] >= cut for x in known),
        "manual_any": bool(known),
        "includes_unknown": len(known) != len(nearby),
        "four_loud_frames": np.count_nonzero(tail >= c.ON) >= 4,
    }


def counts(signals, mask):
    return dict(Counter(k for i in np.flatnonzero(mask) for k, value in signals[i].items() if value))


def tally(signals, scored, safe, issued, seconds):
    if not len(signals) == len(scored) == len(issued) or scored.sum() != len(safe):
        raise ValueError("Unreconciled risk population")
    known = issued[scored]
    wrong = int((known & ~safe).sum())
    unknown = int((issued & ~scored).sum())
    total = int(issued.sum())
    return {
        "launched": total,
        "per_channel_hour": ro.ratio(3600 * total, seconds),
        "launched_scored": int(known.sum()),
        "launched_unscored": unknown,
        "known_false": wrong,
        "fraction_unscored": ro.ratio(unknown, total),
        "unsafe_fraction_identification_bounds": [ro.ratio(wrong, total), ro.ratio(wrong + unknown, total)],
        "observations_all": counts(signals, issued),
        "observations_unscored": counts(signals, issued & ~scored),
    }


def verified_inputs(row, keys, need_unit):
    raw_path = draft.cache_path(row, "raw")
    with np.load(raw_path, allow_pickle=False) as z:
        if z["signature"].item() != draft.stamp(row, "raw") or not np.array_equal(keys, z["ids"]):
            raise ValueError("Raw decision keys changed")
        trace = z["trace"]
        clock = z["timing"]
        data = {
            "clock": clock,
            "raw": z["ordered"],
            "rhythm": c.rhythm(trace, keys, clock),
            "edge": c.edge(z["frames"], clock),
        }
    if need_unit:
        path = draft.cache_path(row, "unit232")
        with np.load(path, allow_pickle=False) as z:
            if z["signature"].item() != draft.stamp(row, "unit232", digest(raw_path)) or not np.array_equal(
                keys, z["ids"]
            ):
                raise ValueError("Unit decision keys changed")
            data["unit"] = z["ordered"]
    return data, trace


def by_track(population, safe, scores, issued):
    if len(population) != len(safe) or not np.all(population > 0):
        raise ValueError("Lost labeled actor")
    summary = {}
    for name, mask in (("single", population == 1), ("multiple", population > 1)):
        summary[name] = {
            "n": int(mask.sum()),
            "safe": int(safe[mask].sum()),
            "auc": ro.auc(safe[mask], scores[mask]),
            "coverage": ro.share(issued, mask & safe)["rate"],
            "fpr": ro.share(issued, mask & ~safe)["rate"],
        }
    return summary


def run(expected, validation):
    choices, models = c.read_selection(expected)
    if not validation or digest(c.HOLD) != validation:
        raise ValueError("Expected recorded development validation")
    report = json.loads(c.HOLD.read_text())
    selected = choices["selected"]
    saved = c.OUT / "development.npz"
    if (
        report["selected"] != selected
        or report["lock_sha256"] != expected
        or digest(saved) != report["scores_sha256"]
    ):
        raise ValueError("Unmatched training or validation artifacts")
    dev = ro.decisions("dev")
    for key in ("decision_digest", "label_digest", "gates", "scored"):
        if report["data"][key] != dev.report[key]:
            raise ValueError("Changed development population")
    arms = ["raw", selected]
    signals = []
    matched = []
    population = []
    seconds = 0.0
    predictions = {k: [] for k in arms}
    for row, keys, idx in zip(dev.rows, dev.clip_ids, dev.selections, strict=True):
        if not len(keys):
            labels = json.loads(audio_path(row).with_suffix(".labels").read_text())
            seconds += labels["channels"] * labels["samples"] / draft.RATE
            continue
        data, trace = verified_inputs(row, keys, "unit" in c.ARCH[selected]["blocks"])
        for arm in arms:
            inputs = c.design(arm, data, np.arange(len(keys)))
            predictions[arm].append(models[arm].scores(inputs))
        labels = json.loads(audio_path(row).with_suffix(".labels").read_text())
        seconds += labels["channels"] * labels["samples"] / draft.RATE
        per_track = speakers(labels["spans"], labels["channels"])
        population.extend(per_track[ch] for ch in keys[idx, 0])
        signals.extend(followup(labels["spans"], ch, cut, trace) for ch, cut in keys.tolist())
        available = np.zeros(len(keys), bool)
        available[idx] = True
        matched.append(available)
    scored = np.concatenate(matched)
    if len(signals) != dev.report["gates"] or scored.sum() != dev.report["scored"]:
        raise ValueError("Lost development decisions")
    result = {
        "channel_seconds": seconds,
        "gates": len(signals),
        "scored": int(scored.sum()),
        "unscored": int((~scored).sum()),
        "all_unscored_followup": counts(signals, ~scored),
        "head_lock_sha256": expected,
        "validation_sha256": validation,
        "source_sha256": digest(Path(__file__)),
        "metrics": {},
    }
    with np.load(saved, allow_pickle=False) as baseline:
        if baseline["signature"].item() != dev.report["decision_digest"]:
            raise ValueError("Lost scored decision order")
        for arm in arms:
            scores = np.concatenate(predictions[arm])
            if not np.isfinite(scores).all() or not np.allclose(
                scores[scored], baseline[arm], rtol=1e-6, atol=1e-6
            ):
                raise ValueError("Failed to reproduce scored values")
            scores[scored] = baseline[arm]
            result["metrics"][arm] = {}
            for policy in ("frozen", "matched"):
                record = report[policy]["metrics"][arm]
                issued = ro.launch(scores, record["cut"])
                table = tally(signals, scored, dev.safe, issued, seconds)
                table["labeled_tracks"] = by_track(
                    np.asarray(population), dev.safe, scores[scored], issued[scored]
                )
                if table["known_false"] != record["false"] or table["launched_scored"] != record["launch"]:
                    raise ValueError("Scored action mismatch")
                result["metrics"][arm][policy] = table
    result["ended_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
    atomic(TARGET, result)
    print("audited", len(signals), digest(TARGET), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", required=True)
    parser.add_argument("--validation", required=True)
    args = parser.parse_args()
    run(args.lock, args.validation)
