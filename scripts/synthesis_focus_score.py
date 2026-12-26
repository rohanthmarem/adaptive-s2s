from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soxr
from rapidfuzz.distance import Levenshtein

from synthesis_focus_render import MAIN, clip_id, onset, read, waveform
from synthesis_focus_study import ARMS, MODES, OUT, PROTOCOL, RATE, RESULTS, SEED, digest, draws, frozen, write_json
from adaptive_s2s.textutil import tokens
from check_synthesis_contour import pitch


def stats(values):
    x = np.asarray([n for n in values if n is not None], dtype=float)
    if not len(x):
        return dict(n=0)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite focus measurement")
    return dict(
        n=len(x), mean=round(float(x.mean()), 4), p50=round(float(np.median(x)), 4),
        p95=round(float(np.percentile(x, 95)), 4),
    )


def word_features(segment):
    signal = soxr.resample(segment, RATE, 16000).astype(np.float64)
    signal = np.pad(signal, (0, max(0, 512 - len(signal))))
    frames = np.lib.stride_tricks.sliding_window_view(signal, 512)[::80]
    db = 10 * np.log10(np.maximum(1e-12, np.mean(frames ** 2, axis=1)))
    f0, _ = pitch(frames, db >= max(-55, db.max() - 30))
    voiced = f0[f0 > 0]
    return dict(
        rms_db=float(10 * np.log10(max(1e-12, np.mean(segment.astype(float) ** 2)))),
        f0_median_st=float(12 * np.log2(np.median(voiced))) if len(voiced) else None,
        f0_p90_st=float(12 * np.log2(np.percentile(voiced, 90))) if len(voiced) else None,
    )


def signal_features(audio):
    return dict(
        peak=float(np.max(abs(audio))), peak_8x=float(np.max(abs(soxr.resample(audio, RATE, 8 * RATE)))),
        onset_ms=onset(audio),
    )


def acoustic_pair(before, after, original, edited, index, other):
    added = len(after) - len(before)
    if added != edited["added"]:
        raise ValueError("Inconsistent output length")
    if not original["words"]:
        if not np.array_equal(before, after):
            raise ValueError("Unaligned word affected the output")
        return dict(duration_ms=0, changed=False, outside=False, sibling_changed=False)
    old = original["words"][index]
    new = edited["words"][index]
    start, stop = old["start"], old["end"]
    if (start, stop + added, old["text"]) != (new["start"], new["end"], new["text"]):
        raise ValueError("Target boundaries changed outside the requested edit")
    outside = not (
        np.array_equal(before[:start], after[:start]) and np.array_equal(before[stop:], after[stop + added:])
    )
    a, b = original["words"][other], edited["words"][other]
    sibling = not np.array_equal(before[a["start"]:a["end"]], after[b["start"]:b["end"]])
    neutral = word_features(before[start:stop])
    altered = word_features(after[start:stop + added])
    deltas = {
        k: (altered[k] - v if v is not None and altered[k] is not None else None)
        for k, v in neutral.items()
    }
    jumps = [
        abs((float(after[j]) - after[j - 1]) - (float(before[i]) - before[i - 1]))
        for i, j in ((start, start), (stop, stop + added)) if 0 < i < len(before)
    ]
    return dict(
        changed=not np.array_equal(before, after), duration_ms=1000 * added / RATE, outside=outside,
        sibling_changed=sibling, boundary_jump=float(max(jumps, default=0)), **deltas,
    )


def alignment(words, heard):
    target = [t.casefold().replace("’", "'") for t in words]
    parts = [tokens(w["text"]) for w in heard]
    source = [token for group in parts for token in group]
    indices = [i if len(group) == 1 else None for i, group in enumerate(parts) for token in group]
    aligned = {}
    for tag, left, right, first, _ in Levenshtein.opcodes(target, source):
        if tag != "equal":
            continue
        for i in range(left, right):
            word = target[i]
            j = indices[first + i - left]
            if j is not None and target.count(word) == source.count(word):
                aligned[i] = j
    return aligned


def read_scores(folder, kind, key):
    result = read(folder / kind / (key + ".json"))
    if result["pcm_sha256"] != key:
        raise ValueError("Scores refer to the wrong waveform")
    return result


def transcription(folder, row, item, detector):
    key = item["pcm_sha256"]
    asr = read_scores(folder, "asr", key)
    words = asr["words"]
    aligned = alignment(row["words"], words)
    output = dict(
        words=len(tokens(row["text"])), errors=Levenshtein.distance(tokens(row["text"]), tokens(asr["text"])),
        matched={k: i in aligned for k, i in row["targets"].items()},
    )
    if detector:
        scored = read_scores(folder, "detector", key)["words"]
        if [w["text"] for w in scored] != [w["text"] for w in words]:
            raise ValueError("Unexpected change to the ASR word sequence")
        output["scores"] = {
            k: scored[aligned[i]]["focus_id"] if i in aligned else None for k, i in row["targets"].items()
        }
        if any(v is not None and not 1 <= v <= 255 for v in output["scores"].values()):
            raise ValueError("Invalid detector score")
    return output


def observe(folder, row, arms, detector):
    name = row["pair"] + ".json"
    original = read(folder / "original" / name)
    timed = read(folder / "timed" / name)
    for field in ("pair", "voice", "speed", "text"):
        if row[field] != original[field] or row[field] != timed[field]:
            raise ValueError("Mismatched synthesis inputs")
    reference = timed["clips"]["neutral"]
    before = waveform(folder, reference)
    if timed["pcm_sha256"] != reference["pcm_sha256"]:
        raise ValueError("Neutral control changed")
    if reference["words"] and [w["text"] for w in reference["words"]] != row["words"]:
        raise ValueError("Mismatched word mapping")
    variants = {}
    for arm in ARMS:
        item = timed["clips"][arm]
        if clip_id(row, arm) != item["id"]:
            raise ValueError("Clip IDs changed")
        wave = before if arm == "neutral" else waveform(folder, item)
        values = signal_features(wave) | dict(status=item["status"], dsp=item["latency"])
        if arm != "neutral":
            side = arm[-1]
            other = "b" if side == "a" else "a"
            values.update(acoustic_pair(
                before, wave, reference, item, row["targets"][side], row["targets"][other],
            ))
        if arm in arms:
            values["asr"] = transcription(folder, row, item, detector)
        variants[arm] = values
    return dict(
        id=row["id"], pair=row["pair"], suite=row["suite"], voice=row["voice"], speed=row["speed"],
        mapped=bool(reference["words"]), exact=original["pcm_sha256"] == reference["pcm_sha256"],
        original=original["latency"], original_onset_ms=original["onset_ms"], timed=timed["latency"], variants=variants,
    )


def recognition_stats(items):
    before, after = zip(*[(a["asr"], b["asr"]) for a, b, side in items])
    words = sum(a["words"] for a in before)
    errors = sum(b["errors"] for b in after)
    baseline = sum(a["errors"] for a in before)
    return dict(
        words=words, errors=errors, reference_errors=baseline, delta_wer=round((errors - baseline) / words, 6),
        new_error_turns=sum(b["errors"] > a["errors"] for a, b in zip(before, after)),
        fewer_error_turns=sum(b["errors"] < a["errors"] for a, b in zip(before, after)),
        targets=len(items), target_recall=sum(b["asr"]["matched"][side] for a, b, side in items) / len(items),
        baseline_target_recall=sum(a["asr"]["matched"][side] for a, b, side in items) / len(items),
    )


def cluster_rate(records):
    groups = defaultdict(list)
    for key, score in records:
        groups[key].append(score)
    sizes = np.array([len(g) for g in groups.values()])
    sums = np.array([sum(g) for g in groups.values()])
    rng = np.random.default_rng(SEED)
    index = rng.integers(len(groups), size=(5000, len(groups)))
    boot = sums[index].sum(1) / sizes[index].sum(1)
    return dict(
        n=len(records), sentences=len(groups), rate=float(sums.sum() / sizes.sum()),
        ci95=np.percentile(boot, [2.5, 97.5]).round(4).tolist(),
    )


def detector_stats(records, mode):
    comparisons, lifts, choices, outcomes = [], [], [], []
    for row in records:
        sample = row["variants"]
        a, b, base = [sample[k]["asr"]["scores"] for k in (mode + "_a", mode + "_b", "neutral")]
        for side, other, r in (("a", "b", a), ("b", "a", b)):
            if r[side] is not None and base[side] is not None:
                lifts.append(r[side] - base[side])
            if None not in r.values():
                choices.append((r[side] > r[other]) + 0.5 * (r[side] == r[other]))
        delta = None
        if None not in a.values() and None not in b.values():
            delta = (a["a"] - a["b"]) - (b["a"] - b["b"])
        comparisons.append(delta)
        outcomes.append((row["id"], int(delta is not None and delta > 0)))
    counts = Counter("missing" if v is None else "win" if v > 0 else "tie" if not v else "loss" for v in comparisons)
    observed = len(records) - counts["missing"]
    return dict(
        counts=dict(counts), primary_margin=stats(comparisons), strict_rate=cluster_rate(outcomes),
        covered_half_tie_rate=(counts["win"] + 0.5 * counts["tie"]) / observed if observed else None,
        target_lift=stats(lifts), individual_clip_choice=stats(choices),
    )


def summarize(records, mode):
    items = [
        (r["variants"]["neutral"], r["variants"][mode + "_" + side], side)
        for r in records for side in ("a", "b")
    ]
    result = dict(
        pairs=len(records), mapped=sum(r["mapped"] for r in records), exact_neutral=sum(r["exact"] for r in records),
        status=dict(Counter(b["status"] for a, b, _ in items)), changed=sum(b["changed"] for a, b, _ in items),
        outside=sum(b["outside"] for a, b, _ in items), sibling_changed=sum(b["sibling_changed"] for a, b, _ in items),
        max_boundary_jump=max(b.get("boundary_jump", 0) for a, b, _ in items),
        max_peak=max(b["peak"] for a, b, _ in items), max_peak_8x=max(b["peak_8x"] for a, b, _ in items),
        new_overrange=sum(a["peak_8x"] < 1 <= b["peak_8x"] for a, b, _ in items),
        overrange=sum(b["peak_8x"] >= 1 for a, b, _ in items),
        max_added_ms=max(b["duration_ms"] for a, b, _ in items),
        acoustics={k: stats(b.get(k) for a, b, _ in items) for k in (
            "duration_ms", "rms_db", "f0_median_st", "f0_p90_st", "peak_8x", "boundary_jump",
        )},
    )
    for clock in ("wall_ms", "cpu_ms"):
        cost = [b["dsp"][clock] for a, b, _ in items]
        original = [r["original"][clock] for r in records]
        captured = [r["timed"][clock] for r in records]
        total = [captured[i // 2] + v for i, v in enumerate(cost)]
        result[clock] = dict(
            original=stats(original), capture=stats(captured), dsp=stats(cost), capture_plus_dsp=stats(total),
            delta=stats(v - original[i // 2] for i, v in enumerate(total)),
        )
        if clock == "wall_ms":
            result["audible_ms"] = dict(
                original=stats(r["original"][clock] + r["original_onset_ms"] for r in records),
                capture_plus_dsp=stats(total[i] + b["onset_ms"] for i, (a, b, side) in enumerate(items)),
            )
    if "asr" in items[0][1]:
        result["recognition"] = recognition_stats(items)
        if "scores" in items[0][1]["asr"]:
            result["detector"] = detector_stats(records, mode)
    return result


def run(folder, arms, detector):
    settings = read(folder / "config.json")
    if settings["protocol"] != frozen():
        raise ValueError("Unregistered run")
    records = [observe(folder, row, arms, detector) for row in draws()]
    groups = {"all": records}
    for key in ("suite", "voice"):
        for value in sorted({r[key] for r in records}):
            groups[value] = [r for r in records if r[key] == value]
    summary = {k: {m: summarize(rows, m) for m in MODES} for k, rows in groups.items()}
    thresholds = read(PROTOCOL)["design"]["checks_for_followup"]
    main = summary["all"]["accent"]
    checks = dict(
        neutral_equal=main["exact_neutral"] == len(records),
        mapped=main["mapped"] / len(records) >= thresholds["minimum_mapped_fraction"],
        unaffected=main["outside"] == main["sibling_changed"] == 0,
        peaks=main["new_overrange"] <= thresholds["new_8x_overrange"],
        warm=main["wall_ms"]["dsp"]["p95"] <= thresholds["max_warm_dsp_p95_ms"],
        asr=main["recognition"]["delta_wer"] <= thresholds["max_added_wer"] if arms else None,
        detector=(
            main["detector"]["strict_rate"]["ci95"][0] > thresholds["detector_strict_rate_lower_ci_gt"]
            if detector else None
        ),
    )
    report = dict(
        settings=settings, scorer=digest(Path(__file__)), checks=checks,
        detector=read(folder / "detector.json") if detector else None,
        asr_arms=list(arms), listeners=False, hardware_playback=False, summaries=summary,
    )
    write_json(folder / "measurements.json", records)
    write_json(folder / "report.json", report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--name", required=True)
    cli.add_argument("--asr", choices=("none", "main", "all"), default="none")
    cli.add_argument("--detector", action="store_true")
    cli.add_argument("--save", action="store_true")
    args = cli.parse_args()
    if Path(args.name).name != args.name or args.name in {"", ".."} or (args.detector and args.asr == "none"):
        cli.error("Expected a local run name and ASR before word scoring")
    arms = {"none": (), "main": MAIN, "all": ARMS}[args.asr]
    report = run(OUT / args.name, arms, args.detector)
    if args.save:
        write_json(RESULTS / f"focus_{args.name}.json", report)
    print(report["checks"])
    print(report["summaries"]["all"]["accent"])
