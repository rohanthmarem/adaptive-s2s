from __future__ import annotations

import argparse
import json
from collections import defaultdict
from hashlib import sha256
from math import ceil

import numpy as np
import soundfile as sf
import soxr
from rapidfuzz.distance import Levenshtein

from build_synthesis_stream import OUT
from spoken_reasoning import digest, write_json
from synthesis_schedule import LEAD, anchor, percentiles, schedule
from synthesis_windows import RATE
from benchmark_synthesis_pacing import MAX_SKIP, SILENT_PEAK, cases_for
from adaptive_s2s.acoustic import HOP_MS, frame_levels_db, speech_mask
from adaptive_s2s.textutil import tokens
from check_synthesis_contour import NUMBER_WORDS, pitch, recognize as word_errors

CALLBACK = RATE * 32 // 1000


def milliseconds(samples):
    return samples * 1000 / RATE


def positioned(record, hold_ms=0, phase=0):
    blocks = record["blocks"]
    first = blocks[0]["ready_s"]
    hold = 0
    if hold_ms and LEAD.fullmatch(record["schedule"][0]["text"]):
        follow = next((b["ready_s"] for b in blocks if b["index"] > 0), record["wall_s"])
        hold = min(hold_ms / 1000, max(0, follow - first))
    stop = 0
    cursor = 0
    for block in blocks:
        earliest = max(block["ready_s"], first + hold)
        tick = phase + CALLBACK * ceil((earliest * RATE - phase) / CALLBACK)
        start = max(stop, tick)
        size = block["samples"]
        yield dict(
            start=start, stop=start + size, gap=start - stop if cursor else 0,
            left=cursor, right=cursor + size, index=block["index"],
        )
        stop = start + size
        cursor += size


def playback(audio, timings):
    if len(audio) != timings[-1]["right"]:
        raise ValueError("PCM length disagrees with timed blocks")
    origin = timings[0]["start"]
    result = np.zeros(timings[-1]["stop"] - origin, dtype=np.float32)
    for item in timings:
        result[item["start"] - origin:item["stop"] - origin] = audio[item["left"]:item["right"]]
    return result


def active(audio):
    locations = np.flatnonzero(speech_mask(frame_levels_db(audio, RATE)))
    if not len(locations):
        raise ValueError("Missing speech")
    return locations * HOP_MS


def voice_anchor(record, transcription):
    def normalized(words):
        return [NUMBER_WORDS.get(word, word) for word in words]

    target = normalized(tokens(record["text"]))
    skip = anchor(record["text"])
    start = len(tokens(" ".join(record["text"].split()[:skip])))
    heard = [(word, part["start"]) for part in transcription["words"] for word in tokens(part["text"])]
    source = normalized([word for word, at in heard])
    for tag, i, j, left, right in Levenshtein.opcodes(target, source):
        if tag == "equal" and i <= start < j:
            return heard[left + start - i][1] * 1000
    return None


def measure(record, audio, transcript=None, hold_ms=0, phase=0):
    timing = list(positioned(record, hold_ms, phase))
    played = playback(audio, timing)
    onsets = active(played)
    first = milliseconds(timing[0]["start"])
    remaining = anchor(record["text"])
    for index, phrase in enumerate(record["schedule"]):
        length = len(phrase["text"].split())
        if remaining < length:
            break
        remaining -= length
    start = next(t["start"] for t in timing if t["index"] == index) - timing[0]["start"]
    content = milliseconds(start) + active(played[start:])[0]
    gaps = [milliseconds(t["gap"]) for t in timing]
    internal = [milliseconds(b["gap"]) for a, b in zip(timing, timing[1:]) if a["index"] == b["index"]]
    lead = None if transcript is None else voice_anchor(record, transcript)
    return dict(
        ready_ms=record["blocks"][0]["ready_s"] * 1000,
        onset_ms=first + float(onsets[0]), content_phrase_ms=first + float(content),
        content_word_ms=None if lead is None else first + max(float(content), lead),
        final_ms=milliseconds(timing[-1]["stop"]), last_ready_ms=record["wall_s"] * 1000,
        gap_ms=sum(gaps), max_gap_ms=max(gaps), internal_gap_ms=sum(internal),
        longest_quiet_ms=float(max(np.diff(onsets), default=HOP_MS)) - HOP_MS,
        cpu_ms=record["cpu_s"] * 1000, lag_ms=record["max_lag_ms"], duration_ms=milliseconds(len(audio)),
        first_synth_ms=(record["blocks"][0]["ready_s"] - record["schedule"][0]["preview_s"]) * 1000,
    )


def load(directory, case, arm):
    path = directory / arm / (case["id"] + ".json")
    record = json.loads(path.read_text())
    wav = path.with_suffix(".wav")
    signal, rate = sf.read(wav, dtype="float32")
    if (
        rate != RATE or signal.ndim != 1 or not np.isfinite(signal).all() or not np.any(signal)
        or record["schedule"] != schedule(case) or record["speed"] != case["speed"]
        or record["pcm_sha256"] != digest(wav) or record["arm"] != arm or record["text"] != case["text"]
        or record["id"] != case["id"] or [s for t, s in record["confirmations"]] != [p["text"] for p in schedule(case)]
    ):
        raise ValueError(f"Invalid record {path}")
    return record, signal


def asr_key(audio):
    return sha256(audio.tobytes()).hexdigest()


def recognize(directory, hold_ms=0):
    from benchmark_spoken_reasoning import recognition

    settings = json.loads((directory / "config.json").read_text())
    recognizer = None
    count = 0
    for case in cases_for(settings["panel"]):
        for arm in settings["arms"]:
            record, audio = load(directory, case, arm)
            hold = 0 if arm == settings["arms"][0] else hold_ms
            played = playback(audio, list(positioned(record, hold)))
            path = OUT / "recognition" / (asr_key(played) + ".json")
            if path.exists():
                continue
            if recognizer is None:
                recognizer = recognition()
            result = recognizer.transcribe(soxr.resample(played, RATE, 16000))
            write_json(path, dict(
                text=result.text, words=[dict(text=w.text, start=float(w.start), end=float(w.end)) for w in result.words],
            ))
            count += 1
            if count % 10 == 0:
                print(count, case["id"], arm, flush=True)
    print(f"New independent transcripts {count}")


def pitch_frames(signal):
    mono = soxr.resample(signal, RATE, 16000).astype(np.float64)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(mono, 256), 512)[::160]
    db = 10 * np.log10(np.maximum(1e-12, np.mean(frames ** 2, axis=1)))
    return pitch(frames, speech_mask(db))[0], db


def aligned_quality(reference, candidate, record):
    original = reference
    removals = [(r["drop"], r["text"]) for r in record["renders"] if "drop" in r]
    peak_removed = 0.0
    if removals:
        if (
            [p["text"] for p in record["schedule"]] != [text for drop, text in removals]
            or sum(drop for drop, text in removals) > MAX_SKIP
            or len(removals) != len(record["blocks"])
        ):
            raise ValueError("Invalid low-energy trimming record")
        pieces = []
        cursor = 0
        for block, (drop, text) in zip(record["blocks"], removals, strict=True):
            peak_removed = max(peak_removed, float(np.abs(reference[cursor:cursor + drop]).max(initial=0)))
            cursor += drop
            pieces.append(reference[cursor:cursor + block["samples"]])
            cursor += block["samples"]
        if cursor != len(reference) or peak_removed >= SILENT_PEAK:
            raise ValueError("A change outside the allowed quiet lead was detected")
        reference = np.concatenate(pieces)
    frames = min(len(reference), len(candidate))
    a, b = reference[:frames].astype(float), candidate[:frames].astype(float)
    snr = 10 * np.log10(np.mean(a * a) / max(1e-16, np.mean((a - b) ** 2)))
    fa, da = pitch_frames(a)
    fb, db = pitch_frames(b)
    voiced = (fa > 0) & (fb > 0)
    deviation = np.zeros_like(fa)
    deviation[voiced] = np.abs(12 * np.log2(fa[voiced] / fb[voiced]))
    boundaries = []
    for index in range(len(record["schedule"])):
        blocks = [block for block in record["blocks"] if block["index"] == index]
        if len(blocks) > 1:
            start = sum(block["samples"] for block in record["blocks"] if block["index"] < index)
            boundaries.append(start + blocks[0]["samples"])
    seam = np.zeros_like(voiced)
    for point in boundaries:
        frame = int(round(point / 240))
        seam[max(frame - 5, 0):frame + 10] = True
    event_drift = [
        abs(event["lead_head"] - event["trim_head"])
        for item in record["renders"] for event in item["events"] if "lead_head" in event
    ]
    return dict(
        exact=bool(np.array_equal(original, candidate)), retained_exact=bool(np.array_equal(reference, candidate)),
        snr_db=float(snr), peak_removed=peak_removed, hits=sum(r.get("hit", False) for r in record["renders"]),
        drift_ms=milliseconds(abs(len(original) - len(candidate))),
        head_drift_ms=milliseconds(max(event_drift, default=0)), joins=len(boundaries),
        joint=int(voiced.sum()), octave=int((deviation >= 6).sum()),
        voiced_mae_st=float(deviation[voiced].mean()) if voiced.any() else None,
        seam_mae_st=float(deviation[voiced & seam].mean()) if (voiced & seam).any() else None,
        boundary_level_mae_db=float(abs(da[seam] - db[seam]).mean()) if seam.any() else None,
        boundary_voice_flips=int(((fa > 0) != (fb > 0))[seam].sum()),
        peak=float(np.max(abs(candidate))), peak4=float(np.max(abs(soxr.resample(candidate, RATE, 4 * RATE)))),
        overrange=bool(np.max(abs(candidate)) >= 1),
    )


def summarize(items):
    metrics = {key: percentiles(row[key] for row in items if row[key] is not None) for key in items[0]}
    for threshold in (0, 80, 250, 500):
        metrics[f"gap_turns_gt_{threshold}"] = sum(row["max_gap_ms"] > threshold for row in items)
    metrics["internal_underruns"] = sum(row["internal_gap_ms"] > 0 for row in items)
    metrics["gap_total_ms"] = round(sum(row["gap_ms"] for row in items), 3)
    return metrics


def difference(first, second):
    changes = {}
    for key in first[0]:
        deltas = [
            b[key] - a[key] for a, b in zip(first, second, strict=True) if a[key] is not None and b[key] is not None
        ]
        if deltas:
            changes[key] = dict(
                **percentiles(deltas), mean=round(sum(deltas) / len(deltas), 3),
                earlier=sum(v < -1e-5 for v in deltas), later=sum(v > 1e-5 for v in deltas),
            )
    return changes


def summarize_quality(items):
    keys = ("snr_db", "drift_ms", "head_drift_ms", "voiced_mae_st", "seam_mae_st", "boundary_level_mae_db", "peak4")
    totals = ("exact", "retained_exact", "hits", "joint", "octave", "boundary_voice_flips", "overrange", "joins")
    return {
        **{key: percentiles(r[key] for r in items if r[key] is not None) for key in keys},
        **{key: sum(r[key] for r in items) for key in totals},
        "max_duration_delta_ms": max(r["drift_ms"] for r in items),
        "max_removed_peak": max(r["peak_removed"] for r in items),
        "peak4_overrange": sum(r["peak4"] >= 1 for r in items),
        "changed_size": sum(bool(r["drift_ms"]) for r in items),
    }


def summarize_arm(sample, baseline, *, acoustic, asr):
    if [(r["id"], r["group"]) for r in sample] != [(r["id"], r["group"]) for r in baseline]:
        raise ValueError("Mismatched turns across arms")
    observed = [r["metrics"] for r in sample]
    comparison = dict(n=len(sample), timing=summarize(observed))
    if sample[0]["arm"] != baseline[0]["arm"]:
        comparison["paired"] = difference([r["metrics"] for r in baseline], observed)
    if acoustic:
        comparison["quality"] = summarize_quality([r["quality"] for r in sample])
    if asr:
        scores = {k: sum(r["asr"][k] for r in sample) for k in ("words", "errors", "number_normalized_errors")}
        scores["new_error_turns"] = sum(
            r["asr"]["number_normalized_errors"] > b["asr"]["number_normalized_errors"]
            for r, b in zip(sample, baseline, strict=True)
        )
        scores["changed"] = sum(
            r["asr"]["transcript"] != b["asr"]["transcript"] for r, b in zip(sample, baseline, strict=True)
        )
        comparison["asr"] = scores
    return comparison


def report(directory, *, asr=False, hold_ms=0, phase=0, acoustic=True):
    settings = json.loads((directory / "config.json").read_text())
    reference = settings["arms"][0]
    records = []
    for case in cases_for(settings["panel"]):
        base_audio = None
        for arm in settings["arms"]:
            item, audio = load(directory, case, arm)
            if arm == reference:
                base_audio = audio
            hold = 0 if arm == reference else hold_ms
            transcription = None
            audit = None
            if asr:
                played = playback(audio, list(positioned(item, hold, phase)))
                path = OUT / "recognition" / (asr_key(played) + ".json")
                transcription = json.loads(path.read_text())
                audit = word_errors(case["text"], transcription["text"])
            records.append(dict(
                id=case["id"], arm=arm, suite=case["suite"], group=case["group"],
                metrics=measure(item, audio, transcription, hold, phase),
                quality=aligned_quality(base_audio, audio, item) if acoustic else None, asr=audit,
            ))
    groups = defaultdict(list)
    for row in records:
        groups[row["suite"]].append(row)
        groups["all"].append(row)
    result = dict(settings=settings, hold_ms=hold_ms, phase=phase, summaries={})
    for name, cases in groups.items():
        baseline = [r for r in cases if r["arm"] == reference]
        by_arm = {}
        for arm in settings["arms"]:
            sample = [r for r in cases if r["arm"] == arm]
            by_arm[arm] = summarize_arm(sample, baseline, acoustic=acoustic, asr=asr)
        result["summaries"][name] = by_arm
    return result, records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--asr", action="store_true")
    parser.add_argument("--hold-ms", type=int, default=0)
    parser.add_argument("--phase", type=int, default=0)
    parser.add_argument("--timing-only", action="store_true")
    args = parser.parse_args()
    directory = OUT / args.name
    result, records = report(
        directory, asr=args.asr, hold_ms=args.hold_ms, phase=args.phase, acoustic=not args.timing_only,
    )
    tag = f"{args.hold_ms}-{args.phase}" + ("-asr" if args.asr else "") + ("-timing" if args.timing_only else "")
    write_json(directory / f"details-{tag}.json", records)
    write_json(directory / f"result-{tag}.json", result)
    for arm, data in result["summaries"]["all"].items():
        print(arm, data["timing"]["onset_ms"], data["timing"]["content_phrase_ms"], data["timing"]["gap_total_ms"],
              data.get("asr", {}), data.get("quality", {}).get("snr_db"))
