import hashlib
import io
import json
import math
import time
from bisect import bisect_left, insort
from collections import Counter, deque
from statistics import fmean
from zipfile import ZipFile

from action_transfer import (
    CACHE,
    DATA,
    PILOT,
    checked,
    collect,
    contrast_pairs,
    mixture,
    rank,
)
from action_transfer_icsi import CONFIG, RULE, SPEC, read_meeting
from action_transfer_stream import (
    CUE_FRAMES,
    FRAME_MS,
    HISTORY,
    RATE,
    SILENCE_MS,
    events,
    fixed_rms,
    read_seal,
    seal,
)

BASELINE = CONFIG.with_name("action_transfer_inventory.json")


class RollingRms:
    def __init__(self):
        self.past = deque()
        self.ordered = []

    def level(self, db):
        threshold = -40.0
        if len(self.past) >= 16:
            floor = self.ordered[len(self.past) // 5]
            threshold = min(-30.0, max(-55.0, floor + 10.0))
        if len(self.past) == HISTORY:
            self.ordered.pop(bisect_left(self.ordered, self.past.popleft()))
        self.past.append(db)
        insort(self.ordered, db)
        return min(1.0, max(0.0, 0.5 + (db - threshold) / 20))

    def __call__(self, frame):
        return self.level(decibels(frame))


def decibels(frame):
    from audioop import rms

    return 20 * math.log10(max(1, rms(frame, 2)) / 32768)


def uncontaminated(ref, row):
    stop = row.event.cut - SILENCE_MS
    if abs(stop - row.event.burst - row.cue.start) > RULE["alignment_tolerance_ms"]:
        return False
    return all(x is row.cue for x in ref.between(stop - CUE_FRAMES * FRAME_MS, stop))


def capture_pilot(check):
    traces = []
    frozen = io.BytesIO()

    def reset():
        tracker = RollingRms()
        energy, rolling = bytearray(), bytearray()
        traces.append((energy, rolling))

        def probe(frame):
            db = decibels(frame)
            energy.append(round(2 * (96 + db)))
            rolling.append(int(200 * tracker.level(db)))
            return fixed_rms(frame)

        return probe, None

    key = seal(frozen, PILOT, mixture, reset, "fixed_rms", check)
    if key != json.loads(BASELINE.read_text())["predictions_sha256"]:
        raise ValueError("Failed to reproduce the frozen pilot gate")
    digest = hashlib.sha256()
    for levels, rolling in traces:
        digest.update(levels)
        digest.update(rolling)
    return key, digest.hexdigest(), frozen, traces


def exposure(pairs, clean, levels):
    def compare(metric):
        return fmean(rank(metric(p), metric(n)) for p, n in pairs) if pairs else None

    tight = [(p, n) for p, n in pairs if max(abs(p.duration - n.duration), abs(p.gap - n.gap)) <= FRAME_MS]
    clean_pairs = [(p, n) for p, n in pairs if p in clean and n in clean]
    return {
        "pairs": len(pairs),
        "people": len({p.cue.actor for p, _ in pairs}),
        "word_only_window_and_aligned_start": len(clean_pairs),
        "within_one_frame_duration_and_gap": len(tight),
        "also_within_one_frame_burst": sum(abs(p.event.burst - n.event.burst) <= FRAME_MS for p, n in tight),
        "also_clean": sum(p in clean and n in clean for p, n in tight),
        "rank_duration": compare(lambda r: r.duration),
        "rank_reference_silence": compare(lambda r: r.gap),
        "rank_burst": compare(lambda r: r.event.burst),
        "rank_rms_change": compare(levels.__getitem__),
    }


def sensitivity(check=lambda: None):
    start = time.perf_counter()
    key, trace_sha, frozen, traces = capture_pilot(check)
    elapsed = time.perf_counter() - start
    source = SPEC["source"]
    nxt = checked(DATA / "ICSI_plus_NXT.zip", source["nxt"]["sha256"])
    mrt = checked(CACHE / "original.zip", source["mrt"]["sha256"])
    rows = {"fixed": [], "rolling": []}
    counts = {name: Counter() for name in rows}
    clean = set()
    change = {}
    with ZipFile(nxt) as z, ZipFile(mrt) as headers:
        streams = read_seal(frozen, PILOT, key, "fixed_rms")
        for (name, baseline), (levels, alt) in zip(streams, traces, strict=True):
            check()
            ref = read_meeting(z, headers, name, Counter())
            duration = 1000 * PILOT[name]["samples"] // RATE
            reference = collect(name, ref, duration, Counter())
            for mode, decisions in [("fixed", baseline), ("rolling", list(events(alt, None)))]:
                tally = counts[mode]
                actual = collect(name, ref, duration, tally, decisions)
                observed = {id(x.cue): x.result.target for x in actual}
                for r in reference:
                    target = r.result.target
                    if target is None:
                        continue
                    cls = "wait" if target else "release"
                    tally["projected_" + cls] += 1
                    if id(r.cue) in observed:
                        tally["recovered_" + cls] += 1
                        tally["same_target_" + cls] += observed[id(r.cue)] == target
                for r in actual:
                    if uncontaminated(ref, r):
                        clean.add(r)
                        tally["word_only_window_and_aligned_start"] += 1
                    end = (r.event.cut - SILENCE_MS) // FRAME_MS
                    pulse = levels[max(0, end - CUE_FRAMES) : end].rjust(CUE_FRAMES, b"\0")
                    change[r] = (sum(pulse[-3:]) - sum(pulse[:3])) / 6
                rows[mode].extend(actual)
            del ref
    return {
        "fixed_predictions_sha256": key,
        "prejoin_signals_sha256": trace_sha,
        "replay_wall_seconds": round(elapsed, 4),
        "coverage": counts,
        "views": {
            k: {
                t: exposure(contrast_pairs(v, t), clean, change)
                for t in ("target", "strict_shift", "manual_contrast")
            }
            for k, v in rows.items()
        },
    }


if __name__ == "__main__":
    print(json.dumps(sensitivity(), indent=2, sort_keys=True, allow_nan=False))
