from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from inkling_duplex.interruption import CallSpan, ClipKey, ClipTiming, EndSource, VerifiedWordEnds, interrupted_word_count

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = HERE.with_name("first_audio_v3")
SPEC = json.loads((HERE / "spec.json").read_bytes())
KEY = ClipKey(1, 0, 0, 0)


def load(name):
    data = (SOURCE / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != SPEC["source"][name]:
        raise ValueError(f"Changed source {name}")
    return data


@dataclass(frozen=True)
class Layout:
    timing: ClipTiming
    split: bool

    def credits(self, p):
        timing = self.timing
        lower = sum(len(c.text.split()) for c in timing.calls if c.end <= p)
        upper = sum(len(c.text.split()) for c in timing.calls if c.start < p)
        if timing.bounds(p) != (lower, upper):
            raise ValueError("Call bounds disagree with the replay oracle")
        cursor = p
        previous = 0
        if self.split:
            for i, call in enumerate(timing.calls):
                if call.end <= p:
                    previous += len(call.text.split())
                    continue
                if p <= call.start:
                    return previous, previous, lower, upper
                cursor = p - call.start
                n = call.end - call.start
                packet = ClipTiming(ClipKey(1, 0, 0, i * 2), call.text, n, (CallSpan(call.text, 0, n),))
                if timing.verified is not None:
                    stops = timing.verified.ends[previous:previous + len(call.text.split())]
                    packet = aligned(packet, tuple(s - call.start for s in stops))
                timing = packet
                break
            else:
                return previous, previous, lower, upper
        legacy = round(len(timing.text.split()) * cursor / timing.samples)
        if interrupted_word_count(timing.text, timing.samples, cursor) != legacy:
            raise ValueError("Unexpected default history change")
        actual = interrupted_word_count(timing.text, timing.samples, cursor, clip=timing.clip, timing=timing)
        return previous + legacy, previous + actual, lower, upper


def replay_layout(layout):
    timing = layout.timing
    n = timing.samples
    points = {0, n}
    for step in SPEC["replay"]["grid_samples"]:
        points.update(range(0, n + 1, step))
    for call in timing.calls:
        for edge in (call.start, call.end):
            points.update(edge + d for d in SPEC["replay"]["all_call_and_gap_edges_delta_samples"] if 0 <= edge + d <= n)
    counts = Counter(renders=1, positions=len(points), calls=len(timing.calls))
    prior = 0
    for p in sorted(points):
        old, new, low, high = layout.credits(p)
        counts["known"] += low == high
        counts["unknown"] += low != high
        counts["over_upper"] += old > high
        counts["under_lower"] += old < low
        counts["outside_before"] += not low <= old <= high
        counts["outside_after"] += not low <= new <= high
        counts["known_boundary_errors"] += low == high and new != low
        counts["nonmonotone"] += new < prior
        counts["changed"] += old != new
        counts["changed_inside"] += low <= old <= high and new != old
        for step in SPEC["replay"]["grid_samples"]:
            if p % step == 0:
                counts[f"grid_{step}"] += 1
                counts[f"changed_{step}"] += old != new
        counts["worse_for_possible_count"] += any(abs(new - v) > abs(old - v) for v in range(low, high + 1))
        prior = new
    counts["affected_renders"] = int(counts["changed"] > 0)
    return counts


def render_layout(row, text):
    audio = row["audio"]
    if not all(audio[k] for k in ("same_pcm", "same_prefix", "same_pause", "same_history")):
        raise ValueError("Unverified V3 playback geometry")
    calls = audio["calls"]
    if len(calls) not in (1, 2):
        raise ValueError("Unexpected call count")
    sentences = re.split(r"(?<=[.!?])\s+", text)
    if " ".join(sentences) != text or len(calls) != len(sentences):
        raise ValueError("Unexpected text boundary")
    spans = []
    start = 0
    for sentence, call in zip(sentences, calls, strict=True):
        stop = start + call["created_n"]
        spans.append(CallSpan(sentence, start, stop))
        start = stop + audio["pause_samples"]
    timing = ClipTiming(KEY, text, spans[-1].end, tuple(spans)).after_trim(audio["trimmed_samples"])
    if timing.samples != audio["samples"] or timing.calls[0].end != audio["prefix_samples"]:
        raise ValueError("Trim does not reproduce the delivered clock")
    if audio["pause_samples"] != (4320 if len(calls) == 2 else 0):
        raise ValueError("Unexpected inter-call pause")
    if row["early"] and (len(calls) != 2 or row["arm"] != "B"):
        raise ValueError("Unexpected split playback")
    return Layout(timing, row["early"])


def ledger(data, design):
    manifest, *blocks = [json.loads(line) for line in data.splitlines()]
    seen = set()
    totals = Counter()
    groups = defaultdict(Counter)
    pause_example = None
    for expected, block in zip(manifest["manifest"]["schedule"], blocks, strict=True):
        if block["job"] != expected:
            raise ValueError("Changed block order")
        for row in (block["cold"], *block["warm"]):
            index, arm = row["case"], row["arm"]
            key = (index, arm, row["pair"])
            if key in seen:
                raise ValueError("Repeated trial")
            seen.add(key)
            text = design["fixtures"][index][3]
            layout = render_layout(row, text)
            counts = replay_layout(layout)
            if key == (6, "A", -1):
                first, second = layout.timing.calls
                p = 22 * 768
                legacy, bounded, low, high = layout.credits(p)
                pause_example = dict(
                    case=index, arm=arm, pair=-1, first_end=first.end,
                    second_start=second.start, pulled=p, samples=layout.timing.samples,
                    legacy=legacy, bounded=bounded, lower=low, upper=high,
                )
            totals.update(counts)
            for name in (arm, "split" if layout.split else "whole", f"fixture_{index}",
                         "cold" if row["pair"] == -1 else "warm"):
                groups[name].update(counts)
    plan = SPEC["replay"]
    target = {(i, a, p) for i in range(plan["cases"]) for a in plan["arms"] for p in range(-1, 4)}
    if seen != target or totals["renders"] != plan["renders"]:
        raise ValueError("Missing V3 trial")
    return dict(totals=totals, by_group=dict(groups), pause_example=pause_example)


def aligned(timing, ends):
    verified = VerifiedWordEnds(timing.clip, timing.text, timing.samples, ends, EndSource.SYNTHETIC_MARKERS)
    return ClipTiming(timing.clip, timing.text, timing.samples, timing.calls, verified)


def credit(timing, cursor):
    return interrupted_word_count(timing.text, timing.samples, cursor, clip=timing.clip, timing=timing)


def summarize(rows):
    out = {}
    for name in ("legacy", "bounds_only", "verified"):
        diff = [r[name] - r["complete"] for r in rows.values()]
        out[name] = dict(overcredit=sum(d > 0 for d in diff), undercredit=sum(d < 0 for d in diff),
                         exact=diff.count(0), absolute_error=sum(map(abs, diff)))
    return out


def markers(prior, text):
    cfg = SPEC["markers"]
    step = cfg["word_samples"]
    left, right = text.split(". ")
    left += "."
    n1, n2 = len(left.split()), len(right.split())
    first = step * n1
    start = first + cfg["pause_samples"]
    n = start + step * n2
    calls = (CallSpan(left, 0, first), CallSpan(right, start, n))
    timing = ClipTiming(KEY, text, n, calls)
    ends = tuple(range(step, first + 1, step)) + tuple(range(start + step, n + 1, step))
    verified = aligned(timing, ends)
    report = {}
    for arm in cfg["arms"]:
        layout = Layout(timing, arm == "B")
        exact = Layout(verified, arm == "B")
        rows = {}
        for name, label in prior["faults"]["cuts"][arm].items():
            p = label["position"]
            old, bounded, _, _ = layout.credits(p)
            complete = min(p, first) // step + max(0, p - start) // step
            if (old, complete) != (label["credited"], label["complete"]):
                raise ValueError("Marker reconstruction differs from retained V3")
            if label["stale_samples"] or not label["same_samples"]:
                raise ValueError("V3 marker audio mismatch")
            rows[name] = dict(pulled=p, legacy=old, bounds_only=bounded, verified=exact.credits(p)[1], complete=complete)
        if len(rows) != cfg["cases_per_arm"]:
            raise ValueError("Missing cut")
        report[arm] = dict(cuts=rows, counts=summarize(rows))
    return report


def independent():
    cfg = SPEC["independent"]
    words = cfg["words"]
    report = []
    for first, second, third in cfg["durations"]:
        begin = cfg["leading"]
        middle = begin + first + second
        resume = middle + cfg["pause"]
        end = resume + third
        calls = (CallSpan(" ".join(words[:2]), begin, middle), CallSpan(words[2], resume, end))
        timing = ClipTiming(KEY, " ".join(words), end + cfg["tail"], calls)
        verified = aligned(timing, (begin + first, middle, end))
        layout = Layout(timing, False)
        stats = Counter()
        for p in range(timing.samples + 1):
            truth = int(p >= begin + first) + int(p >= middle) + int(p >= end)
            old, bounded, lo, hi = layout.credits(p)
            stats["positions"] += 1
            stats["legacy_wrong"] += old != truth
            stats["bounds_wrong"] += bounded != truth
            stats["bounds_worse"] += abs(bounded - truth) > abs(old - truth)
            stats["outside"] += not lo <= bounded <= hi
            stats["verified_wrong"] += credit(verified, p) != truth
        report.append(dict(durations=[first, second, third], counts=stats))
    return report


def replay():
    design = json.loads(load("design.json"))
    evidence = ledger(load("records.jsonl"), design)
    cuts = markers(json.loads(load("result.json")), design["fixtures"][0][3])
    controls = independent()
    totals = evidence["totals"]
    gates = {
        "bounds": not any(totals[k] for k in ("outside_after", "known_boundary_errors", "nonmonotone",
                                              "changed_inside", "worse_for_possible_count")),
        "markers": all(s["counts"]["verified"]["absolute_error"] == 0 and all(
            abs(row["bounds_only"] - row["complete"]) <= abs(row["legacy"] - row["complete"])
            for row in s["cuts"].values()) for s in cuts.values()),
        "independent": all(not any(r["counts"][k] for k in ("bounds_worse", "outside", "verified_wrong"))
                           for r in controls),
    }
    files = (HERE / "spec.json", Path(__file__).resolve(), ROOT / "src/inkling_duplex/interruption.py",
             ROOT / "tests/test_synthesis_interruption_v4.py", ROOT / "src/inkling_duplex/live.py",
             ROOT / "scripts/synthesis_first_audio_v3/publication.py")
    identity = {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    return dict(v3=evidence, markers=cuts, independent=controls, gates=gates, sha256=identity,
                real_word_end_accuracy=None, listener_audibility=None, promotion=False)


if __name__ == "__main__":
    result = replay()
    print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))
    sys.exit(0 if all(result["gates"].values()) else 1)
