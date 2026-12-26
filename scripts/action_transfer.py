import argparse
import io
import json
import math
import re
import time
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile

from action_transfer_icsi import (
    CONFIG,
    RULE,
    SPEC,
    Outcome,
    Span,
    choose,
    digest,
    read_meeting,
)
from action_transfer_stream import RATE, SILENCE_MS, Event, fixed_rms, read_seal, seal

ROOT = CONFIG.parents[2]
DATA = ROOT / "data/conversation/icsi"
CACHE = ROOT / "out/encoder_v6/icsi"
PILOT = SPEC["split"]["pilot_manifest"]
MATCH = SPEC["scoring"]
RANK_ONLY = {"duration", "reference_silence", "burst", "recent_voice", "recent_level", "increment"}


@dataclass(frozen=True, slots=True)
class Observation:
    meeting: str
    cue: Span
    result: Outcome
    event: Event | None

    @property
    def duration(self):
        return self.cue.end - self.cue.start

    @property
    def gap(self):
        return self.event.cut - self.cue.end if self.event else SILENCE_MS

    def scores(self):
        values = {
            "always_release": -1,
            "always_wait": 1,
            "duration": self.duration,
            "reference_silence": self.gap,
        }
        if self.event:
            values.update(
                burst=self.event.burst,
                recent_voice=self.event.recent_voice,
                recent_level=self.event.recent_level,
            )
            if self.event.prediction is not None:
                text, binary, soft, base, delta = self.event.prediction
                values.update(
                    text=text,
                    binary=binary,
                    continuous=soft,
                    text_timing=base,
                    increment=delta,
                    natural=base + delta,
                )
        return values


def collect(name, reference, duration, counts, decisions=None, isolated=False):
    rows = []
    ticks = [e.cut for e in decisions] if decisions is not None else []
    used = set()
    tol = RULE["alignment_tolerance_ms"]
    for cue in reference.cues:
        counts["linked_tokens"] += 1
        event = None
        cut = cue.end + SILENCE_MS
        if decisions is not None:
            i = bisect_left(ticks, cut - tol)
            if i == len(ticks) or ticks[i] > cut + tol:
                counts["no_gate_near_end"] += 1
                continue
            if i + 1 < len(ticks) and ticks[i + 1] <= cut + tol:
                raise ValueError("Ambiguous gate timing")
            event = decisions[i]
            cut = event.cut
        result = choose(reference, cue, cut, duration, isolated)
        if result.reason:
            counts[result.reason.value] += 1
            continue
        if event and cut in used:
            raise ValueError("Multiple lexical anchors for one gate")
        used.add(cut)
        rows.append(Observation(name, cue, result, event))
    counts["joined"] += len(rows)
    if decisions is not None:
        counts["all_gate_events"] += len(decisions)
        counts["outside_join"] += len(decisions) - len(rows)
    return rows


def group_key(row):
    return row.meeting, row.cue.actor, row.cue.word


def contrast_pairs(rows, task):
    groups = defaultdict(lambda: ([], []))
    for row in rows:
        target = getattr(row.result, task)
        if target is not None:
            groups[group_key(row), row.gap // MATCH["silence_bin_ms"]][target].append(row)
    pairs = []
    for releases, waits in groups.values():
        for arm in [releases, waits]:
            arm.sort(key=lambda r: (r.duration, r.cue.start))
        i = j = 0
        while i < len(waits) and j < len(releases):
            difference = waits[i].duration - releases[j].duration
            if abs(difference) <= MATCH["max_duration_difference_ms"]:
                pairs.append((waits[i], releases[j]))
                i += 1
                j += 1
            elif difference < 0:
                i += 1
            else:
                j += 1
    return pairs


def rank(yes, no):
    return float(yes > no) + 0.5 * (yes == no)


def auc(wait, release):
    if not wait or not release:
        return None
    negatives = sorted(release)
    return sum(bisect_left(negatives, x) + bisect_right(negatives, x) for x in wait) / (
        2 * len(wait) * len(release)
    )


def costs(wait, release):
    early = fmean(x < 0 for x in wait) if wait else None
    late = fmean(x >= 0 for x in release) if release else None
    return {
        "early_cut_rate": early,
        "extra_hold_ms_per_release": RULE["horizon_ms"] * late if release else None,
        "balanced_accuracy": 1 - (early + late) / 2 if wait and release else None,
    }


def cluster_effect(rows, changes, group):
    by = defaultdict(list)
    for row, change in zip(rows, changes, strict=True):
        by[group(row)].append(change)
    total = sum(changes)
    leave = [(total - sum(v)) / (len(changes) - len(v)) for v in by.values() if len(v) < len(changes)]
    se = None
    if leave:
        mean = fmean(leave)
        se = math.sqrt((len(leave) - 1) * fmean((v - mean) ** 2 for v in leave))
    return {
        "groups": len(by),
        "jackknife_se": se,
        "leave_one_out_min": min(leave, default=None),
        "leave_one_out_max": max(leave, default=None),
    }


def matched_summary(arms):
    scores = {}
    for name, values in arms.items():
        waits, releases = zip(*values)
        scores[name] = {"rank": fmean(rank(a, b) for a, b in values)}
        if name not in RANK_ONLY:
            scores[name].update(costs(waits, releases))
            scores[name]["both_correct"] = fmean(a >= 0 > b for a, b in values)
    return scores


def analyze(rows, task):
    eligible = [r for r in rows if getattr(r.result, task) is not None]
    exact = defaultdict(Counter)
    population = defaultdict(lambda: ([], []))
    labels = Counter()
    for row in eligible:
        target = getattr(row.result, task)
        labels[target] += 1
        exact[group_key(row)][target] += 1
        for key, value in row.scores().items():
            population[key][target].append(value)
    pairs = contrast_pairs(eligible, task)
    out = {
        "wait": labels[1],
        "release": labels[0],
        "excluded": len(rows) - len(eligible),
        "exact_pairs_before_time_matching": sum(min(x[0], x[1]) for x in exact.values()),
        "pairs": len(pairs),
        "paired_people": len({p.cue.actor for p, _ in pairs}),
        "paired_meetings": len({p.meeting for p, _ in pairs}),
        "paired_forms": dict(Counter(p.cue.word for p, _ in pairs)),
        "mean_duration_difference_ms": fmean(abs(p.duration - n.duration) for p, n in pairs)
        if pairs
        else None,
        "mean_silence_difference_ms": fmean(abs(p.gap - n.gap) for p, n in pairs) if pairs else None,
        "population": {},
    }
    for name, (release, wait) in population.items():
        out["population"][name] = {"auc": auc(wait, release)}
        if name not in RANK_ONLY:
            out["population"][name].update(costs(wait, release))
    arms = defaultdict(list)
    changes = []
    for pos, neg in pairs:
        yes, no = pos.scores(), neg.scores()
        for name in yes:
            arms[name].append((yes[name], no[name]))
        if "natural" in yes:
            natural = yes["natural"], no["natural"]
            swap = yes["text_timing"] + no["increment"], no["text_timing"] + yes["increment"]
            arms["shuffled"].extend((natural, swap))
            changes.append((rank(*natural) - rank(*swap)) / 2)
    out["matched"] = matched_summary(arms)
    if changes:
        anchors = [p for p, _ in pairs]
        out["natural_minus_shuffle"] = {
            "delta_rank": fmean(changes),
            "participant": cluster_effect(anchors, changes, lambda r: r.cue.actor),
            "recording": cluster_effect(anchors, changes, lambda r: r.meeting),
        }
    return out


def summarize(rows, isolated=False):
    tasks = ["target", "manual_contrast"] if isolated else ["target", "strict_shift", "manual_contrast"]
    acts = Counter()
    for r in rows:
        if r.result.target is not None:
            group = r.cue.act if r.cue.act in ("b", "s^aa", "s^bk") else "other"
            acts[group, "wait" if r.result.target else "release"] += 1
    return {
        "joined": len(rows),
        "manual": {k: {t: acts[k, t] for t in ("wait", "release")} for k in ("b", "s^aa", "s^bk", "other")},
        **{task: analyze(rows, task) for task in tasks},
    }


def check_manifest(manifest, held):
    split = SPEC["split"]
    if held:
        if set(manifest) != set(split["held_meetings"]):
            raise ValueError("Holdout requires the exact predeclared meetings")
        if {v["sha256"] for v in manifest.values()} & {v["sha256"] for v in PILOT.values()}:
            raise ValueError("Pilot audio in the holdout")
    elif manifest != PILOT:
        raise ValueError("Changed pilot inputs")
    if len({v["sha256"] for v in manifest.values()}) != len(manifest):
        raise ValueError("Repeated mixture")
    for v in manifest.values():
        if (
            set(v) != {"samples", "sha256"}
            or type(v["samples"]) is not int
            or v["samples"] <= 0
            or not re.fullmatch("[a-f0-9]{64}", v["sha256"])
        ):
            raise ValueError("Invalid audio manifest")


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Changed input {path.name}")
    return path


def evaluate(manifest, locked=None, fingerprint=None, system=None, held=False, check=lambda: None):
    check_manifest(manifest, held)
    diagnostic = system == "fixed_rms" or locked is None
    if held and diagnostic:
        raise ValueError("No inventory or RMS-only access to the holdout")
    if locked is not None and system != "fixed_rms" and not re.fullmatch("[a-f0-9]{64}", system or ""):
        raise ValueError("A frozen inference-system digest is required")
    if locked is not None:
        for _ in read_seal(locked, manifest, fingerprint, system):
            check()
        streams = read_seal(locked, manifest, fingerprint, system)
    else:
        streams = ((name, None) for name in sorted(manifest))
    sources = SPEC["source"]
    nxt = checked(DATA / "ICSI_plus_NXT.zip", sources["nxt"]["sha256"])
    mrt = checked(CACHE / "original.zip", sources["mrt"]["sha256"])
    path = CACHE / "headsets/manifest.json"
    channels = set()
    if diagnostic and path.is_file():
        checked(path, sources["available_headset_manifest_sha256"])
        channels = set(json.loads(path.read_text())["files"])
    summaries = {}
    stats = Counter()
    counts = defaultdict(Counter)
    groups = defaultdict(list)
    with ZipFile(nxt) as z, ZipFile(mrt) as headers:
        for name, decisions in streams:
            check()
            ref = read_meeting(z, headers, name, stats)
            duration = 1000 * manifest[name]["samples"] // RATE
            if diagnostic:
                projected = collect(name, ref, duration, counts["projected_mix"])
                groups["projected_mix"].extend(projected)
                isolated = collect(name, ref, duration, counts["projected_isolated"], isolated=True)
                groups["projected_isolated"].extend(isolated)
                if channels:
                    local = [r for r in isolated if f"{name}/{ref.channel.get(r.cue.actor)}" in channels]
                    groups["projected_cached_headsets"].extend(local)
            if decisions is not None:
                actual = collect(name, ref, duration, counts["stream"], decisions)
                groups["stream"].extend(actual)
                if diagnostic:
                    expected = {id(r.cue) for r in projected}
                    counts["stream"]["joined_also_projected"] += sum(id(r.cue) in expected for r in actual)
            del ref
    for key, rows in groups.items():
        check()
        summaries[key] = summarize(rows, key in ("projected_isolated", "projected_cached_headsets"))
    return {
        "split": "held" if held else "pilot",
        "protocol_sha256": digest(CONFIG),
        "system": system,
        "predictions_sha256": fingerprint,
        "recordings": len(manifest),
        "audio_seconds": sum(v["samples"] for v in manifest.values()) / RATE,
        "joins": dict(stats),
        "coverage": dict(counts),
        "views": summaries,
    }


def mixture(name):
    file = f"{name}.interaction.wav"
    path = DATA / "audio" / file
    return (path if path.is_file() else CACHE / "audio" / file).open("rb")


def inventory(rms=False, check=lambda: None):
    if not rms:
        return evaluate(PILOT, check=check)
    output = io.BytesIO()
    start = time.perf_counter()
    fingerprint = seal(output, PILOT, mixture, lambda: (fixed_rms, None), "fixed_rms", check)
    elapsed = time.perf_counter() - start
    check()
    result = evaluate(PILOT, output, fingerprint, "fixed_rms", check=check)
    result["detector_wall_seconds"] = round(elapsed, 4)
    result["detector_real_time_factor"] = round(elapsed / result["audio_seconds"], 7)
    return result


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    scan = commands.add_parser("inventory")
    scan.add_argument("--rms", action="store_true")
    run = commands.add_parser("score")
    run.add_argument("--sealed", type=Path, required=True)
    run.add_argument("--sha256", required=True)
    run.add_argument("--system-sha256", required=True)
    run.add_argument("--held-manifest", type=Path)
    args = parser.parse_args()
    if args.command == "inventory":
        report = inventory(args.rms)
    else:
        manifest = json.loads(args.held_manifest.read_text()) if args.held_manifest else PILOT
        with args.sealed.open("rb") as stream:
            report = evaluate(manifest, stream, args.sha256, args.system_sha256, bool(args.held_manifest))
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
