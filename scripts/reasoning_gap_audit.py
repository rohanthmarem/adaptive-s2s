import json
import re
import time
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from decimal import Decimal
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from reasoning_gap_data import (
    CONTINUOUS,
    EXPERIMENT,
    SPLITS,
    annotation_archive,
    checked,
    digest,
    require,
    script_hashes,
    sessions,
    write_json,
)
from reasoning_gap_features import read_vad
from reasoning_gap_match import COSTS
from reasoning_gap_model import ARMS, TRAINING
from reasoning_gap_online import Endpoint
from reasoning_gap_study import SCORES, committed, frozen_output, frozen_rows

IDENTIFIER = "{http://nite.sourceforge.net/}id"


def independent_words(source, row):
    speech = []
    for person in row.channels:
        name = f"{row.meeting}.{person}"
        words = list(ET.fromstring(source.read("words/" + name + ".words.xml")))
        positions = {node.attrib[IDENTIFIER]: i for i, node in enumerate(words)}
        labels = defaultdict(set)
        for act in ET.fromstring(
            source.read("dialogueActs/" + name + ".dialog-act.xml")
        ):
            classes = [
                int(x)
                for child in act
                if child.get("role") == "da-aspect"
                for x in re.findall(r"ami_da_([0-9]+)\)", child.get("href", ""))
            ]
            if len(classes) != 1:
                continue
            for child in act:
                if child.tag.rsplit("}", 1)[-1] != "child":
                    continue
                ends = [
                    positions[k]
                    for k in re.findall(r"id\((.*?)\)", child.attrib["href"])
                ]
                for idx in range(ends[0], ends[-1] + 1):
                    labels[idx].add((classes[0], act.attrib[IDENTIFIER]))
        for idx, w in enumerate(words):
            if w.tag != "w" or w.get("punc") == "true":
                continue
            a, b = (
                int(Decimal(w.get(k, "-1")) * 1_000_000)
                for k in ("starttime", "endtime")
            )
            b = min(b, row.length)
            if 0 <= a < b:
                kind, key = (
                    next(iter(labels[idx])) if len(labels[idx]) == 1 else (0, None)
                )
                speech.append((a, b, person, kind, key))
    return speech


def independent_gaps(words):
    starts, ends = defaultdict(list), defaultdict(list)
    for a, b, owner, kind, key in words:
        starts[a].append((owner, kind, key))
        ends[b].append((owner, kind, key))
    onset, offset = sorted(starts), sorted(ends)
    gaps = {}
    active = 0
    prior = None
    for t in sorted(set(onset) | set(offset)):
        entering, leaving = starts.get(t, ()), ends.get(t, ())
        if prior is not None and active == 0:
            left, right = ends[prior], starts[t]
            a, b = left[0], right[0]
            same, handover, bc, inside = False, False, False, False
            if len({x[0] for x in left}) == len({x[0] for x in right}) == 1:
                same = a[0] == b[0]
                unique = len(set(left)) == len(set(right)) == 1
                inside = same and unique and a[2] is not None and a[2] == b[2]
                bc = not same and len(set(right)) == 1 and b[1] == 1
                if not same and unique and 4 <= a[1] <= 13 and 4 <= b[1] <= 13:
                    incoming = onset[
                        bisect_left(onset, t) : bisect_left(onset, t + 160000)
                    ]
                    outgoing = offset[
                        bisect_right(offset, prior - 160000) : bisect_right(
                            offset, prior
                        )
                    ]
                    handover = all(
                        e[0] == a[0] for at in outgoing for e in ends[at]
                    ) and all(e[0] == b[0] for at in incoming for e in starts[at])
            hold = same and t - prior <= 1200000
            gaps[prior] = (t, hold, inside and hold, handover, bc)
        active += len(entering) - len(leaving)
        require(active >= 0, "Negative occupancy")
        prior = t
    require(active == 0, "Unclosed lexical interval")
    return gaps, onset[0], offset[-1]


def recount(gaps, first, last, releases):
    offsets = sorted(gaps)
    result = Counter()
    used = set()
    for frame, t in releases:
        result["sent"] += 1
        pos = bisect_right(offsets, t) - 1
        if pos < 0 or t >= gaps[offsets[pos]][0]:
            result["speech" if first <= t < last else "edge"] += 1
            result["harm"] += 1
            continue
        start = offsets[pos]
        end, hold, inside, shift, bc = gaps[start]
        repeated = start in used
        used.add(start)
        unsupported = abs(start - frame) > 320000
        result.update(
            all_gap=1,
            duplicate=int(repeated),
            unsupported=int(unsupported),
            hold=int(hold),
            hold_same_act=int(inside),
            handover=int(shift),
            backchannel=int(bc),
            harm=int(hold or repeated or unsupported),
        )
        if not (repeated or unsupported):
            result["supported_first"] += 1
            if shift:
                result["handover_hits"] += 1
                result["gain_us"] += max(0, 1600000 - (t - start))
            if end - start >= 1600000:
                result["idle_hits"] += 1
                result["idle_gain_us"] += max(0, 1600000 - (t - start))
    return result


def independent_path(p):
    active = False
    last, count = 0, 0
    windows = []
    for i, prob in enumerate(p, 1):
        active = prob >= (0.35 if active else 0.50)
        if active:
            if count and i - last > 7:
                if count >= 4:
                    windows.append((last, i - 1))
                count = 0
            count += 1
            last = i
    if count >= 4 and len(p) - last >= 7:
        windows.append((last, len(p)))
    return windows


def endpoints(windows, waits):
    return [
        (a * 32000, (a + int(wait)) * 32000)
        for (a, b), wait in zip(windows, waits, strict=True)
        if wait <= b - a
    ]


def online(row, p, panel, windows, selected, timings):
    raw = np.load(row.frames, mmap_mode="r", allow_pickle=False)
    hidden = np.load(
        CONTINUOUS / "small" / (row.meeting + ".npy"), mmap_mode="r", allow_pickle=False
    )
    for cost, (arm, index) in selected.items():
        policy = Endpoint.from_dev(cost)
        record, decisions = [], []
        for i, prob in enumerate(p, 1):
            tick = 2 * i // 5
            value = (
                (raw[4 * tick - 4 : 4 * tick], hidden[tick - 1])
                if tick > 2 * (i - 1) // 5
                else None
            )
            began = time.perf_counter_ns()
            release = policy.step(prob, value)
            if policy.last_choice is not None:
                timings[cost].append(time.perf_counter_ns() - began)
                decisions.append(policy.last_choice)
            if release is not None:
                record.append(release * 1000)
        waits = panel[arm][:, index]
        np.testing.assert_array_equal(decisions, waits)
        require(
            record == [t for _, t in endpoints(windows, waits)], "Live clock mismatch"
        )


def audit():
    groups = defaultdict(lambda: defaultdict(Counter))
    duration, handovers = Counter(), Counter()
    coverage, timings = Counter(), defaultdict(list)
    rows, points = frozen_rows()
    result = committed(SCORES)["test"]
    slots = {
        "fixed_224": ("fixed", 0),
        "fixed_608": ("fixed", 3),
        "fixed_max": ("fixed", -1),
        **{
            f"{TRAINING['primary']}_{k}": v
            for k, v in points[TRAINING["primary"]].items()
        },
    }
    checksums = read_vad(sessions(*SPLITS))
    with ZipFile(annotation_archive()) as source:
        for row, key in rows:
            path = row.file("vad", ".npy")
            checked(path, checksums[row.meeting])
            p = np.load(path, allow_pickle=False).tolist()
            windows = independent_path(p)
            frozen = frozen_output(row, key)
            online(row, p, frozen, windows, points[TRAINING["primary"]], timings)
            gaps, first, last = independent_gaps(independent_words(source, row))
            duration[row.team] += row.length
            handovers[row.team] += sum(x[3] for x in gaps.values())
            coverage.update(
                all=len(gaps),
                hold=sum(x[1] for x in gaps.values()),
                same_act_hold=sum(x[2] for x in gaps.values()),
                handover=sum(x[3] for x in gaps.values()),
                backchannel=sum(x[4] for x in gaps.values()),
            )
            for arm in ARMS:
                for j, waits in enumerate(frozen[arm].T):
                    releases = endpoints(windows, waits)
                    groups[row.team][arm, j].update(
                        recount(gaps, first, last, releases)
                    )
    for k, v in coverage.items():
        require(v == result["coverage"][k]["gaps"], f"Opportunity count mismatch {k}")
    metrics = (
        "sent",
        "speech",
        "edge",
        "duplicate",
        "all_gap",
        "supported_first",
        "unsupported",
        "hold",
        "hold_same_act",
        "handover",
        "handover_hits",
        "backchannel",
        "harm",
        "gain_us",
        "idle_hits",
        "idle_gain_us",
    )
    checked_points = 0
    for key, team in zip(sorted(groups), result["teams"], strict=True):
        for arm in ARMS:
            for j, costs in enumerate(team["curves"][arm]):
                totals = groups[key][arm, j]
                harm = totals["harm"] * 3_600_000_000 / duration[key]
                delay = 1600 - totals["gain_us"] / handovers[key] / 1000
                require(
                    abs(harm - costs[0]) < 1e-7 and abs(delay - costs[1]) < 1e-7,
                    "Independent curve mismatch",
                )
                checked_points += 1
        for label, (arm, j) in slots.items():
            index = j % len(team["curves"][arm])
            for metric in metrics:
                require(
                    groups[key][arm, index][metric] == team["counts"][label][metric],
                    f"Audit failed for {label} {metric}",
                )
    benchmark = {k: np.quantile(timings[k], [0.50, 0.95, 0.99]).tolist() for k in COSTS}
    require(
        all(len(v) == result["triggers"] for v in timings.values()),
        "Dropped online candidate",
    )
    summary = {
        "scripts": script_hashes("online", "audit"),
        "results": digest(SCORES),
        "teams": len(groups),
        "opportunities": dict(coverage),
        "matched_metrics": metrics,
        "verified_team_policies": checked_points,
        "policies": list(slots),
        "online_candidates_per_operating_point": result["triggers"],
        "candidate_step_ns_p50_p95_p99": benchmark,
        "timing_excludes": ["audio", "vad", "states", "synthesis"],
    }
    write_json(EXPERIMENT / "gap_audit.json", summary)
    print(json.dumps(summary), flush=True)
