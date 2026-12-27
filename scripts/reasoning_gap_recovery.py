import base64
import json
import struct
from collections import Counter
from itertools import groupby
from zipfile import ZipFile

from reasoning_gap_data import (
    CLOCK,
    EXPERIMENT,
    annotation_archive,
    checked,
    digest,
    require,
    write_json,
)
from reasoning_gap_external_data import committed, inventory
from reasoning_gap_external_store import read
from reasoning_gap_rearm import WATCH, simulate
from reasoning_gap_rearm_data import (
    CACHE,
    LOCK,
    OUTPUT,
    decoded,
    held_rows,
    latched,
    numbers,
)
from reasoning_gap_rearm_reference import Reference, words
from reasoning_gap_trigger import FIRST, MINIMUM, track

REPORT = EXPERIMENT / "gap_recovery_results.json"
LABELS = CACHE / "livekit_labels.json"
JOIN = CACHE / "label_join.json"


def timeline(p, record, stop, old):
    require(old - stop == WATCH, "Not an orphan timeout")
    events, _, activity = track(p)
    before = [e for e in events if e.frame < stop]
    last = before[-1] if before else None
    previous = last.frame if last else 0
    start = stop - 1
    while start > previous and any(activity[max(previous, start - FIRST) : start]):
        start -= 1
    count = sum(activity[start:stop])
    require(0 < count < MINIMUM, "Wrong orphan segment")
    next_packet = activity.find(b"\x01", old)
    following = next((e for e in events if e.frame > old), None)
    result = {
        "late_fragment_voiced_packets": count,
        "previous_eligible_stop": last.stop if last else None,
        "next_active_ms": (next_packet + 1 - old) * 32 if next_packet >= 0 else None,
        "next_qualified_ms": (following.frame - old) * 32 if following else None,
        "observed_after_old_ms": (len(p) - old) * 32,
        "last_eligible_until_alarm_runs": [
            [x, len(list(g))] for x, g in groupby(activity[previous:old])
        ],
    }
    for mode in ("fresh", "bounded", "soft"):
        subsequent = next(
            (
                (s, t)
                for s, t in record["controllers"]["gamma18_" + mode]["endpoints"]
                if t >= old
            ),
            None,
        )
        result[mode] = (
            None
            if subsequent is None
            else {
                "same_offset": subsequent[0] == stop,
                "after_old_ms": (subsequent[1] - old) * 32,
                "release": subsequent[1],
                "newly_qualified_before_release": sum(
                    old < e.frame <= subsequent[1] for e in events
                ),
            }
        )
    return result


def inspect_ami(files, scores):
    cases = scores["ami"]["policies"]["gamma18_fresh"]["changed_endpoints"][
        "changed_ami_offsets"
    ]
    details = []
    with ZipFile(annotation_archive()) as archive:
        for (row, sha, _), record in zip(
            held_rows(), decoded(files["ami"]), strict=True
        ):
            require(row.meeting == record["key"], "Wrong meeting")
            lost = [x for x in cases if x["meeting"] == row.meeting]
            if not lost:
                continue
            vad = row.file("vad", ".npy")
            checked(vad, sha)
            p = numbers(vad.read_bytes(), "<f4", (row.count,))
            ref = Reference.build(words(archive, row), row.length)
            for old in lost:
                t = old["old"]
                require(ref.label(t) == old["old_label"], "Changed annotation")
                item = old | timeline(p, record, old["stop"], t)
                j = ref.locate(t * CLOCK)
                if j is not None:
                    gap = ref.gaps[j]
                    item["gap_ms"] = gap.length / 1000
                    item["gap_remaining_ms"] = (gap.end - t * CLOCK) / 1000
                    item["offset_distance_ms"] = (
                        old["stop"] * CLOCK - gap.start
                    ) / 1000
                    item["retained_in_same_gap"] = {
                        name: any(
                            gap.start <= tick * CLOCK < gap.end
                            for _, tick in snapshot["endpoints"]
                        )
                        for name, snapshot in record["controllers"].items()
                        if name.startswith("gamma18_")
                    }
                details.append(item)
    gaps = [
        d
        for d in details
        if d.get("gap_ms", 0) >= 1600 and not d["retained_in_same_gap"]["gamma18_fresh"]
    ]
    require(
        len(details) == len(cases)
        and len(gaps)
        == scores["ami"]["policies"]["gamma18_fresh"]["latency"]["idle_1600"]["paired"][
            "lost"
        ],
        "Lost gap mismatch",
    )
    return {
        "cases": details,
        "unserved_1600_roles": dict(Counter(d["old_label"] for d in gaps)),
        "additional_pause_coverage_by_bounded": sum(
            d["retained_in_same_gap"]["gamma18_bounded"] for d in gaps
        ),
        "next_release_after_new_voice": sum(
            d["fresh"] is not None
            and not d["fresh"]["same_offset"]
            and d["next_active_ms"] is not None
            and d["next_active_ms"] < d["fresh"]["after_old_ms"]
            for d in details
        ),
        "orphan_voiced_packets": dict(
            Counter(d["late_fragment_voiced_packets"] for d in details)
        ),
    }


def inspect_livekit(files, labels, joined):
    impacted = {
        k for k, name, *_ in joined["changes"] if name.startswith("gamma18_fresh")
    }
    native_lost = {
        k
        for k, name, _, before, after, *_ in joined["changes"]
        if name == "gamma18_fresh" and before is not None and after is None
    }
    clips = {c.key: c for c in inventory() if c.source == "livekit"}
    seal = committed(EXPERIMENT / "gap_external_gate.json")
    output = []
    for record in decoded(files["external"]):
        key = record["key"]
        if key not in impacted:
            continue
        label = labels[key]
        gate = read("gate", clips[key], seal["pipeline_hash"])["trace"]
        p = struct.unpack(
            f"<{gate['packets']}f", base64.b64decode(gate["vad"], validate=True)
        )
        releases = record["controllers"]["gamma18_live"]["endpoints"]
        revised = record["controllers"]["gamma18_fresh"]["endpoints"]
        for stop, t in releases:
            if [stop, t] in revised:
                continue
            data = timeline(p, record, stop, t)
            data.update(
                key=key,
                cohort=label["cohort"],
                lost_native=key in native_lost,
                voice_end=stop,
                prior_release=t,
                before_eof_ms=(label["duration"] - t * CLOCK) / 1000,
                native_endpoint_count=sum(
                    v * CLOCK <= label["duration"] for _, v in releases
                ),
                previous_end_delay_ms=(t * CLOCK - label["end"][0]) / 1000
                if label["end"]
                else None,
            )
            if key in native_lost:
                events, _, _ = track(p)
                plans = {
                    arm: dict(
                        zip(gate["stops"], gate["waits"][f"gamma_{arm}"], strict=True)
                    )
                    for arm in (18, 19)
                }
                require(
                    simulate(p, plans) == record["controllers"]
                    and len(events) == len(gate["stops"]),
                    "Lost-turn replay discrepancy",
                )
                data["native_replayed"] = True
            output.append(data)
    require({x["key"] for x in output} == impacted, "Incomplete affected clips")
    return output


def run():
    checked(LABELS, "1a246df7549ef865a66798eb26c1ea7f033ac21f5d9306a153ad40eaf9c6bd96")
    checked(JOIN, "bfc9ca5453b2f356d509dfbcf3fb9912835188d63435d1caf18c85c62be7d525")
    scores = committed(OUTPUT)
    require(scores["lock_sha256"] == digest(LOCK), "Unbound controller results")
    files = latched()
    joined = json.loads(JOIN.read_bytes())
    labels = json.loads(LABELS.read_bytes())
    report = {
        "scope": "posthoc_chronology_only_no_policy_fit_or_selection",
        "units": "32ms_packet_indices_unless_ms_or_us",
        "livekit_columns": [
            "clip",
            "policy",
            "labelled_end_us",
            "old_latency_us",
            "new_latency_us",
            "early_before",
            "early_after",
        ],
        "livekit_native_original_padding_4096ms_suffix_pad": "_pad",
        "labels_sha256": digest(LABELS),
        "join_sha256": digest(JOIN),
        "score_sha256": digest(OUTPUT),
        "ami": inspect_ami(files, scores),
        "livekit": joined,
        "livekit_affected": inspect_livekit(files, labels, joined),
    }
    write_json(REPORT, report)
    print("recovery", digest(REPORT), report["ami"]["unserved_1600_roles"])
