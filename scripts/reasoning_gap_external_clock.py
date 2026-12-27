import base64
import struct

from reasoning_gap_data import require
from reasoning_gap_external_data import CONTROL


def runs(probabilities):
    groups = []
    previous = 0
    for i, p in enumerate(probabilities, start=1):
        require(0 <= p <= 1, "Invalid stored voice probability")
        threshold = 0.35 if previous and previous == i - 1 else 0.5
        if p >= threshold:
            if not groups or i - previous > 7:
                groups.append([])
            groups[-1].append(i)
            previous = i
    return [
        (group[0], group[-1], len(group), following - group[-1] - 1)
        for group, following in zip(
            groups, [g[0] for g in groups[1:]] + [len(probabilities) + 1], strict=False
        )
    ]


def audit_clock(clip, gate, smart):
    packets = clip.samples * 16000 // clip.rate // 512 + CONTROL["postroll_ms"] // 32
    require(
        gate["packets"] == packets and gate["ticks"] == packets * 512 // 1280,
        "Invalid packet clock",
    )
    raw = base64.b64decode(gate["vad"], validate=True)
    segments = runs(struct.unpack(f"<{packets}f", raw))
    candidates = [
        (stop, count, span)
        for _, stop, count, span in segments
        if count >= 4 and span >= 7
    ]
    require(
        gate["stops"] == [stop for stop, _, _ in candidates]
        and gate["limits"] == [span for _, _, span in candidates],
        "Different candidate segmentation",
    )
    waits = gate["waits"] | smart["waits"]
    releases = gate["releases_ms"] | smart["releases_ms"]
    require(
        waits["smart_once"] == [7 if p >= 0.5 else 94 for p in smart["matched_p"]],
        "Wrong one-shot rule",
    )
    require(
        waits["short"] == [31 if n < 32 else 19 for _, n, _ in candidates],
        "Wrong short-voice rule",
    )
    for arm, values in waits.items():
        require(all(32 * v in CONTROL["fixed_ms"] for v in values), "Unsupported wait")
        if arm.startswith("fixed_"):
            require(all(v * 32 == int(arm[6:]) for v in values), "Wrong fixed wait")
        expected = [
            (end + wait) * 32
            for (end, _, limit), wait in zip(candidates, values, strict=True)
            if wait <= limit
        ]
        require(expected == releases[arm], f"Wrong release time for {arm}")

    checked = []
    endpoints = []
    start = mass = j = 0
    calls = smart["smart_calls"]
    for first, end, count, limit in segments:
        if not mass:
            start = int(max(0.0, first * 512 / 16000 - 0.032 - 0.3) * 16000)
        mass += count
        if limit < 7:
            continue
        if mass < 4:
            mass = 0
            continue
        checked.append(end + 7)
        for gap in range(7, limit + 1, 4):
            require(j < len(calls), "Missing live Smart callback")
            stop, at, left, p = calls[j]
            j += 1
            require(
                (stop, at, left) == (end, end + gap, start) and 0 <= p <= 1,
                "Smart observed an incorrect window",
            )
            if p >= 0.5 or gap >= 94:
                endpoints.append(at * 32)
                mass = 0
                break
    require(
        j == len(calls)
        and checked == smart["first_checks"]
        and endpoints == releases["smart"],
        "Unexpected Smart check or release",
    )
    return {
        "verified_silero_packets": packets,
        "verified_smart_calls": j,
        "verified_releases": sum(map(len, releases.values())),
    }
