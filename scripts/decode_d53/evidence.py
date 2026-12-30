import math
import re
import struct

from scripts.decode_d51 import TICK, require
from scripts.decode_d51.score import number


def line_clocks(updates):
    seen, result = set(), []
    for update in updates:
        rows = update["line_clock"]
        require(len(rows) == len(update["lines"]), "line receipt count")
        for index, clock in rows:
            require(number(index) and index <= len(seen) and isinstance(clock, str)
                    and re.fullmatch("[0-9a-f]{16}", clock), "relative line clock")
            seen.add(index)
            start, duration = struct.unpack("<ff", bytes.fromhex(clock))
            require(math.isfinite(start) and math.isfinite(duration) and min(start, duration) >= 0, "line extent")
        result.append(rows)
    return result


def validate_frames(event, prior):
    features, emitted, offset, memory, depth, lookahead, left, count, end, pos, rows, invalid = event[9:21]
    stable = features if event[6] else max(0, features - lookahead)
    require(depth > 0 and emitted == offset == memory == prior and left == max(0, emitted - 16 * depth)
            and end == pos == rows == stable == emitted + count and invalid in (0, 1)
            and (not count or invalid == 1) and features > 0, "encoder accounting")


def replay(trace, observed):
    early = trace["variant"] == "early"
    totals = dict(private=0, committed=0, discarded=0, additional_encodes=0)
    timings = dict(prepare=[], ordinary=[], commit=[], refresh=[u["end"] - u["start"] for u in trace["updates"]])
    signature = []
    if observed["native"] is None:
        require("preview" not in trace and not early, "unexpected native evidence")
        return totals, timings, signature
    raw = trace["preview"]
    require(6 <= len(raw) <= 1024 and (len(raw) - 6) % 24 == 0 and all(number(i) and i < 2**64 for i in raw)
            and raw[2] > 0 and raw[:6] == [53, int(early), raw[2], 1, trace["samples"], 1], "stream generation")
    events = [raw[i:i + 24] for i in range(6, len(raw), 24)]
    require(all(e[22:] == [raw[2], 1] and e[21] > 0 for e in events), "receipt epoch")
    groups = {e[1]: e for e in trace["native"] if e[0] == 2}
    refreshes = iter(observed["native"]["refresh_end_staged_remaining"])
    processed = received = emitted = 0
    for update in trace["updates"]:
        end, final = update["received"], update["stop"]
        index = len(signature) + 1
        pending = None
        if events and events[0][0] == 1:
            event = events[0]
            r = event[2]
            if r <= end:
                require(early and r in groups and received < r and r % (26 * TICK) == 12 * TICK
                        and event[1:8] == [index, r, r, processed, r, 0, int(index == 1)]
                        and groups[r][2:4] == [processed, r] and r == processed + 12 * TICK and event[16] > 0,
                        "private boundary")
                validate_frames(event, emitted)
                call = trace["lane"]["calls"][r // TICK - 1]
                require(event[21] + groups[r][4] <= call[2] - call[1], "private owner budget")
                totals["private"] += 1
                timings["prepare"].append(event[21])
                pending = events.pop(0)
                if events and events[0][0] == 4:
                    require(events.pop(0)[1:] == pending[1:], "discard key")
                    totals["discarded"] += 1
                    pending = None
        if end == received:
            require(final and pending is None, "cached completion")
            continue
        received = end
        vad = end // 512 * 512
        through = vad // TICK * TICK
        refreshed, ready, remaining = next(refreshes, (None, None, None))
        require(refreshed == end and processed + (ready + remaining) * TICK == through, "frontend frontier")
        if processed == vad:
            require(pending is None, "unused encoder result")
            continue
        require(events, "missing actual encoder")
        event = events.pop(0)
        require(event[1:8] == [index, end, vad, processed, through, int(final), int(index == 1)]
                and event[21] <= update["end"] - update["start"], "actual refresh")
        validate_frames(event, emitted)
        if pending is None:
            require(event[0] == 2, "no private encoder")
            timings["ordinary"].append(event[21])
        else:
            require(event[0] == 3 and end == pending[2] + TICK and vad == through + 1024
                    and not final and remaining == 0 and pending[4:21] == event[4:21], "commit identity")
            totals["committed"] += 1
            timings["commit"].append(event[21])
        if signature:
            require(event[13:15] == signature[0][12:14] and event[9] >= signature[-1][8], "changed encoder sequence")
        signature.append(event[1:21])
        processed, emitted = through, event[17]
    require(not events and next(refreshes, None) is None and totals["private"] == totals["committed"] + totals["discarded"],
            "unmatched events")
    totals["additional_encodes"] = totals["private"] + len(timings["ordinary"]) - len(signature)
    return totals, timings, signature
