from __future__ import annotations

import json
import zipfile
from bisect import bisect_left
from collections import Counter, defaultdict
from itertools import groupby

from scripts.maptask_download import (
    ARCHIVE,
    PLAN,
    ROOT,
    WORK,
    checksum,
    read_checked,
    save,
)
from scripts.maptask_report import DIR, encode
from scripts.maptask_source import HZ, LEXEME, name, opposite, xml

PIN = "8778b8d250b3ac5aafb45a5d33d9f52cdf759ce5f62d689a13fe21695230aaca"
SPEC = json.loads(read_checked(DIR / "maptask_context_protocol.json", PIN))
CORPUS = json.loads(read_checked(DIR / "maptask_corpus.json", SPEC["corpus"]))
WINDOW = SPEC["source"]["lookback_ms"] * HZ // 1000
QUIET = SPEC["source"]["quiet_ms"] * HZ // 1000
TICK = SPEC["source"]["grid_ms"] * HZ // 1000
LIMIT = SPEC["source"]["words_per_channel"]
OUTPUT = WORK / "context"


def unit_table(z, dialogue, role):
    units = xml(z, f"timed-units/{dialogue}.{role}.timed-units.xml")
    data = []
    for u in units:
        if u.tag != "tu":
            continue
        a, b = (round(float(u.attrib[k]) * HZ) for k in ("start", "end"))
        if a >= 0 and b > a:
            words = tuple(LEXEME.findall((u.text or "").casefold().replace("’", "'")))
            data.append((a, b, words))
    return sorted(data)


def locate(row, units):
    word = row["text"].split()[0]
    d, role = row["dialogue"], row["role"]
    times = {a for a, _, w in units if w and w[0] == word}
    starts = [a for a in times if name(f"{d}/{role}/{a}/{a + row['frames']}") == row["id"]]
    if len(starts) != 1 or not any(b == starts[0] + row["frames"] for _, b, _ in units):
        raise ValueError("Cannot resolve current move independently of labels")
    return starts[0]


def observed(units, now):
    low = max(0, now - WINDOW)
    before = bisect_left(units, (now,))
    return [
        (max(a, low), min(b, now), w if a >= low and b <= now else ())
        for a, b, w in units[:before]
        if b > low
    ]


def occupancy(intervals, now, duration):
    start = now - duration
    total = 0
    for a, b in intervals:
        if b > start:
            total += b - max(start, a)
            start = b
    return round(8 * total / duration)


def channel(units, now):
    intervals = observed(units, now)
    groups = []
    for a, b, words in intervals:
        if not groups or a - groups[-1][1] >= QUIET:
            groups.append([a, b, list(words)])
        else:
            group = groups[-1]
            group[1] = max(group[1], b)
            group[2].extend(words)
    gap = WINDOW if not groups else now - groups[-1][1]
    valid = [(a, b, w) for a, b, w in groups if now - b >= QUIET and w]
    burst_gap = WINDOW
    span = 0
    text = ""
    if valid:
        a, b, w = valid[-1]
        burst_gap = now - b
        span = b - a
        text = " ".join(w[-LIMIT:])
    times = [(a, b) for a, b, _ in intervals]
    return {
        "text": text,
        "gap": gap // TICK,
        "silence": burst_gap // TICK,
        "span": span // TICK,
        "occupancy": [occupancy(times, now, t * TICK) for t in (1, 4, 16)],
    }


def audit(units, now):
    data = channel(units, now)
    prefix = observed(units, now)
    if data != channel(prefix, now):
        raise ValueError("Causal prefix mismatch")
    changed = [(a, b, words) if b <= now else (a, b + WINDOW, ("masked",)) for a, b, words in units]
    if channel(changed, now) != data:
        raise ValueError("Unavailable words affected a feature")
    return data


def rows(part):
    if part not in SPEC["split"]:
        raise ValueError("Only train and development permitted")
    cfg = CORPUS["parts"][part]["sha256"]
    folder = WORK / part
    tables = [read_checked(folder / (k + ".jsonl"), cfg[k]).splitlines() for k in ("neutral", "metadata")]
    out = []
    for word, meta in zip(*tables, strict=True):
        w, m = json.loads(word), json.loads(meta)
        if m["id"] != w["id"]:
            raise ValueError("Mismatched corpus")
        out.append(
            {
                "id": m["id"],
                "role": m["role"],
                "dialogue": m["dialogue"],
                "frames": m["frames"],
                "text": w["text"],
            }
        )
    if [r["id"] for r in out] != sorted({r["id"] for r in out}):
        raise ValueError("Unknown inventory order")
    return out


def swapped(rows, exact):
    buckets = defaultdict(list)
    for i, r in enumerate(rows):
        key = r["text"] if exact else len(r["text"].split())
        buckets[r["role"], key].append(i)
    order = list(range(len(rows)))
    for indices in buckets.values():
        groups = defaultdict(list)
        for i in indices:
            groups[rows[i]["dialogue"]].append(i)
        if len(groups) < 2:
            continue
        blocks = sorted(groups.values(), key=lambda a: (-len(a), rows[a[0]]["id"]))
        length = min(len(blocks[0]), len(indices) - len(blocks[0]))
        selected = blocks[0][:length] + [k for block in blocks[1:] for k in block]
        for i, j in zip(selected, selected[length:] + selected[:length], strict=True):
            if rows[i]["dialogue"] == rows[j]["dialogue"]:
                raise ValueError("Context swap donor from same dialogue")
            order[i] = j
    if sorted(order) != list(range(len(rows))):
        raise ValueError("Donor assignment reused rows")
    return order


def build(part):
    if checksum(ARCHIVE) != PLAN["annotations"]["sha256"]:
        raise ValueError("Corpus changed")
    data = rows(part)
    by_dialogue = sorted(data, key=lambda r: r["dialogue"])
    histories = {}
    stats = Counter()
    with zipfile.ZipFile(ARCHIVE) as z:
        for d, group in groupby(by_dialogue, key=lambda r: r["dialogue"]):
            units = {k: unit_table(z, d, k) for k in ("g", "f")}
            for row in group:
                role = row["role"]
                t = locate(row, units[role])
                left = audit(units[role], t)
                right = audit(units[opposite(role)], t)
                histories[row["id"]] = {"self": left, "partner": right}
                stats["resolved"] += 1
                stats["channels_prefix_checked"] += 2
                stats["channels_perturbed"] += 2
                stats["self_history"] += int(bool(left["text"]))
                stats["partner_history"] += int(bool(right["text"]))
                stats["either_history"] += int(bool(left["text"] or right["text"]))
    ids = [r["id"] for r in data]
    payload = {"ids": ids, "protocol": PIN, "histories": [histories[k] for k in ids]}
    if part == "dev":
        for key, exact in (("exact", True), ("broad", False)):
            order = swapped(data, exact)
            stats[key + "_swapped"] = sum(i != j for i, j in enumerate(order))
            stats[key + "_changed"] = sum(histories[ids[i]] != histories[ids[j]] for i, j in enumerate(order))
            payload[key] = order
    path = OUTPUT / (part + ".json")
    save(path, json.dumps(payload, sort_keys=True, allow_nan=False).encode())
    return {"sha256": checksum(path), "counts": dict(stats)}


if __name__ == "__main__":
    summary = {
        "protocol": PIN,
        "code": checksum(ROOT / "scripts/maptask_context.py"),
        "parts": {part: build(part) for part in SPEC["split"]},
    }
    path = DIR / "maptask_context_inventory.json"
    save(path, encode(summary))
    print(path.name, checksum(path))
    print(summary["parts"])
