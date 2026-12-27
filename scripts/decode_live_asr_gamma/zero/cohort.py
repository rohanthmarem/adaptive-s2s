from __future__ import annotations

import resource
from collections import Counter
from time import perf_counter_ns, process_time_ns

from ..empty import prepare, sources
from .guard import all_zero
from .plan import PRIVATE, ROOT, SPEC, source

HOME = PRIVATE / "prepare"
PANEL = HOME / "panel.json"
OLD = PRIVATE.parent / "empty/commands/prepare"
COUNTS = {"zero": 8, "lsb": 4, "quiet": 4, "word": 8}


def rank(key):
    return source.sha((SPEC["seed"] + "/" + key).encode())


def subset(index, previous):
    if len(previous) != 64:
        raise ValueError("Expected all earlier command speakers")
    excluded = previous | {"7846fd85", "1b88bf70", "8b775397"}
    selected = []
    for word in sources.WORDS:
        options = sorted((r for r in index if r["ref"] == word), key=lambda r: rank(r["path"]))
        picked = 0
        for row in options:
            if row["speaker"] in excluded:
                continue
            excluded.add(row["speaker"])
            selected.append(row | {"kind": "word", "block": picked, "index": len(selected) // 2})
            picked += 1
            if picked == 2:
                break
        if picked != 2:
            raise ValueError("Insufficient new speakers")
    return selected


def candidates():
    manifest = source.read(ROOT.parent / "empty/commands/prepare.json")["prepared"]
    if (
        source.digest(OLD / "directory.bin") != sources.SPEC["commands"]["central_sha256"]
        or source.digest(OLD / "panel.json") != manifest["panel_sha256"]
    ):
        raise ValueError("Changed exposure inventory")
    directory = sources.directory((OLD / "directory.bin").read_bytes())
    seen = {r["speaker"] for r in source.read(OLD / "panel.json") if r["ref"]}
    if seen != {r["speaker"] for r in sources.command_select(directory)}:
        raise ValueError("Exposure differs from the earlier registered draw")
    return subset(directory, seen)


def encode(row, data):
    key = rank(f'{row["block"]}/{row["index"]}/{row["kind"]}')
    with (HOME / (key + ".f32")).open("xb") as f:
        f.write(data)
    return row | {"id": key, "pcm": source.sha(data), "samples": len(data) // 4}


def controls(row, data):
    import numpy as np

    block, j = row["block"], row["index"]
    count = SPEC["lengths"][block][j]
    zero = np.zeros(count, dtype="<f4")
    if j % 2:
        zero[::2] = -0.0
    if j < 4:
        quiet = zero.copy()
        quiet[(0, -1, 511, 512)[j]] = (-1 if j % 2 else 1) / 32768
        kind = "lsb"
    else:
        speech = np.frombuffer(data, dtype="<f4")[:-2560]
        if len(speech) < count:
            before = (count - len(speech)) // 2
            speech = np.pad(speech, (before, count - len(speech) - before))
        start = (len(speech) - count) // 2
        quiet = np.ascontiguousarray(speech[start : start + count] / np.float32(256), dtype="<f4")
        kind = "quiet"
    if not all_zero(zero) or all_zero(quiet) or not np.isfinite(quiet).all():
        raise ValueError("Invalid synthetic pair")
    target = {"block": block, "index": j}
    return [
        encode(target | {"kind": "zero"}, zero.tobytes()),
        encode(target | {"kind": kind}, quiet.tobytes()),
    ]


def validate(rows):
    if len({r["pcm"] for r in rows}) != 48 or len({r["id"] for r in rows}) != 48 or len(rows) != 48:
        raise ValueError("Missing or repeated source")
    for block in (0, 1):
        current = [r for r in rows if r["block"] == block]
        if Counter(r["kind"] for r in current) != Counter(COUNTS):
            raise ValueError("Wrong block counts")
        for i, length in enumerate(SPEC["lengths"][block]):
            group = [r for r in current if r["index"] == i]
            if len(group) != 3 or {r["kind"] for r in group} != {"zero", "word", "lsb" if i < 4 else "quiet"}:
                raise ValueError("Missing paired control")
            if any(r["samples"] != length for r in group if r["kind"] != "word"):
                raise ValueError("Changed control duration")
    if len({r["speaker"] for r in rows if r["kind"] == "word"}) != 16:
        raise ValueError("Expected 16 unique speech sources")
    return {"n": len(rows), "speakers": 16, "samples": sum(r["samples"] for r in rows), "per_block": COUNTS}


def load():
    rows = source.read(PANEL)
    totals = validate(rows)
    expected = {(r["block"], r["index"]): r for r in candidates()}
    for r in rows:
        path = HOME / (r["id"] + ".f32")
        if source.digest(path) != r["pcm"] or path.stat().st_size != r["samples"] * 4:
            raise ValueError("Changed PCM")
        if r["kind"] == "word" and any(r[k] != v for k, v in expected[r["block"], r["index"]].items()):
            raise ValueError("Changed fresh speakers")
    return rows, totals | {"panel_sha256": source.digest(PANEL)}


def worker():
    started = perf_counter_ns()
    rows = []
    fetch = sources.Fetch("commands")
    fetch.home = HOME
    fetch.limit = SPEC["payload_limit_bytes"]
    selected = candidates()
    if sum(r["size"] + 512 for r in selected) > fetch.limit:
        raise ValueError("Selected ranges exceed payload limit")
    try:
        for i, row in enumerate(selected):
            segment = sources.command_fetch(fetch, f"{i}.bin", row["offset"], row["size"] + 512)
            with (HOME / row["file"]).open("xb") as f:
                f.write(sources.extract(segment.read_bytes(), row))
            data = prepare.samples(row, HOME, "commands")
            rows.append(encode(row, data))
            rows.extend(controls(row, data))
    finally:
        fetch.close()
    rows.sort(key=lambda r: (r["block"], rank("order/" + r["id"])))
    source.freeze(PANEL, rows)
    _, totals = load()
    return totals | {
        "payload_bytes": fetch.total, "requests_sha256": source.digest(HOME / "requests.jsonl"),
        "earlier_speakers": 64, "earlier_speaker_overlap": 0,
        "peak": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "cpu_s": process_time_ns() / 1e9, "wall_s": (perf_counter_ns() - started) / 1e9,
    }
