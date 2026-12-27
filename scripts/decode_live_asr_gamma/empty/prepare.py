from __future__ import annotations

import gc
import resource
from collections import Counter
from time import perf_counter_ns, process_time_ns

from . import sources
from .design import PRIVATE, RATE, TAIL, source


def generate(row, cohort):
    import numpy as np

    index = row["index"]
    length = (index + 1) * (RATE // 2) + (97 if cohort == "commands" else 0)
    if row["kind"] == "silence":
        return np.zeros(length, np.float32)
    rng = np.random.default_rng(int(sources.rank(row["file"])[:16], 16))
    noise = rng.normal(0.0, (0.003, 0.02, 0.003, 0.002)[index], length)
    if index == 2:
        noise += 0.025 * np.sin(2 * np.pi * (50 if cohort == "slurp" else 60) * np.arange(length) / RATE)
    if index == 3:
        noise[490::3703] += 0.45
    return noise.astype(np.float32)


def samples(row, home, cohort):
    import numpy as np
    import soundfile as sf
    import soxr

    if row["kind"] in ("silence", "noise"):
        audio = generate(row, cohort)
    else:
        path = home / row["file"]
        row["source_sha256"] = source.digest(path)
        with sf.SoundFile(path) as file:
            rate = file.samplerate
            if not 8000 <= rate <= 48000 or file.channels != 1 or not 0 < len(file) <= 5 * rate:
                raise ValueError("Unsupported geometry")
            if row["kind"] == "environment":
                if len(file) != 5 * rate or rate != 44100:
                    raise ValueError("ESC-10 geometry changed")
                file.seek(rate * 3 // 2)
                audio = file.read(2 * rate, dtype="float32")
            else:
                if cohort == "commands" and (rate != RATE or len(file) > RATE):
                    raise ValueError("Unexpected command duration")
                if cohort == "slurp" and row["geometry"] != [len(file), rate]:
                    raise ValueError("SLURP geometry changed")
                audio = file.read(dtype="float32")
                if len(audio) != len(file):
                    raise ValueError("Truncated recording")
        if rate != RATE:
            audio = soxr.resample(audio, rate, RATE, quality="HQ")
    if audio.ndim != 1 or not np.isfinite(audio).all() or not 0 < len(audio) <= 5 * RATE:
        raise ValueError("Invalid turn samples")
    return np.pad(audio, (0, TAIL)).astype("<f4").tobytes()


def validate(cohort, rows):
    if any((r["kind"] in ("brief", "regular")) != bool(r["ref"]) or (r["ref"] and not r.get("speaker")) for r in rows):
        raise ValueError("Changed positive or negative control")
    groups = {"brief": 16, "regular": 16} if cohort == "slurp" else {"brief": 32}
    groups.update(environment=4, silence=2, noise=2)
    speakers = set()
    for block in (0, 1):
        current = [r for r in rows if r["block"] == block]
        if Counter(r["kind"] for r in current) != Counter(groups):
            raise ValueError("Block imbalance")
        spoken = [r for r in current if r["ref"]]
        ids = {r["speaker"] for r in spoken}
        if speakers & ids or len(spoken) != 32 or len({(r["kind"], r["speaker"]) for r in spoken}) != 32:
            raise ValueError("Speaker contamination")
        speakers.update(ids)
        if cohort == "commands" and Counter(r["ref"] for r in spoken) != Counter(dict.fromkeys(sources.WORDS, 4)):
            raise ValueError("Command imbalance")
    if len(rows) != 80 or len(speakers) < 32 or len({r["file"] for r in rows}) != 80:
        raise ValueError("Unexpected panel size")
    if len({r["pcm"] for r in rows if r["kind"] != "silence"}) != 76:
        raise ValueError("Duplicated nonsilent clips")
    if any(
        not TAIL < r["samples"] <= 5 * RATE + TAIL
        or r["id"] != sources.rank(r["file"])
        for r in rows
    ):
        raise ValueError("Changed duration or identifier")
    if cohort == "slurp" and any(len({r[k] for r in rows if r["ref"]}) != 64 for k in ("ref", "prompt", "recording")):
        raise ValueError("Duplicated SLURP request")
    return {"speakers": len(speakers), "samples": sum(r["samples"] for r in rows), "per_block": groups}


def panel(cohort):
    home = PRIVATE / cohort / "prepare"
    rows = source.read(home / "panel.json")
    totals = validate(cohort, rows)
    for r in rows:
        path = home / (r["id"] + ".f32")
        if path.stat().st_size != r["samples"] * 4 or source.digest(path) != r["pcm"]:
            raise ValueError("Changed PCM")
    return rows, totals


def worker(cohort):
    start = perf_counter_ns()
    fetch = sources.Fetch(cohort)
    try:
        rows, coverage = (sources.slurp if cohort == "slurp" else sources.commands)(fetch)
        rows += sources.negatives(fetch, cohort)
    finally:
        fetch.close()
    gc.collect()
    for r in rows:
        pcm = samples(r, fetch.home, cohort)
        r.update(samples=len(pcm) // 4, pcm=source.sha(pcm), id=sources.rank(r["file"]))
        with (fetch.home / (r["id"] + ".f32")).open("xb") as f:
            f.write(pcm)
    rows.sort(key=lambda r: (r["block"], sources.rank("order/" + r["id"])))
    totals = validate(cohort, rows)
    dest = fetch.home / "panel.json"
    source.freeze(dest, rows)
    return {
        **totals, "coverage": coverage, "panel_sha256": source.digest(dest),
        "requests_sha256": source.digest(fetch.home / "requests.jsonl"),
        "esc10": [
            {"file": r["file"], "sha256": r["source_sha256"], "category": r["category"],
             "license_entry": r["attribution"]}
            for r in rows if r["kind"] == "environment"
        ],
        "payload_bytes": fetch.total, "peak": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "elapsed_ms": (perf_counter_ns() - start) / 1e6, "cpu_ms": process_time_ns() / 1e6,
    }
