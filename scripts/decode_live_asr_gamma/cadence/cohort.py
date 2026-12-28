from __future__ import annotations

import json
import resource
import wave
from collections import Counter
from time import perf_counter, process_time
from zipfile import ZipFile

import decode_live_asr_panel as panel

from .. import exposure, sources
from .plan import PRIVATE, ROOT, STUDY, source
from .schedule import PACKET, RATE

HOME = PRIVATE / "prepare"
PANEL = HOME / "panel.json"
MANUAL_SHA = "b56e5babb2496b8795deeeda7e71178d7fbc9963f94276cf2a3f4b56ebbc9f9d"
BEFORE = 12 * PACKET
AFTER = 32 * PACKET
GAP = 16 * PACKET
KINDS = STUDY["each_partition"]


def key(*args):
    return source.sha(json.dumps([STUDY["seed"], *args], separators=(",", ":")).encode())


def category(samples, words):
    for name, rule in KINDS.items():
        a, b = rule["seconds"]
        low, high = rule.get("words", [rule.get("min_words"), 10**6])
        if low <= words <= high and round(a * RATE) <= samples <= round(b * RATE):
            return name
    return None


def candidates(events, meeting):
    busy = 0
    for i, (onset, finish, speaker, token) in enumerate(events):
        start = onset - BEFORE
        free = start >= busy
        busy = max(busy, finish)
        if not free or not token:
            continue
        last = onset
        words = []
        for j in range(i, len(events)):
            a, b, who, word = events[j]
            if not word or who != speaker or a < last or a >= b or a - last >= GAP or b - onset > 6 * RATE:
                break
            words.append([word, a - start, b - start])
            last = b
            stop = b + AFTER + (start - b) % PACKET
            if stop > meeting["samples"] or (j + 1 < len(events) and events[j + 1][0] < stop):
                continue
            kind = category(b - onset, len(words))
            if kind is not None:
                name = meeting["meeting"]
                yield {
                    "kind": kind, "meeting": name, "speaker": speaker, "samples": stop - start,
                    "id": key(name, start, stop), "start": start, "stop": stop, "words": words.copy(),
                }
            break


def disjoint(a, b):
    return a["meeting"] != b["meeting"] or a["start"] >= b["stop"] or b["start"] >= a["stop"]


def select(pool, block):
    used, meetings, speakers = [], Counter(), Counter()
    for kind, rule in KINDS.items():
        choices = [r for r in pool if r["kind"] == kind]
        for _ in range(rule["count"]):
            if not choices:
                raise ValueError(f"Insufficient eligible {kind} material in partition {block}")
            item = min(choices, key=lambda r: (meetings[r["meeting"]], speakers[r["speaker"]], r["id"]))
            used.append(item | {"block": block})
            speakers[item["speaker"]] += 1
            meetings[item["meeting"]] += 1
            choices = [r for r in choices if disjoint(item, r)]
            pool = [r for r in pool if disjoint(item, r)]
    return sorted(used, key=lambda row: key("order", row["id"]))


def path(name):
    return panel.SOURCE / "audio" / (name + ".Mix-Headset.wav")


def audit(rows, manifest):
    fixed = source.read(ROOT.parent / "exposure.json")
    for p in (sources.TARGET, sources.INDEX, sources.PRIOR, panel.DATA, panel.MEETINGS, exposure.RECIPE):
        if source.digest(p) != fixed["paths"][str(p)]:
            raise ValueError("Changed AMI record")
    scenario = {r["meeting"]: r for r in source.read(panel.MEETINGS)}
    files = source.read(sources.TARGET)
    prior = source.read(sources.PRIOR)["rows"]
    head, heads = exposure.head_windows(prior, scenario)
    if heads != fixed["turn_sources"]:
        raise ValueError("Changed timing training rows")
    front = exposure.pretraining(files, scenario)
    previous = [
        {"meeting": r["meeting"], "speakers": list(scenario[r["meeting"]]["speakers"].values()),
         "start": r["start"], "stop": r["stop"]}
        for stage in source.read(panel.DATA)["panels"].values() for r in stage["rows"]
    ]
    index = source.read(sources.INDEX)["records"]
    by_file = {v["sha256"]: v for v in index.values() if v["source"] == "ami"}
    for name, entry in manifest.items():
        current = sources.fingerprint(path(name))
        if (
            name in files or current["sha256"] != entry["audio_sha256"] or current["channels"] != 1
            or current["frames"] != entry["samples"]
        ):
            raise ValueError("Wrong nonscenario recording")
        files[name] = current
        if match := by_file.get(current["sha256"]):
            stop = round(match["seconds"] * RATE)
            if stop != current["frames"] // exposure.WINDOW * exposure.WINDOW:
                raise ValueError("Changed SSL windows")
            front.append({"meeting": name, "start": 0, "stop": stop, "speakers": list(entry["speakers"].values())})
    tracks = {
        "earlier_asr": previous, "timing_fit": head["train"], "timing_selection": head["validation"],
        "gamma232_ssl": front, "any_gamma": head["train"] + head["validation"] + front,
    }
    if sum(b - a for v in exposure.by_source(files, rows).values() for a, b in v) != sum(r["samples"] for r in rows):
        raise ValueError("Repeated source audio")
    result = {name: exposure.coverage(files, rows, known) for name, known in tracks.items()}
    if result["earlier_asr"]["overlapping_samples"]:
        raise ValueError("Prior ASR material")
    return result


def validate(rows):
    if len(rows) != 36 or len({r["pcm"] for r in rows}) != 36 or len({r["id"] for r in rows}) != 36:
        raise ValueError("Changed panel")
    speakers, repeated = set(), set()
    for block, region in enumerate(STUDY["partitions"]):
        sub = [r for r in rows if r["block"] == block]
        if (
            Counter(r["kind"] for r in sub) != Counter({k: v["count"] for k, v in KINDS.items()})
            or any(not r["meeting"].startswith(region) for r in sub)
        ):
            raise ValueError("Invalid block membership")
        repeated.update(speakers.intersection(r["speaker"] for r in sub))
        speakers.update(r["speaker"] for r in sub)
    samples = sum(r["samples"] for r in rows)
    if samples > 184 * RATE or any(r["samples"] % PACKET or r["samples"] != r["stop"] - r["start"] for r in rows):
        raise ValueError("Invalid replay budget")
    return {
        "n": len(rows), "speakers": len(speakers), "shared_block_speakers": len(repeated),
        "meetings": len({r["meeting"] for r in rows}),
        "samples": samples, "words": sum(len(r["words"]) for r in rows), "panel_sha256": source.digest(PANEL),
    }


def load():
    rows = source.read(PANEL)
    for row in rows:
        pcm = HOME / (row["id"] + ".pcm")
        if pcm.stat().st_size != row["samples"] * 2 or source.digest(pcm) != row["pcm"]:
            raise ValueError("Changed input")
    return rows, validate(rows)


def worker():
    begin, cpu = perf_counter(), process_time()
    if source.digest(panel.MANUAL) != MANUAL_SHA:
        raise ValueError("Changed annotations")
    manifest = {r["meeting"]: r for r in source.read(panel.SPEAKERS) if r["split"] == "train"}
    coverage = {}
    rows = []
    with ZipFile(panel.MANUAL) as bank:
        for block, region in enumerate(STUDY["partitions"]):
            pool = [r for k, m in sorted(manifest.items()) if k.startswith(region)
                    for r in candidates(panel.events(bank, m), m)]
            coverage[region] = dict(Counter(r["kind"] for r in pool))
            source.freeze(HOME / (region + ".json"), coverage[region])
            rows.extend(select(pool, block))
    exposure_counts = audit(rows, manifest)
    for r in rows:
        with wave.open(str(path(r["meeting"]))) as f:
            if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (RATE, 1, 2):
                raise ValueError("Changed source geometry")
            f.setpos(r["start"])
            pcm = f.readframes(r["samples"])
        if len(pcm) != 2 * r["samples"]:
            raise ValueError("Truncated replay")
        with (HOME / (r["id"] + ".pcm")).open("xb") as stream:
            stream.write(pcm)
        r["pcm"] = source.sha(pcm)
    source.freeze(PANEL, rows)
    return validate(rows) | {
        "eligible": coverage, "exposure": exposure_counts, "payload_bytes": 0, "manual_sha256": MANUAL_SHA,
        "wall_s": perf_counter() - begin, "cpu_s": process_time() - cpu,
        "peak": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
