from __future__ import annotations

import argparse
import re
import wave
from collections import Counter, defaultdict
from importlib.metadata import version
from zipfile import ZipFile

import decode_live_asr_panel as ami
from spoken_reasoning import digest, sha

from scripts import maptask_download as files
from scripts.maptask_source import name, partitions, xml

from . import exposure

PROTOCOL = exposure.DIR / "external_protocol.json"
DATA = exposure.DIR / "external_inputs.json"
SPEC = ami.read(PROTOCOL)["data"]
PARTS = ("train", "dev")
QUADS = (1, 2, 4, 5, 6, 8)
LOCAL = frozenset(SPEC["local_fillers"])
ALLOWED = {d: p for p in PARTS for d in files.dialogues(p)}


def permitted(key):
    if key not in ALLOWED or int(key[1]) not in QUADS:
        raise ValueError("Outside HCRC train and development")
    return ALLOWED[key]


def roots():
    found = {}
    pins = {}
    for part in PARTS:
        path = files.SOURCE / (part + ".json")
        directory = files.WORK / part
        summary = directory / "integrity.json"
        channels = directory / "channels.json"
        proof = ami.read(summary)
        if proof["part"] != part or digest(channels) != proof["sha256"]["channels"]:
            raise ValueError("Unexpected channel receipt")
        levels = ami.read(channels)
        roster = ami.read(path)
        if set(roster) != set(files.dialogues(part)) or set(levels) != set(roster):
            raise ValueError("Unexpected HCRC source list")
        for key, item in roster.items():
            if permitted(key) != part:
                raise ValueError("Cross-split source")
            found[key] = item | {"levels": levels[key]}
        for p in (path, summary, channels):
            pins[str(p.relative_to(files.ROOT))] = digest(p)
    if len({r["sha256"] for r in found.values()}) != len(found):
        raise ValueError("Duplicate HCRC source")
    return found, pins


def cohort(z):
    if digest(files.SPEC) != SPEC["split_pin"] or sorted(SPEC["quads"]) != list(QUADS):
        raise ValueError("Changed speaker exclusions")
    allowed = {k: j for k, j in partitions(z).items() if k in ALLOWED}
    if set(allowed) != set(ALLOWED) or any(permitted(k) != v["split"] for k, v in allowed.items()):
        raise ValueError("Changed HCRC metadata")
    identity = {
        name(e.get("id")): tuple(e.get(f, "").casefold() for f in ("name", "age", "gender", "birthplace"))
        for e in xml(z, "corpus-resources/maptask-participants.xml")
    }
    sets = defaultdict(set)
    actors = set()
    for key, item in allowed.items():
        for speaker in item["speaker"].values():
            sets[identity[speaker]].add(int(key[1]))
            actors.add(speaker)
    if len(actors) != 48 or len(sets) != 47 or [v for v in sets.values() if len(v) > 1] != [{2, 4}]:
        raise ValueError("Changed duplicate speaker grouping")
    return allowed


def events(z, key, info):
    permitted(key)
    rows = []
    for role in ("f", "g"):
        tree = xml(z, f"timed-units/{key}.{role}.timed-units.xml")
        for event in tree:
            if event.tag != "tu":
                continue
            start, stop = [4 * round(float(event.get(k)) * 4000) for k in ("start", "end")]
            term = (event.text or "").strip().casefold().replace("’", "'")
            if not re.fullmatch("[a-z]+(?:['-][a-z]+)*", term):
                term = ""
            rows.append((start, stop, info["speaker"][role], term))
    return sorted(rows)


def selected(rows):
    count = Counter()
    tracks = Counter()
    main = [r for r in rows if r["kind"] != "brief"]
    brief = [r for r in rows if r["kind"] == "brief"]
    if len(main) < 16:
        raise ValueError("Missing primary cases")
    result = []
    for _ in range(16):
        row = min(
            main,
            key=lambda r: (
                not r["filled"],
                not r["local"],
                r["kind"] != "long",
                count[r["speaker"]],
                tracks[r["meeting"]],
                r["id"],
            ),
        )
        count[row["speaker"]] += 1
        tracks[row["meeting"]] += 1
        result.append(row)
        main.remove(row)
    speakers = sorted({r["speaker"] for r in brief})
    if len(speakers) != 8:
        raise ValueError("Unbalanced brief speech")
    for speaker in speakers:
        result.append(min((r for r in brief if r["speaker"] == speaker), key=lambda r: r["id"]))
    return result


def select():
    roster, pins = roots()
    pools = defaultdict(list)
    excluded = Counter()
    if files.ARCHIVE.stat().st_size != files.PLAN["annotations"]["bytes"]:
        raise ValueError("Source archive size changed")
    with ZipFile(files.ARCHIVE) as z:
        metadata = cohort(z)
        for key, item in sorted(roster.items()):
            info = metadata[key]
            quad = int(key[1])
            levels = item["levels"]
            if set(levels) != {"g", "f"}:
                excluded["incomplete"] += 1
                continue
            if {x["channel"] for x in levels.values()} != {0, 1} or any(
                abs(x["median_db"]) < 6 or x["agreement"] < 0.8 for x in levels.values()
            ):
                excluded["channel"] += 1
                continue
            m = {
                "meeting": key,
                "team": "q24" if quad in (2, 4) else key[:2],
                "samples": 4 * (item["frames"] // 5),
            }
            channel = {actor: levels[role]["channel"] for role, actor in info["speaker"].items()}
            terms = events(z, key, info)
            pins[key] = ami.signature(terms)
            for group in ami.sequences(terms):
                clip = ami.eligible(group, m, [])
                if not clip:
                    continue
                clip["channel"] = channel[clip["speaker"]]
                clip["local"] = any(w in LOCAL for w, _, _ in clip["words"])
                pools[quad].append(clip)
    all_rows = sorted([row for q in QUADS for row in selected(pools[q])], key=lambda r: r["id"])
    if len({r["id"] for r in all_rows}) != 144 or len({r["speaker"] for r in all_rows}) != 48:
        raise ValueError("Lost required dialogue coverage")
    return (
        all_rows,
        roster,
        {
            "excluded_dialogues": dict(excluded),
            "sources": ami.signature(pins),
            "pool": {str(q): dict(Counter(r["kind"] for r in rows)) for q, rows in sorted(pools.items())},
        },
    )


def pcm(row):
    import numpy as np
    import soxr

    key = row["meeting"]
    permitted(key)
    if row["start"] % 4 or row["stop"] % 4 or row["channel"] not in (0, 1) or row["stop"] <= row["start"]:
        raise ValueError("Invalid HCRC clip")
    start, stop = [row[k] // 4 * 5 for k in ("start", "stop")]
    with wave.open(str(files.audio_path(key))) as src:
        if (src.getframerate(), src.getnchannels(), src.getsampwidth()) != (20000, 2, 2):
            raise ValueError("Expected a 20 kHz stereo recording")
        src.setpos(start)
        data = src.readframes(stop - start)
    if len(data) != 4 * (stop - start):
        raise ValueError("Incomplete HCRC waveform")
    mono = np.frombuffer(data, dtype="<i2").reshape(-1, 2)[:, row["channel"]].astype(np.float32) / 32768.0
    output = soxr.resample(mono, 20000, ami.SR, quality="HQ")
    if (
        len(output) != row["stop"] - row["start"]
        or output.dtype != np.float32
        or not np.isfinite(output).all()
    ):
        raise ValueError("Invalid resampled audio")
    return output


def stats(rows):
    words = [w for r in rows for w, _, _ in r["words"]]
    return {
        "actors": len({r["speaker"] for r in rows}),
        "dialogues": len({r["meeting"] for r in rows}),
        "clips": len(rows),
        "words": len(words),
        "primary_fillers": sum(w in ami.FILLERS for w in words),
        "local_fillers": sum(w in LOCAL for w in words),
        "short": sum(b - a <= ami.PAD for r in rows for _, a, b in r["words"]),
        "seconds": sum(r["stop"] - r["start"] for r in rows) / ami.SR,
    }


def inventory():
    rows, roster, structure = select()
    old = ami.read(exposure.sources.PRIOR)["rows"]
    old_pcm = {v["pcm"] for v in old}
    sources = (
        {r["sha256"] for r in ami.read(exposure.sources.INDEX)["records"].values()}
        | {r["sha256"] for r in ami.read(exposure.sources.TARGET).values()}
        | {r["sha"] for r in old if "sha" in r}
    )
    signatures = set()
    exported = []
    by_dialogue = defaultdict(list)
    for r in rows:
        item = roster[r["meeting"]]
        if files.audio_path(r["meeting"]).stat().st_size != item["bytes"] or item["sha256"] in sources:
            raise ValueError("Invalid source or gamma exposure")
        stamp = sha(pcm(r).tobytes())
        if stamp in signatures or stamp in old_pcm:
            raise ValueError("Repeated clip or gamma20 training audio")
        signatures.add(stamp)
        by_dialogue[r["meeting"]].append((r["start"], r["stop"]))
        exported.append(
            {key: r[key] for key in ("meeting", "team", "channel", "start", "stop", "id", "kind")}
            | {"pcm": stamp}
        )
    if any(
        sum(b - a for a, b in spans) != sum(b - a for a, b in exposure.union(spans))
        for spans in by_dialogue.values()
    ):
        raise ValueError("Overlapping HCRC samples")
    return structure | {
        "protocol": digest(PROTOCOL),
        "registration": digest(exposure.OUT),
        "soxr": version("soxr"),
        "selection": ami.signature(rows),
        "demographic_groups": 47,
        "clusters": len({r["team"] for r in rows}),
        "gamma20_clip_matches": 0,
        "known_gamma_source_matches": 0,
        "gamma_known_overlap_s": 0,
        "by_split": dict(Counter(permitted(r["meeting"]) for r in rows)),
        "all": stats(rows),
        "main": stats([r for r in rows if r["kind"] != "brief"]),
        "long": stats([r for r in rows if r["kind"] == "long"]),
        "brief": stats([r for r in rows if r["kind"] == "brief"]),
        "rows": exported,
    }


def check_sources(check=None):
    items, _ = roots()
    for key in sorted({r["meeting"] for r in ami.read(DATA)["rows"]}):
        permitted(key)
        if check is not None:
            check()
        if digest(files.audio_path(key)) != items[key]["sha256"]:
            raise ValueError("Changed HCRC speaker source")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("freeze", "check", "sources"))
    args = p.parse_args()
    if args.action == "sources":
        check_sources()
        print("Source SHA256 verified")
    else:
        actual = inventory()
        if args.action == "freeze":
            ami.freeze(DATA, actual)
        elif actual != ami.read(DATA):
            raise ValueError("HCRC registration changed")
        print({k: v for k, v in actual.items() if k != "rows"})
