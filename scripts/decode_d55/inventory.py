from __future__ import annotations

import sys
from array import array
from collections import Counter, defaultdict

from . import RATE, digest, pin, read, require, sha


KINDS = ("long", "brief")
ORDER = ((0, "long", "stock"), (1, "long", "shadow"), (1, "brief", "stock"), (0, "brief", "shadow"))
KEYS = ("id", "team", "meeting", "start", "stop", "kind", "pcm", "float32")


def rank(name):
    return sha(("D55.ami.v1:" + name).encode())


def convert(raw, count):
    require(len(raw) == 2 * count and 0 < count <= 10 * RATE, "input extent")
    values = array("h")
    values.frombytes(raw)
    if sys.byteorder != "little":
        values.byteswap()
    floats = array("f", (x / 32768 for x in values))
    if sys.byteorder != "little":
        floats.byteswap()
    return floats.tobytes()


def fingerprint(raw, count):
    return sha(raw), sha(convert(raw, count))


def source(files, row):
    info = files[row["meeting"]]
    require(0 <= row["start"] < row["stop"] <= info["frames"], "recording extent")
    return info["pcm"], info["channels"], info["frames"]


def select(candidates, files, known, identify):
    counts = Counter()
    intervals = defaultdict(list)
    ids, hashes = set(), set()

    def block(row):
        intervals[source(files, row)].append((row["start"], row["stop"]))
        ids.add(row.get("id"))
        hashes.update(row[k] for k in ("pcm", "float32") if k in row)

    for row in known:
        block(row)
    chosen = []
    require(len(candidates) == 8, "team count")
    for team in sorted(candidates, key=rank):
        for kind in KINDS:
            clips = [r for r in candidates[team] if r["kind"] == kind]
            counts[kind + "_candidates"] += len(clips)
            for row in sorted(clips, key=lambda r: rank(r["id"])):
                require(row["team"] == team, "team")
                if row["meeting"] not in files:
                    counts["unsealed_recording"] += 1
                    continue
                key = source(files, row)
                if row["id"] in ids:
                    counts["id"] += 1
                    continue
                if any(row["start"] < b and a < row["stop"] for a, b in intervals[key]):
                    counts["overlap"] += 1
                    continue
                pcm, float32 = identify(row)
                if hashes.intersection((pcm, float32)):
                    counts["pcm"] += 1
                    continue
                selected = {k: row[k] for k in KEYS[:-2]} | dict(pcm=pcm, float32=float32)
                block(selected)
                chosen.append(selected)
                break
            else:
                raise ValueError("insufficient unexposed windows")
    validate_assignment(chosen)
    return chosen, counts


def validate_assignment(rows):
    teams = sorted({row["team"] for row in rows}, key=rank)
    require(len(teams) == 8 and len(rows) == 16 and
            all(len({row[k] for row in rows}) == 16 for k in ("id", "pcm", "float32")), "assignment")
    for i, row in enumerate(rows):
        n = row["stop"] - row["start"]
        require(set(row) == set(KEYS) and row["team"] == teams[i // 2] and row["kind"] == KINDS[i % 2]
                and row["start"] >= 0 and (8000 <= n <= 40000 if i % 2 else 96000 <= n <= 160000),
                "strata")


def schedule(rows, block):
    validate_assignment(rows)
    require(1 <= block <= 4, "block")
    start = block - 1
    ordered = ORDER[start:] + ORDER[:start]
    result = []
    for team, kind, first in ordered:
        slot = 4 * start + 2 * team + KINDS.index(kind)
        result.extend(((slot, first), (slot, "shadow" if first == "stock" else "stock")))
    return result


def read_pcm(row):
    from decode_live_asr_panel import pcm

    raw = pcm(row)
    payload = convert(raw, row["stop"] - row["start"])
    require(sha(raw) == row["pcm"] and sha(payload) == row["float32"], "changed PCM")
    return payload


def inputs():
    import decode_live_asr_panel as panel
    from decode_live_asr_gamma import exposure, sources
    from scripts import decode_d51 as previous

    authority = previous.protocol()["source_sha256"]
    for path in (panel.DATA, sources.TARGET, exposure.OUT):
        require(digest(path) == authority[str(path)], "panel pin")
    data = read(panel.DATA)
    for path in (panel.MANUAL, panel.SPEAKERS, panel.MEETINGS, panel.PRIOR):
        require(digest(path) == data["data"][str(path)], "panel source")
    records = read(exposure.OUT)
    for path in (sources.INDEX, exposure.RECIPE, exposure.ALIGN, sources.PRIOR, sources.TARGET):
        require(digest(path) == records["paths"][str(path)], "exposure source")
    require(panel.PAD == 2560 and panel.SR == RATE, "panel constants")
    return data["panels"], read(sources.TARGET)


def inventory():
    import decode_live_asr_panel as panel
    from decode_live_asr_gamma import exposure, sources
    from scripts import decode_d42, decode_d51

    panels, files = inputs()
    manifest = {m["meeting"]: m for m in read(panel.MEETINGS)}
    allowed = {m["meeting"] for m in panel.split()["development"]}
    teams = {manifest[m]["team"] for m in allowed}
    require(len(teams) == 8 and all(manifest[m]["split"] == "train" for m in allowed), "development")
    pool = panel.pool("development")
    require(set(pool) == teams and all(r["meeting"] in allowed for rows in pool.values() for r in rows),
            "team selection")
    prior = [r for r in read(panel.PRIOR)["rows"] if r["kind"] == "ami"]
    require(any(r["pcm"] == decode_d42.SMOKE for r in prior), "missing calibration exclusion")
    dev = panels["development"]
    history = sorted((r for rows in pool.values() for r in panel.choose(rows, 6)), key=lambda r: r["id"])
    require(panel.signature(history) == dev["selection"], "development changed")
    blocked = dev["rows"] + panels["confirmation"]["rows"]
    rules = decode_d51.protocol()
    require(all(r in blocked for key in ("qualification", "reserved") for r in rules[key]["ordered"]),
            "prior reservations")
    seen = set()

    def identify(row):
        name = row["meeting"]
        if name not in seen:
            path = panel.path_for(name)
            require(path.resolve().parent == path.parent.resolve()
                    and sources.fingerprint(path) == files[name], "recording fingerprint")
            seen.add(name)
        return fingerprint(panel.pcm(row), row["stop"] - row["start"])

    rows, rejected = select(pool, files, prior + blocked, identify)
    by_id = {r["id"]: r for group in pool.values() for r in group}
    full = [by_id[r["id"]] for r in rows]
    actors = {r["speaker"] for r in full}
    require(all(not actors.intersection(m["speakers"].values()) for k, m in manifest.items()
                if k not in allowed), "actor outside development")
    train = [r for r in prior if r["meeting"] in allowed]
    heads, speaker_pin = exposure.head_windows(train, manifest)
    require(not heads["validation"], "validation labels")
    head = [r | {"speakers": []} for r in prior if r["meeting"] not in allowed]
    tracks = {
        "gamma_fit": heads["train"] + [r for r in head if r["split"] == "train"],
        "gamma_selection": [r for r in head if r["split"] == "validation"],
        "gamma232_ssl": exposure.pretraining(files, manifest),
        "live_asr_development": [r | {"speakers": [r["speaker"]]} for r in history],
        "live_asr_confirmation": [r | {"speakers": []} for r in panels["confirmation"]["rows"]],
    }
    require(all(r["meeting"] not in allowed for r in tracks["live_asr_confirmation"]),
            "reserved contamination")
    tracks["any"] = [r for group in tracks.values() for r in group]
    counts = exposure.cohort(files, full, tracks)
    require(all(v["overlapping_samples"] == 0 for k, v in counts["exposure"].items()
                if k not in {"gamma232_ssl", "any"}), "unexpected exposure")
    return dict(rows=rows, assignment=pin(rows), speakers_source=speaker_pin,
                checked_recordings=len(seen), counts=counts, exclusions=rejected)
