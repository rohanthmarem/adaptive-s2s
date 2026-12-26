import hashlib
import json
import os
import time
import wave
from collections import Counter
from urllib.parse import quote
from urllib.request import urlopen

import action_transfer_smooth as sm
from action_transfer_icsi import CONFIG, digest

CACHE = CONFIG.parents[2] / "out/action_transfer/smooth"
LIMITS = {"train": 96, "dev": 48, "evaluation": 96}
BASELINE = CONFIG.with_name("action_transfer_smooth.json")
PLAN = CONFIG.with_name("action_transfer_draft.json")


def hashed(text):
    return hashlib.sha256(text.encode()).hexdigest()


def identifier(record):
    return hashed(json.dumps(record, sort_keys=True, separators=(",", ":")))


def fold(path):
    block = sm.partition(path)
    if block == 0:
        return "dev" if int(hashed("smooth-draft-v1:" + sm.conversation(path)), 16) % 4 == 0 else "train"
    return "evaluation" if block == 1 else "reserve"


def manifest(body):
    _, summary = sm.catalog(body)
    if summary != json.loads(BASELINE.read_text())["catalog"]:
        raise ValueError("Changed source membership")
    files = {f["rfilename"]: f for f in body["siblings"]}
    fragments = {
        p: [(sm.conversation(p), i) for i in p.rsplit("_seg", 1)[1].removesuffix("_active.json").split("_")]
        for p in files
        if p.endswith("_active.json")
    }
    usage = Counter(item for parts in fragments.values() for item in parts)
    result = {}
    for part, limit in LIMITS.items():
        matching = [p for p in fragments if fold(p) == part and all(usage[x] == 1 for x in fragments[p])]
        paths = sorted(matching, key=lambda p: hashed("smooth-audio-v1:" + p))[:limit]
        if len(paths) != limit:
            raise ValueError("Incomplete input split")
        result[part] = []
        for path in paths:
            wav = files[path[:-5] + ".wav"]
            result[part].append(
                {
                    "clip": path,
                    "source": hashed(sm.conversation(path)),
                    "audio": wav["lfs"]["sha256"],
                    "bytes": wav["size"],
                    "annotation": files[path]["blobId"],
                    "size": files[path]["size"],
                }
            )
    for field in ("audio", "annotation"):
        if len({r[field] for rows in result.values() for r in rows}) != sum(LIMITS.values()):
            raise ValueError("Repeated material")
    if len({r["source"] for rows in result.values() for r in rows}) != sum(
        len({r["source"] for r in rows}) for rows in result.values()
    ):
        raise ValueError("Source overlap")
    return result


def read_plan():
    return json.loads(PLAN.read_text())


def read_manifest():
    data = json.loads((CACHE / "manifest.json").read_text())
    if identifier(data) != read_plan()["manifest_sha256"]:
        raise ValueError("Unregistered manifest")
    return data


def atomic(path, record):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(record, sort_keys=True, allow_nan=False))
    tmp.replace(path)


def audio_path(row):
    return CACHE / (row["audio"] + ".wav")


def download(path, row):
    if fold(row["clip"]) not in ("train", "dev"):
        raise ValueError("Only pilot recordings may be cached")
    if path.exists():
        if path.stat().st_size != row["bytes"] or digest(path) != row["audio"]:
            raise ValueError("Corrupted local recording")
        return
    tmp = path.with_suffix(".wav.part")
    url = f"{sm.SOURCE}/resolve/{sm.REVISION}/{quote(row['clip'][:-5] + '.wav', safe='/')}"
    sha = hashlib.sha256()
    start = time.monotonic()
    try:
        with urlopen(url, timeout=15) as source, tmp.open("wb") as target:
            while block := source.read(256 * 1024):
                target.write(block)
                sha.update(block)
                if target.tell() > row["bytes"] or time.monotonic() - start > 180:
                    raise ValueError("Oversized or stalled audio")
        if tmp.stat().st_size != row["bytes"] or sha.hexdigest() != row["audio"]:
            raise ValueError("Wrong audio checksum")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def metadata(row):
    if fold(row["clip"]) not in ("train", "dev"):
        raise ValueError("Only seen pilot annotations can be cached")
    instances = sm.annotation({"rfilename": row["clip"], "size": row["size"], "blobId": row["annotation"]})
    ref = sm.reference(instances)
    speakers = {}
    words = {}
    spans = []
    for x in ref.spans:
        actor = speakers.setdefault(x.actor, len(speakers))
        word = words.setdefault(x.word, len(words) + 1) if x.word else 0
        spans.append([x.start, x.end, ref.channel[x.actor], actor, x.act, word])
    return {"annotation": row["annotation"], "audio": row["audio"], "spans": spans}


def stage():
    os.setpriority(os.PRIO_PROCESS, 0, 16)
    CACHE.mkdir(parents=True, exist_ok=True)
    data = manifest(json.loads(sm.fetch(sm.INDEX, 2_000_000)))
    plan = read_plan()
    if identifier(data) != plan["manifest_sha256"]:
        raise ValueError("Unregistered staged data")
    atomic(CACHE / "manifest.json", data)
    start = time.monotonic()
    for part in ("train", "dev"):
        for i, row in enumerate(data[part]):
            if fold(row["clip"]) != part:
                raise ValueError("Out-of-split audio request")
            path = audio_path(row)
            for attempt in range(3):
                try:
                    download(path, row)
                    item = metadata(row)
                    break
                except OSError:
                    if attempt == 2:
                        raise
            with wave.open(str(path)) as w:
                rate = w.getframerate()
                if (
                    rate != 48000
                    or w.getnchannels() not in (2, 3, 4)
                    or w.getsampwidth() != 2
                    or w.getcomptype() != "NONE"
                ):
                    raise ValueError("Unsupported SmoothConv stream")
                item.update(samples=w.getnframes(), channels=w.getnchannels(), rate=rate)
            atomic(path.with_suffix(".labels"), item)
            if i % 12 == 0 or i + 1 == len(data[part]):
                print(part, i + 1, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    stage()
