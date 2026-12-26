import argparse
import binascii
import bisect
import csv
import hashlib
import json
import random
import re
import struct
import time
import urllib.error
import urllib.request
import zlib
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "experiments/encoder_v6/filler_protocol.json"
CFG = json.loads(PROTOCOL.read_text())
WORK = ROOT / "out/encoder_v6/fillers"
PREFIX = "PodcastFillers/audio/clip_wav/test/"


def select(rows, licenses):
    groups = defaultdict(list)
    music = defaultdict(list)
    classes = CFG["positives"] + CFG["controls"]
    for row in rows:
        show = row["podcast_filename"]
        if licenses.get(show) not in CFG["license_allow"]:
            continue
        onset = float(row["clip_start_inepisode"])
        label = row["label_full_vocab"]
        if label == "Music":
            music[show].append(onset)
        if label not in classes or row["clip_split_subset"] != CFG["split"] or row["episode_split_subset"] != CFG["split"]:
            continue
        if float(row["confidence"]) < CFG["min_confidence"] or int(row["n_annotators"]) < CFG["min_annotators"]:
            continue
        duration = float(row["duration"])
        if CFG["min_seconds"] <= duration <= CFG["max_seconds"]:
            groups[show].append((row["clip_name"], label, onset, duration))
    result = []
    rng = random.Random(CFG["seed"])
    for show, events in sorted(groups.items()):
        busy = sorted(music[show])
        gap = CFG["minimum_separation_seconds"]

        def free(onset):
            i = bisect.bisect_left(busy, onset)
            return all(abs(value - onset) >= gap for value in busy[max(0, i - 1):i + 1])

        choices = defaultdict(list)
        for event in sorted(events):
            if free(event[2]):
                choices[event[1] if event[1] in CFG["controls"] else "filler"].append(event)
        for key in sorted(choices):
            rng.shuffle(choices[key])
        drawn = 0
        while drawn < CFG["max_pairs_per_episode"]:
            initial = drawn
            for label in CFG["controls"]:
                if drawn == CFG["max_pairs_per_episode"]:
                    break
                while choices[label]:
                    name, _, start, length = choices[label].pop()
                    if not free(start):
                        continue
                    candidates = [x for x in choices["filler"] if free(x[2]) and abs(x[2] - start) >= gap
                                  and abs(x[3] - length) <= CFG["duration_gap_seconds"]]
                    if not candidates:
                        continue
                    match = min(candidates, key=lambda x: abs(x[3] - length))
                    for t in [start, match[2]]:
                        bisect.insort(busy, t)
                    drawn += 1
                    result.append((match[0], name, show, label))
                    break
            if drawn == initial:
                break
    return result


def manifest(work):
    for filename, key in (("catalog.bin", "catalog"), ("license.csv", "audio_licenses"), ("PodcastFillers.csv", "annotations")):
        if hashlib.sha256((work / filename).read_bytes()).hexdigest() != CFG[key]:
            raise ValueError(f"PodcastFillers source mismatch for {filename}")
    with (work / "license.csv").open() as source:
        licenses = {r["Episode_Name"]: r["license"] for r in csv.DictReader(source)}
    with (work / "PodcastFillers.csv").open() as source:
        return select(csv.DictReader(source), licenses)


def members(data):
    index, offset = {}, 0
    while offset < len(data):
        if offset + 46 > len(data):
            raise ValueError("Short zip directory header")
        h = struct.unpack_from("<I6H3I5H2I", data, offset)
        if h[0] != 0x02014B50:
            raise ValueError("Invalid zip directory")
        start = offset + 46
        name = data[start:start + h[10]].decode()
        offset = start + sum(h[10:13])
        if offset > len(data):
            raise ValueError("Truncated zip directory")
        if not name.startswith(PREFIX) or not name.endswith(".wav"):
            continue
        filename = name.removeprefix(PREFIX)
        if not re.fullmatch(r"[0-9]{5}\.wav", filename) or filename in index:
            raise ValueError("Unexpected audio member")
        if (h[3], h[4], h[13]) != (0, 8, 3) or not 0 < h[8] <= 65536 or not 0 < h[9] < 33000:
            raise ValueError("Unexpected audio format")
        position = h[-1]
        if position == 0xFFFFFFFF:
            extra = data[start + h[10]:start + h[10] + h[11]]
            position = None
            while len(extra) >= 4:
                kind, size = struct.unpack_from("<HH", extra)
                if kind == 1 and size >= 8:
                    position = struct.unpack_from("<Q", extra, 4)[0]
                    break
                extra = extra[4 + size:]
            if position is None:
                raise ValueError("Missing ZIP64 offset")
        index[filename] = position, 30 + h[10] + 32 + h[8], h[7]
    return index


def unpack(blob, filename, crc):
    if len(blob) < 30:
        raise ValueError("Missing clip header")
    h = struct.unpack_from("<I5H3I2H", blob)
    start = 30 + h[9] + h[10]
    if h[0] != 0x04034B50 or h[2:4] != (0, 8) or blob[30:30 + h[9]] != (PREFIX + filename).encode():
        raise ValueError("Wrong archive member")
    if h[6] != crc or not 32000 <= h[8] < 33000 or start + h[7] != len(blob):
        raise ValueError("Clip size or checksum mismatch")
    stream = zlib.decompressobj(-15)
    raw = stream.decompress(blob[start:], 33000)
    if not stream.eof or stream.unused_data or len(raw) != h[8] or binascii.crc32(raw) != crc:
        raise ValueError("Corrupt clip")
    return raw


def fetch(start, size, suffix="zip", total=5915177141):
    url = CFG["record"] + f"/files/PodcastFillers.{suffix}?download=1"
    end = start + size - 1
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
    with urllib.request.urlopen(request, timeout=30) as reply:
        if not (reply.status == 200 and start == 0 and size == total) and (
                reply.status != 206 or reply.getheader("Content-Range") != f"bytes {start}-{end}/{total}"):
            raise ValueError("Unexpected range response")
        if len(body := reply.read(size + 1)) != size:
            raise ValueError("Short or excessive response")
    return body


def prepare(work):
    work.mkdir(parents=True, exist_ok=True)
    targets = [
        ("catalog.bin", "catalog", lambda: fetch(5900636057, 14540986)),
        ("license.csv", "audio_licenses", lambda: zlib.decompress(fetch(3967, 6628, "z01", 6442450944), -15)),
        ("PodcastFillers.csv", "annotations", lambda: fetch(0, 21698037, "csv", 21698037)),
    ]
    for filename, key, make in targets:
        path = work / filename
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == CFG[key]:
            continue
        data = make()
        if hashlib.sha256(data).hexdigest() != CFG[key]:
            raise ValueError(f"Unexpected metadata content for {filename}")
        path.write_bytes(data)


def download(work, pairs, limit):
    directory = members((work / "catalog.bin").read_bytes())
    (work / "speech").mkdir(exist_ok=True)
    todo = [name for row in pairs for name in row[:2]]
    print("requested", len(todo), "unique", len(set(todo)), flush=True)
    for number, name in enumerate(todo[:limit], 1):
        start, size, crc = directory[name]
        dest = work / "speech" / name
        if dest.exists() and binascii.crc32(dest.read_bytes()) == crc:
            continue
        time.sleep(1.05)
        try:
            raw = unpack(fetch(start, size), name, crc)
        except urllib.error.HTTPError as error:
            if error.code not in (502, 503, 504):
                raise
            print("temporary error", number, error.code, flush=True)
            continue
        except (TimeoutError, urllib.error.URLError) as error:
            print("temporary error", number, str(error)[:90], flush=True)
            continue
        tmp = dest.with_suffix(".part")
        tmp.write_bytes(raw)
        tmp.replace(dest)
        if number % 25 == 0 or number <= 2:
            print("progress", number, flush=True)
    print("missing", sum(not (work / "speech" / name).is_file() for name in todo), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.prepare:
        prepare(args.work)
    pairs = manifest(args.work)
    print(len(pairs), len(set(x[2] for x in pairs)), Counter(x[3] for x in pairs))
    if args.download:
        download(args.work, pairs, args.limit)
