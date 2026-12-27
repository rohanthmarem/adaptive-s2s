import argparse
import hashlib
import io
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from scripts import v6_prosem as ps

DESIGN = ps.RESULTS / "delivery_source.json"
PANEL = ps.RESULTS / "delivery_inventory.json"
SPEC = json.loads(DESIGN.read_bytes())
DATA = SPEC["dataset"]
ROOT = Path("out/encoder_v6/delivery")
INDEX = ROOT / DATA["examples"]["rfilename"]
PARTS = tuple(DATA["modes"])


def verify_index(path, size, blob):
    if path.stat().st_size != size:
        raise ValueError("Changed example manifest size")
    content = path.read_bytes()
    if hashlib.sha1(f"blob {size}\0".encode() + content, usedforsecurity=False).hexdigest() != blob:
        raise ValueError("Changed example manifest revision")


def verify_file(path, spec):
    if "blobId" in spec:
        verify_index(path, spec["size"], spec["blobId"])
    elif path.stat().st_size != spec["bytes"] or ps.digest(path) != spec["sha256"]:
        raise ValueError("Changed delivery shard")


def chosen():
    train = [x for x in DATA["files"] if x["split"] == "train"]
    return [train[k] for k in DATA["train_indices"]] + [
        x for x in DATA["files"] if x["split"] != "train"
    ]


def download(spec):
    import requests

    name = spec.get("path", spec.get("rfilename"))
    path = ROOT / name
    if path.exists():
        verify_file(path, spec)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    length = spec.get("bytes", spec.get("size"))
    part = path.with_name(path.name + ".part")
    offset = part.stat().st_size if part.exists() else 0
    if offset > length:
        raise ValueError("Delivery partial exceeds source size")
    if offset < length:
        url = f"{DATA['url']}/resolve/{DATA['revision']}/{name}"
        headers = {"Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        with requests.get(url, headers=headers, stream=True, timeout=(6, 16)) as r:
            r.raise_for_status()
            if r.status_code == 206:
                if r.headers.get("Content-Range") != f"bytes {offset}-{length - 1}/{length}":
                    raise ValueError("Incorrect resume range")
            elif r.status_code == 200:
                offset = 0
            else:
                raise ValueError("Unknown shard response")
            with part.open("ab" if offset else "wb") as f:
                if f.tell() != offset:
                    raise ValueError("Stale shard writer")
                for data in r.iter_content(1 << 20):
                    if f.tell() + len(data) > length:
                        raise ValueError("Oversized delivery response")
                    f.write(data)
    verify_file(part, spec)
    part.replace(path)
    print(name, length, flush=True)


def nonempty(x):
    return isinstance(x, str) and x.strip()


def pairs(rows, counts):
    grouped = defaultdict(list)
    across = {}
    files = set()
    ids = set()
    for row in rows:
        part = row["split"]
        key = row["utterance_id"]
        sha = row["audio_sha256"]
        if (
            part not in PARTS
            or sha in files
            or not re.fullmatch("[a-f0-9]{64}", sha)
            or row["case_id"] in ids
            or row["sample_rate"] != SPEC["audio"]["sr_in"]
            or not 0.08 <= row["duration_seconds"] <= SPEC["audio"]["max_seconds"]
            or row["delivery"] not in DATA["deliveries"]
            or any(
                not nonempty(row[k])
                for k in ("case_id", "teacher_response", "utterance_id", *SPEC["rows"]["same"])
            )
        ):
            raise ValueError("Invalid delivery metadata")
        for name in ("family_id", "text"):
            value = row[name]
            if across.setdefault((name, value), part) != part:
                raise ValueError("Split leakage")
        grouped[key].append(row)
        files.add(sha)
        ids.add(row["case_id"])
    output = {name: [] for name in PARTS}
    for key, items in sorted(grouped.items()):
        if len(items) != 2:
            raise ValueError("Expected a complete two-recording pair")
        a, b = sorted(items, key=lambda x: x["audio_sha256"])
        if a["delivery"] == b["delivery"] or any(a[k] != b[k] for k in SPEC["rows"]["same"]):
            raise ValueError("Pair identity changed")
        output[a["split"]].append((a, b))
    if {k: len(v) for k, v in output.items()} != counts:
        raise ValueError("Incomplete split")
    return output


def read_index():
    ps.committed(DESIGN)
    verify_file(INDEX, DATA["examples"])
    rows = [json.loads(line) for line in INDEX.read_bytes().splitlines()]
    pairs(rows, DATA["totals"])
    return rows


def decode(row, value):
    import soundfile as sf

    from scripts.v6_language_features import normalize

    if hashlib.sha256(value).hexdigest() != row["audio_sha256"]:
        raise ValueError("Changed embedded audio")
    x, sr = sf.read(io.BytesIO(value), dtype="float32")
    if (
        sr != row["sample_rate"]
        or x.ndim != 1
        or not math.isclose(len(x) / sr, row["duration_seconds"], abs_tol=1 / sr)
    ):
        raise ValueError("Unexpected channel count, duration or sample rate")
    return normalize(x, sr)


def inventory():
    rows = read_index()
    groups = pairs(rows, DATA["totals"])
    summary = {}
    for split, records in groups.items():
        info = {"pairs": len(records), "families": len({a["family_id"] for a, b in records})}
        if split != "test":
            info["requested"] = dict(Counter(x["delivery"] for pair in records for x in pair))
            info["identical"] = sum(
                a["teacher_response"] == b["teacher_response"] for a, b in records
            )
        summary[split] = info
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["inventory", "pull"])
    parser.add_argument("--seconds", type=float, default=3600)
    args = parser.parse_args()
    ps.committed(DESIGN)
    start = time.monotonic()
    download(DATA["examples"])
    inventory()
    if args.action == "pull":
        for file in chosen():
            if time.monotonic() - start < args.seconds:
                download(file)
