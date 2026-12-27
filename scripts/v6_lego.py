import argparse
import csv
import hashlib
import io
import json
import re
import tempfile
import unicodedata
import zipfile
from pathlib import Path

import numpy as np

from scripts import run_v6_attribute_transfer as transfer
from scripts.v6_cache import digest

DESIGN = transfer.paths.DESIGN.with_name("lego_plan.json")
PLAN = json.loads(DESIGN.read_bytes())
ROOT = transfer.WORK.parent / "lego"
ZIP = ROOT / "LEGOv2.zip"
CSV = "LEGOv2/corpus/csv/interactions.csv"
INDEX = ROOT / "index.json"
AUDIO = "LEGOv2/audio/"
ARMS = PLAN["primary"] + PLAN["control_models"]


def hash_text(text):
    normal = " ".join(
        re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())
    )
    return hashlib.sha256(normal.encode()).hexdigest() if normal else ""


def metadata(row):
    if (
        len(row) != 60
        or not re.fullmatch(r"\d{8}/\d{3}/\d{3}\.wav", row[54])
        or row[3] not in ("complete", "no match")
    ):
        raise ValueError("Unmatched call exchange")
    return {
        "call": int(row[0]),
        "file": row[54],
        "turn": int(row[47]),
        "barge_in": int(row[16]),
        "low_asr_confidence": -float(row[20]),
        "asr": hash_text(row[2]) if row[3] == "complete" else "",
    }


def interactions(archive, outcomes):
    content = archive.read(CSV)
    if hashlib.sha256(content).hexdigest() != PLAN["csv"]:
        raise ValueError("Unexpected call metadata")
    source = csv.reader(
        io.StringIO(content.decode("latin1")), delimiter=";", escapechar="\\"
    )
    files = set(archive.namelist())
    entries = []
    for row in source:
        if len(row) != 60:
            raise ValueError("Expected sixty columns")
        if row[54].endswith(".wav") and AUDIO + row[54] in files:
            entries.append((metadata(row), row[55] if outcomes else None))
    if (
        source.line_num != PLAN["rows"]
        or len(entries) != PLAN["clips"]
        or len({m["call"] for m, _ in entries}) != PLAN["calls"]
        or len({m["file"] for m, _ in entries}) != len(entries)
        or len({(m["call"], m["turn"]) for m, _ in entries}) != len(entries)
    ):
        raise ValueError("Unexpected call membership")
    return sorted(entries, key=lambda pair: (pair[0]["call"], pair[0]["turn"]))


def prepare():
    import soundfile as sf
    import soxr

    from adaptive_s2s.causal_prosody import extract_causal_frames

    if digest(ZIP) != PLAN["archive"]:
        raise ValueError("Unrecognized source")
    meta = []
    shards = []
    with zipfile.ZipFile(ZIP) as archive:
        names = interactions(archive, False)
        for start in range(0, len(names), PLAN["shard"]):
            parts = []
            for item, _ in names[start : start + PLAN["shard"]]:
                raw = archive.read(AUDIO + item["file"])
                x, rate = sf.read(io.BytesIO(raw), dtype="float32")
                if (
                    rate != PLAN["source_rate"]
                    or x.ndim != 1
                    or not np.isfinite(x).all()
                    or not len(x)
                ):
                    raise ValueError("Not a mono phone call at 8 kHz")
                meta.append(
                    item
                    | {
                        "length": len(x) / rate,
                        "rms": float(np.sqrt(np.mean(x.astype(float) ** 2))),
                    }
                )
                y = soxr.resample(x, rate, PLAN["sample_rate"])
                y = np.pad(y, (0, -len(y) % 1280))
                parts.append(extract_causal_frames(y)[0].astype(np.float16))
            path = ROOT / f"call_{start:04d}.npz"
            sizes = np.array([len(x) // 4 for x in parts], dtype=np.int32)
            np.savez(path, x=np.concatenate(parts), ticks=sizes)
            shards.append(
                {
                    "name": path.name,
                    "sha": digest(path),
                    "clips": len(parts),
                    "ticks": int(sizes.sum()),
                }
            )
    index = {
        "plan": digest(DESIGN),
        "source": digest(Path(__file__)),
        "shards": shards,
        "meta": meta,
    }
    INDEX.write_text(json.dumps(index, allow_nan=False) + "\n")
    print(len(meta), sum(r["length"] for r in meta), len(shards), digest(INDEX))


def features():
    index = json.loads(INDEX.read_bytes())
    if (
        index["plan"] != digest(DESIGN)
        or index["source"] != digest(Path(__file__))
        or len(index["meta"]) != PLAN["clips"]
        or sum(s["clips"] for s in index["shards"]) != PLAN["clips"]
    ):
        raise ValueError("Changed acoustic inputs")
    return index


def sources():
    if (
        digest(transfer.selection.RESULT) != PLAN["selection"]
        or digest(transfer.held.LOCK) != PLAN["initial"]
        or json.loads(transfer.selection.RESULT.read_bytes())["selected"]
        != PLAN["primary"][0]
    ):
        raise ValueError("Changed model selection")
    files = transfer.common_sources()
    return files, {k: digest(v) for k, v in files.items()}


def predict(model, arm, hashes):
    from scripts.v6_attribute_gpu import predict as score

    index = features()
    forecast = []
    for part in index["shards"]:
        forecast.append(score(model, ROOT / part["name"], part, PLAN["batch"], "cpu"))
    values = np.concatenate(forecast)
    if values.shape != (len(index["meta"]), 3) or not np.isfinite(values).all():
        raise ValueError("Incomplete phone predictions")
    dest = ROOT / f"{arm}.npz"
    np.savez(
        dest,
        pred=values,
        inputs=json.dumps(hashes, sort_keys=True),
        index=digest(INDEX),
    )
    print(arm, len(values), digest(dest), flush=True)


def run(arm):
    from scripts.v6_attribute_gpu import load

    if arm not in ARMS:
        raise ValueError("Unknown transfer")
    files, hashes = sources()
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        for k, path in files.items():
            if "/" not in k:
                (root / k).symlink_to(path.resolve())
        trial = json.loads((root / "nv_paths.json").read_bytes())
        growth = json.loads((root / "nv_growth.json").read_bytes())
        model = load(root, arm, trial, growth).eval()
        predict(model, arm, hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["prepare", *ARMS])
    args = parser.parse_args()
    if args.step == "prepare":
        prepare()
    else:
        run(args.step)
