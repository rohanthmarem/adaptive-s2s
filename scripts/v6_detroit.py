import argparse
import csv
import io
import json
import math
import re
import tarfile
import tempfile
from bisect import bisect_right
from itertools import accumulate
from pathlib import Path

import numpy as np

from scripts.v6_cache import digest

ROOT = Path("out/encoder_v6/detroit")
PLAN = Path("experiments/encoder_v6/detroit_plan.json")
SPEC = json.loads(PLAN.read_bytes())
DATA = SPEC["corpus"]
TIMING = SPEC["segmentation"]
LAG = TIMING["latency_ticks"]
TICK = TIMING["tick_seconds"]


def require_inputs():
    for key, value in SPEC["inputs"].items():
        if digest(Path(key)) != value:
            raise ValueError(f"Unexpected evaluation dependency {key}")


def pretraining():
    index = Path(DATA["seen"])
    if digest(index) != DATA["seen_sha"]:
        raise ValueError("Changed CORAAL pretraining manifest")
    return {
        Path(item["path"]).stem: item["sha256"]
        for arc in json.loads(index.read_bytes())["archives"]
        for item in arc["items"]
    }


def unseen(keys, training, expected):
    heard = {key.rsplit("_", 1)[0] for key in training}
    selected = sorted(k for k in keys if k.rsplit("_", 1)[0] not in heard)
    ids = {k.rsplit("_", 1)[0] for k in selected}
    if len(selected) != expected or len(ids) != expected:
        raise ValueError("Expected one interview per unseen participant")
    return selected


def transcripts():
    path = ROOT / "text.tar.gz"
    if digest(path) != DATA["text_sha"]:
        raise ValueError("Wrong transcript archive")
    data = {}
    with tarfile.open(path) as archive:
        for member in archive:
            name = Path(member.name)
            if not name.name.startswith("DTA_") or name.suffix != ".txt":
                continue
            if not member.isfile() or name.stem in data:
                raise ValueError("Expected distinct text files")
            with io.TextIOWrapper(archive.extractfile(member), "utf-8-sig") as text:
                source = csv.DictReader(text, delimiter="\t")
                if source.fieldnames != ["Line", "Spkr", "StTime", "Content", "EnTime"]:
                    raise ValueError("Unexpected transcript fields")
                data[name.stem] = list(source)
    names = unseen(data, pretraining(), DATA["count"])
    return {key: data[key] for key in names}


def targets(text):
    if not text or any(c in text for c in "[]()/"):
        return None
    laughter = bool(re.search(r"<laugh\s*>", text, re.IGNORECASE))
    words = re.sub(r"<[^>]*>", " ", text)
    if not (laughter or re.search(r"[a-z]", words, re.IGNORECASE)):
        return None
    filled = bool(re.search(r"(?<![\w-])(?:uh|um)(?![\w-])", words, re.IGNORECASE))
    return int(filled), int(laughter)


def parse(row):
    a, b = float(row["StTime"]), float(row["EnTime"])
    if not 0 <= a <= b or not math.isfinite(b) or not row["Spkr"]:
        raise ValueError("Invalid transcript interval")
    return a, b, row["Spkr"], row["Content"]


def spans(rows, speaker, ticks):
    lines = [parse(r) for r in rows]
    others = sorted(
        (a, b)
        for a, b, who, text in lines
        if who != speaker and b > a and not text.strip().lower().startswith("(pause")
    )
    starts = [a for a, _ in others]
    ends = list(accumulate((b for _, b in others), max))
    result = []
    for a, b, who, text in lines:
        if who != speaker or (label := targets(text)) is None:
            continue
        left = math.ceil(a / TICK - 1e-7)
        right = math.floor(b / TICK + 1e-7)
        if not TIMING["min_ticks"] <= right - left <= TIMING["max_ticks"]:
            continue
        if right + LAG > ticks:
            continue
        count = bisect_right(starts, (right + LAG) * TICK - 1e-8)
        if count and ends[count - 1] > a:
            continue
        result.append((left, right, *label))
    return result


def matched(ticks, target, value, tolerance):
    if (
        ticks.shape != target.shape
        or ticks.shape != value.shape
        or ticks.ndim != 1
        or not np.isin(target, [0, 1]).all()
        or not np.isfinite(value).all()
        or tolerance < 0
    ):
        raise ValueError("Invalid comparison")
    positive = target == 1
    n = twice = 0
    for length in np.unique(ticks[positive]):
        pos = value[positive & (ticks == length)]
        neg = np.sort(value[(~positive) & (np.abs(ticks - length) <= tolerance)])
        n += len(pos) * len(neg)
        twice += int(neg.searchsorted(pos).sum() + neg.searchsorted(pos, "right").sum())
    return n, twice / (2 * n) if n else None


def prepare_audio():
    from scripts.v6_interviews import convert

    records = {}
    known = set(pretraining().values())
    for name, sha in DATA["archives"].items():
        source = ROOT / name
        if digest(source) != sha:
            raise ValueError(f"Unverified source {source}")
        with tempfile.TemporaryDirectory(dir=ROOT) as work:
            for item in convert(source, Path(work)):
                key = Path(item["path"]).stem
                if key in records or item["sha256"] in known:
                    raise ValueError("Duplicate interview audio")
                output = ROOT / item["path"]
                if output.exists() and digest(output) != item["sha256"]:
                    raise ValueError("Changed interview conversion")
                (Path(work) / item["path"]).replace(output)
                records[key] = item
                known.add(item["sha256"])
        print(name, len(records), flush=True)
    if set(records) != set(transcripts()):
        raise ValueError("Interview and transcript populations differ")
    manifest = ROOT / "audio.json"
    text = json.dumps(records, sort_keys=True) + "\n"
    if manifest.exists() and manifest.read_text() != text:
        raise ValueError("Changed local conversions")
    manifest.write_text(text)


def recordings():
    inputs = json.loads((ROOT / "audio.json").read_bytes())
    for name, item in sorted(inputs.items()):
        if (
            item["path"] != f"{name}.flac"
            or digest(ROOT / item["path"]) != item["sha256"]
        ):
            raise ValueError("Changed audio")
    if sorted(inputs) != unseen(inputs, pretraining(), DATA["count"]):
        raise ValueError("Unexpected participant overlap")
    return inputs


def panel():
    interviews = recordings()
    texts = transcripts()
    if texts.keys() != interviews.keys():
        raise ValueError("Changed participant set")
    return {
        k: np.asarray(
            spans(v, k.rsplit("_", 1)[0], interviews[k]["samples"] // 1280), int
        )
        for k, v in texts.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "count"])
    args = parser.parse_args()
    require_inputs()
    if args.action == "prepare":
        prepare_audio()
    else:
        group = list(panel().values())
        print(len(group), sum(map(len, group)), np.vstack(group)[:, 2:].sum(axis=0))
