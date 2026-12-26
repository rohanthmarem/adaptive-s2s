import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
from prepare_conversation import ANNOTATIONS, BASE, DIGEST
from v6_spans import checked_entries

PROTOCOL = Path("experiments/encoder_v6/boundary_protocol.json")
CONFIG = json.loads(PROTOCOL.read_text())
WORK = Path("out/encoder_v6/boundaries")
TIMING = CONFIG["timing"]
TICKS = TIMING["history_ticks"]
STEP = TIMING["tick_ms"] / 1000


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def intervals(archive, meeting, skipped):
    result = []
    for letter, speaker in meeting["speakers"].items():
        path = f"words/{meeting['meeting']}.{letter}.words.xml"
        previous = 0
        missing = False
        for item in ElementTree.fromstring(archive.read(path)):
            if item.tag not in ("w", "vocalsound") or item.get("punc") == "true":
                continue
            start = float(item.get("starttime", "nan"))
            end = float(item.get("endtime", "nan"))
            if not (0 <= start < end < math.inf):
                missing = True
                skipped["invalid_intervals"] += 1
                continue
            if missing:
                result.append((max(0, previous - 0.08), max(start, previous) + 0.08, "unknown", speaker, ""))
                missing = False
            previous = end
            text = (item.text or "").lower().strip()
            kind = "word" if item.tag == "w" and re.fullmatch("[a-z]+(?:['-][a-z]+)*", text) else "vocal"
            result.append((start, end, kind, speaker, text))
        if missing:
            result.append((previous, meeting["ticks"] * STEP, "unknown", speaker, ""))
    return sorted(result)


def single_speaker(events, index):
    first, _, _, speaker, _ = events[index]
    for j in range(index + 1, len(events)):
        start, _, kind, who, _ = events[j]
        if start >= first + TIMING["next_speaker_only_seconds"]:
            break
        if who != speaker or kind == "unknown":
            return False
    return True


def cuts(events, total_ticks):
    active_until = {}
    low, high = TIMING["eligible_gap_seconds"]
    minimum, maximum = TIMING["word_duration_seconds"]
    for i, (start, end, kind, speaker, text) in enumerate(events[:-1]):
        identity = speaker if kind != "unknown" else None
        active_until[identity] = max(end, active_until.get(identity, 0.0))
        if kind != "word" or not minimum <= end - start <= maximum:
            continue
        if active_until[speaker] > end or any(
            who != speaker and until > min(start, end - TIMING["last_speaker_only_seconds"])
            for who, until in active_until.items()
        ):
            continue
        next_start, _, next_kind, next_speaker, _ = events[i + 1]
        if next_kind != "word" or not low <= next_start - end <= high:
            continue
        if next_start + TIMING["next_speaker_only_seconds"] > total_ticks * STEP:
            continue
        if not single_speaker(events, i + 1):
            continue
        stop = math.ceil((end + 0.2) / STEP - 1e-8)
        if stop > total_ticks or stop * STEP > next_start:
            continue
        prefix = [text]
        for j in range(i - 1, max(i - 6, -1), -1):
            _, prev_end, prev_kind, prev_who, prev_text = events[j]
            if prev_who != speaker or prev_kind != "word" or events[j + 1][0] - prev_end > 1:
                break
            prefix.append(prev_text)
        yield dict(speaker=speaker, word_start=math.floor(start / STEP + 1e-8),
                   word_stop=math.ceil(end / STEP - 1e-8), stop=stop, prefix=prefix[::-1],
                   shift=int(speaker != next_speaker))


def window(frames, row):
    return frames[4 * max(0, row["stop"] - TICKS):4 * row["stop"]]


def masks(rows, lag):
    ends = np.array([r["stop"] for r in rows])
    offsets = np.maximum(0, ends - TICKS)
    a = np.array([r["word_start"] for r in rows]) - offsets + lag
    b = np.array([r["word_stop"] for r in rows]) - offsets + lag
    if (a < 0).any() or (b <= a).any() or (b > ends - offsets).any():
        raise ValueError("Aligned token goes past an observed boundary")
    t = np.arange(TICKS)[None]
    return (t >= a[:, None]) & (t < b[:, None])


def build(split, folder):
    if fingerprint(BASE / ANNOTATIONS) != DIGEST:
        raise ValueError("Unrecognized AMI annotation version")
    folder.mkdir(exist_ok=True, parents=True)
    records = [r for r in checked_entries() if r["source"] == "ami_scenario" and r["split"] == split]
    rows, skipped = [], Counter()
    temp = folder / (split + ".part")
    with ZipFile(BASE / ANNOTATIONS) as archive, temp.open("wb") as dest:
        for record in records:
            name = record["meeting"]
            frames = np.load(Path(record["folder"]) / "causal" / f"{name}.npy", mmap_mode="r")
            events = intervals(archive, record, skipped)
            for row in cuts(events, min(record["ticks"], len(frames) // 4)):
                segment = window(frames, row)
                if not np.isfinite(segment).all():
                    raise ValueError("Invalid frame")
                segment.astype(np.float16).tofile(dest)
                rows.append(row | {"meeting": name, "team": record["team"]})
    masks(rows, 2)
    if not rows:
        raise ValueError(f"No candidate pauses in {split}")
    target = folder / (split + ".f16")
    temp.replace(target)
    info = dict(split=split, frames=fingerprint(target), protocol=fingerprint(PROTOCOL), annotations=DIGEST,
                script=fingerprint(Path(__file__)), records=len(records), skipped=skipped, rows=rows)
    (folder / (split + ".json")).write_text(json.dumps(info, separators=(",", ":")))
    print(split, len(records), len(rows), sum(r["shift"] for r in rows), len({r["speaker"] for r in rows}),
          len({r["team"] for r in rows}), skipped, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=WORK)
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    for split in ("test",) if args.test else ("train", "validation"):
        build(split, args.out)
