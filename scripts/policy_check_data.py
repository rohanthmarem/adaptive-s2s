from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
from collections import defaultdict
from pathlib import Path
from tarfile import open as open_tar
from tempfile import TemporaryFile
from zipfile import ZipFile

import numpy as np

from inkling_duplex.policy_check import contour
from inkling_duplex.policy_planner import tokens

DATA = Path("data/conversation/sbc")
DEST = Path("out/policy/checks")
SPLITS = ("train", "validation", "test", "other")


def components(entries):
    teams = {e["meeting"]: set(e["speakers"]) for e in entries}
    for name in sorted(teams):
        people = teams[name]
        while linked := [p for p in teams.values() if people.intersection(p) and not p <= people]:
            people.update(*linked)
    return {m: min(k for k in teams if teams[k] == people) for m, people in teams.items()}


def other_entries(archive, manifest):
    docs = {}
    with open_tar(archive, "r|gz", bufsize=524288) as files:
        for member in files:
            if member.name.startswith("WAV/"):
                break
            if re.fullmatch(r"docs/Part_\d/(?:speaker|segment)\.tbl", member.name):
                docs[member.name] = files.extractfile(member).read().decode("latin1")
    participants = defaultdict(list)
    for part in range(1, 5):
        prefix = f"docs/Part_{part}"
        if part == 3:
            ordered = iter(
                r.split(",")[:2]
                for r in docs[f"{prefix}/speaker.tbl"].splitlines()
                if re.match(r"^\d{4},", r)
            )
        for line in docs[f"{prefix}/segment.tbl"].splitlines():
            match = re.match(r"\s*sbc(\d+)\s+speaker:\s*(.*)$", line, re.IGNORECASE)
            if not match:
                continue
            name, person = f"SBC{int(match[1]):03}", match[2].strip()
            if part == 3:
                code, display = next(ordered)
                if display.casefold() != person.casefold():
                    raise ValueError(f"Invalid participant list for {name}")
            else:
                code = person.split()[0]
            participants[name].append(code)
    known = {r["meeting"] for r in manifest}
    people = set().union(*(r["speakers"] for r in manifest))
    if any(participants[r["meeting"]] != r["speakers"] for r in manifest):
        raise ValueError("Participant mapping does not match the existing manifest")
    return [
        {"meeting": m, "speakers": ids, "split": "other"}
        for m, ids in sorted(participants.items())
        if m not in known and len(set(ids)) >= 2 and all(p.isdigit() for p in ids) and people.isdisjoint(ids)
    ]


def streaming_frames(wave_file):
    import soundfile as sf
    import soxr

    from adaptive_s2s.causal_prosody import HOP, RATE, extract_causal_frames

    state, carry, parts = None, np.empty(0, np.float32), []
    with sf.SoundFile(wave_file) as source:
        if source.samplerate != 22050:
            raise ValueError("Unexpected original SBC recording rate")
        resampler = soxr.ResampleStream(source.samplerate, RATE, 1, dtype="float32")
        for block in source.blocks(source.samplerate * 15, dtype="float32", always_2d=True):
            mono = block.mean(axis=1)
            wave = resampler.resample_chunk(mono, last=source.tell() == len(source))
            buffer = np.concatenate((carry, wave))
            length = len(buffer) // HOP * HOP
            if length:
                frames, _, state = extract_causal_frames(buffer[:length], state)
                parts.append(frames.astype(np.float16))
            carry = buffer[length:].copy()
    return np.concatenate(parts)


def extract_other(data, out, entries):
    import torch
    from prepare_sbc import units

    torch.set_num_threads(1)
    cache = out / "other"
    cache.mkdir(parents=True, exist_ok=True)
    required = {entry["meeting"] for entry in entries}
    missing = {m for m in required if not (cache / f"{m}.npy").is_file()}
    if missing:
        with open_tar(data / "SBCSAE.tar.gz", "r|gz", bufsize=524288) as files:
            for member in files:
                match = re.fullmatch(r"WAV/(SBC\d{3})\.wav", member.name, re.IGNORECASE)
                if not match or (meeting := match[1].upper()) not in missing:
                    continue
                with TemporaryFile(dir=cache) as raw:
                    shutil.copyfileobj(files.extractfile(member), raw, length=524288)
                    raw.seek(0)
                    frames = streaming_frames(raw)
                if not np.isfinite(frames).all():
                    raise ValueError(f"Nonfinite frames for {meeting}")
                temp = cache / f"{meeting}.tmp.npy"
                np.save(temp, frames)
                temp.replace(cache / f"{meeting}.npy")
                missing.remove(meeting)
                print(meeting, frames.shape, "remaining", len(missing), flush=True)
                if not missing:
                    break
    if missing:
        raise FileNotFoundError(f"Missing SBC audio {sorted(missing)}")
    with ZipFile(data / "SBCorpus.zip") as transcripts:
        for m in sorted(required):
            items = units(transcripts.read(f"TRN/{m}.trn").decode("latin1"))
            (cache / f"{m}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in items))


def frame_range(start, end):
    return math.ceil(start * 50 - 1e-7), math.floor(end * 50 + 1e-7)


def recording(data, out, split, meeting):
    local = out / "other" if split == "other" else data
    path = local / f"{meeting}.jsonl"
    cache = local if split == "other" else data / "causal"
    frames = np.load(cache / f"{meeting}.npy", mmap_mode="r")
    return frames, [json.loads(line) for line in path.read_text().splitlines()]


def collect(data, out, split):
    if split not in SPLITS:
        raise ValueError(f"Unrecognized split {split}")
    manifest = json.loads((data / "manifest.json").read_text())
    if split == "other":
        entries = other_entries(data / "SBCSAE.tar.gz", manifest)
        extract_other(data, out, entries)
    else:
        entries = [m for m in manifest if m["split"] == split]
    rest = set().union(*(e["speakers"] for e in manifest if e["split"] != split))
    if not entries or any(not rest.isdisjoint(entry["speakers"]) for entry in entries):
        raise ValueError("Missing or overlapping speaker split")
    teams = components(entries)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{split}.jsonl"
    temp = path.with_suffix(".tmp")
    n = 0
    with temp.open("w") as target:
        for entry in entries:
            meeting = entry["meeting"]
            frames, records = recording(data, out, split, meeting)
            for index, record in enumerate(records):
                words = tokens(record["text"])
                start, end = frame_range(record["start"], record["end"])
                if record["speaker"] is None or not words or not 0 <= start < end <= len(frames):
                    continue
                row = {
                    "key": f"{meeting}/{index}",
                    "split": split,
                    "meeting": meeting,
                    "team": teams[meeting],
                    "speaker": f"{meeting}/{record['speaker']}",
                    "start": start,
                    "end": end,
                    "text": " ".join(words),
                    "voice": contour(frames[start:end]),
                    "target": int(record["labels"][-1]),
                }
                target.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
                n += 1
    temp.replace(path)
    metadata = {"entries": entries, "n": n, "sha256": digest(path)}
    (out / f"{split}_inputs.json").write_text(json.dumps(metadata, sort_keys=True, indent=2) + "\n")
    print(split, n, len(entries), "recordings", len(set(teams.values())), "groups", metadata["sha256"])


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_split(out, split):
    path = out / f"{split}.jsonl"
    meta = json.loads((out / f"{split}_inputs.json").read_text())
    if digest(path) != meta["sha256"]:
        raise ValueError(f"Modified {split} observations")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    groups = components(meta["entries"])
    if not rows or len(rows) != meta["n"] or len({r["key"] for r in rows}) != len(rows):
        raise ValueError(f"Invalid sample count in {split}")
    if any(
        r["split"] != split or groups[r["meeting"]] != r["team"] or r["target"] not in (0, 1) for r in rows
    ):
        raise ValueError(f"Invalid {split} row")
    return rows, meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=DEST)
    parser.add_argument("--split", choices=SPLITS, required=True)
    args = parser.parse_args()
    collect(args.data, args.out, args.split)


if __name__ == "__main__":
    main()
