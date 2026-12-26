from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
from policy_ami import CHECKPOINT, DEST, observation

DATA = Path("data/conversation/icsi")
ARCHIVE_SHA256 = "e4ab79a8b638bdd29121d744c452c680fe23791e406ffe5125e2f5b118923439"
ID = "{http://nite.sourceforge.net/}id"
TAGS = ("s^aa", "s^am", "s^aap", "s^arp")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def words_in(act, words, positions):
    chosen = []
    for child in act:
        refs = re.findall(r"id\(([^)]+)\)", child.attrib["href"])
        chosen.extend(words[positions[refs[0]] : positions[refs[-1]] + 1])
    return [w for w in chosen if w.tag == "w" and w.get("c") == "W" and w.text]


def adjacency_links(value, side):
    return re.findall(rf"(?:^|\.)(\d+){side}(?:-\d+)?\+*(?=\.|$)", value)


def source_before(parts, speaker, start):
    parts = [item for item in parts if start - 30.0 <= item[1] <= start]
    if not parts or len({owner for _, _, owner, _ in parts}) != 1:
        return ""
    if any(owner == speaker for _, _, owner, _ in parts):
        return ""
    return " ".join(text for _, _, _, text in sorted(parts))


def meeting_rows(archive, meeting, names):
    sources = defaultdict(list)
    observations = []
    for name in sorted(names):
        prefix = Path(name).name.removesuffix(".dialogue-acts.xml")
        words = list(ElementTree.fromstring(archive.read(f"ICSIplus/Words/{prefix}.words.xml")))
        positions = {w.attrib[ID]: i for i, w in enumerate(words)}
        for act in ElementTree.fromstring(archive.read(name)):
            links = act.get("adjacency", "")
            before = adjacency_links(links, "a")
            tag = act.get("type")
            if not before and tag not in TAGS:
                continue
            if not (act.get("starttime") and act.get("endtime")):
                continue
            start, end = float(act.get("starttime")), float(act.get("endtime"))
            speaker = act.get("participant")
            items = words_in(act, words, positions)
            text = " ".join(" ".join(w.text for w in items).split())
            if not text or not speaker or end <= start:
                continue
            for key in before:
                sources[key].append((start, end, speaker, text))
            if tag not in TAGS:
                continue
            timed = [
                (w.text, float(w.get("starttime")), float(w.get("endtime")))
                for w in items
                if w.get("starttime") and w.get("endtime")
            ]
            if len(timed) != len(items) or any(a >= b for _, a, b in timed):
                timed = []
            row = {
                "key": act.attrib[ID],
                "meeting": meeting,
                "speaker": speaker,
                "annotation": tag,
                "target": int(tag != "s^aa"),
                "text": text,
            }
            observations.append((row, timed, start, adjacency_links(links, "b")))
    for row, timed, start, links in observations:
        row["source"] = source_before(sources[links[0]], row["speaker"], start) if len(links) == 1 else ""
        yield row, timed


def causal_frames(path):
    import soundfile as sf

    from adaptive_s2s.causal_prosody import HOP, RATE, extract_causal_frames

    state = None
    chunks = []
    with sf.SoundFile(path) as stream:
        if stream.samplerate != RATE or stream.channels != 1:
            raise ValueError(f"Unexpected audio format {path}")
        for audio in stream.blocks(1000 * HOP, dtype="float32"):
            frames, _, state = extract_causal_frames(audio, state)
            chunks.append(frames.astype(np.float16))
    return np.concatenate(chunks)


def interference(events, speaker):
    others = sorted((a, b) for a, b, _, s, _ in events if s != speaker and b > a)
    if not others:
        return lambda a, b: False
    start, stop = np.array(others).T
    ends = np.maximum.accumulate(stop)

    def overlap(a, b):
        j = np.searchsorted(start, b, side="left")
        return bool(j and ends[j - 1] > a)

    return overlap


def recording_rows(directory, meeting, rows, model, q):
    from adaptive_s2s.causal_prosody import FRAME_S, format_cue_suffix

    frames = causal_frames(directory / "audio" / f"{meeting}.interaction.wav")
    events = [json.loads(l) for l in (directory / f"{meeting}.jsonl").read_text().splitlines()]
    overlap = {s: interference(events, s) for s in {r["speaker"] for r, _ in rows}}
    for row, words in rows:
        if not words:
            continue
        a, b = words[0][1], words[-1][2]
        if a < 0 or b <= a or b > len(frames) * FRAME_S + 0.1:
            raise ValueError("Invalid ICSI alignment")
        span = observation(frames, words, model, q)
        yield row | {
            "overlap": overlap[row["speaker"]](a, b),
            "cue": format_cue_suffix(row["text"], [span]),
            "span": asdict(span),
        }


def read_icsi(data, inputs, name):
    path = data / f"icsi_{name}.jsonl"
    if digest(path) != inputs[name]["sha256"]:
        raise ValueError("Unexpected ICSI observations")
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    if len(rows) != inputs[name]["n"] or len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Invalid ICSI observation count")
    for r in rows:
        if r["annotation"] not in TAGS or int(r["annotation"] != "s^aa") != r["target"]:
            raise ValueError("Invalid ICSI label")
    return rows


def main():
    import torch

    from adaptive_s2s.causal_prosody import load_causal_student

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=DEST)
    args = parser.parse_args()
    archive_path = args.data / "ICSI_plus_NXT.zip"
    if digest(archive_path) != ARCHIVE_SHA256:
        raise ValueError("Unexpected ICSI archive")
    manifest = json.loads((args.data / "manifest.json").read_text())
    checked = json.loads(Path("scripts/icsi_headsets.json").read_text())
    if {r["meeting"] for r in manifest if r["split"] == "test"} != set(checked):
        raise ValueError("Expected the local eight ICSI test recordings")
    torch.set_num_threads(1)
    model, q, fingerprint = load_causal_student(CHECKPOINT)
    if (
        fingerprint
        != json.loads(Path("experiments/ranking/v5_ranking_metrics.json").read_text())["checkpoint_sha256"]
    ):
        raise ValueError("Expected frozen v5 model")
    args.out.mkdir(parents=True, exist_ok=True)
    text, audio = [], []
    with ZipFile(archive_path) as archive:
        by_meeting = defaultdict(list)
        for name in archive.namelist():
            if name.startswith("ICSIplus/DialogueActs/") and name.endswith(".dialogue-acts.xml"):
                by_meeting[Path(name).name.split(".")[0]].append(name)
        for meeting, names in sorted(by_meeting.items()):
            rows = list(meeting_rows(archive, meeting, names))
            text.extend(row for row, _ in rows)
            if meeting in checked:
                path = args.data / "audio" / f"{meeting}.interaction.wav"
                if digest(path) != checked[meeting]:
                    raise ValueError(f"Wrong recording {meeting}")
                clips = list(recording_rows(args.data, meeting, rows, model, q))
                audio.extend(clips)
                print(meeting, len(rows), len(clips), sum(not r["overlap"] for r in clips), flush=True)
    if {r["meeting"] for r in audio} != set(checked):
        raise ValueError("Missing ICSI test recording")
    meta = {"archive": ARCHIVE_SHA256, "checkpoint": fingerprint, "recordings": checked}
    for name, rows in (("text", text), ("audio", audio)):
        if not rows or len({r["key"] for r in rows}) != len(rows):
            raise ValueError("Missing or duplicated ICSI examples")
        path = args.out / f"icsi_{name}.jsonl"
        path.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
        meta[name] = {"sha256": digest(path), "n": len(rows)}
        print(name, len(rows), Counter(r["annotation"] for r in rows), flush=True)
    (args.out / "icsi_inputs.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
