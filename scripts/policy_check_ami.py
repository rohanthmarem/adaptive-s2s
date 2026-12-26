from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from itertools import pairwise
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
from benchmark_policy_check import eligible
from benchmark_policy_check_transfer import MANIFEST, sentences
from policy_check_data import components, digest, frame_range
from policy_check_hidden import CACHE
from policy_icsi import ID, interference
from v6_conversations import BASE, identities, inventory

from inkling_duplex.policy_check import contour
from inkling_duplex.policy_planner import tokens

SCENARIO = "1549b88fbd7beeee0823697076b3a92aaa1f2bb9d10697569847ba3b0e6258c1"
SPLITS = ("scene_train", "scene_validation", "scene_test", "natural", "scene_function")


def frame_path(split):
    return (BASE if split == "natural" else BASE / "ami_scenario") / "causal"


def distinct_teams(training, excluded):
    people = set().union(*(identities(r) for r in excluded))
    blocked = {r["team"] for r in training if identities(r) & people}
    return [r for r in training if r["team"] not in blocked]


def entries(split):
    if split not in SPLITS:
        raise ValueError("Unknown meeting partition")
    for path, expected in ((BASE, MANIFEST), (BASE / "ami_scenario", SCENARIO)):
        if digest(path / "manifest.json") != expected:
            raise ValueError("AMI membership changed")
    natural = [r | {"source": "ami"} for r in json.loads((BASE / "manifest.json").read_text())]
    if split == "natural":
        groups = components([m | {"speakers": set(m["speakers"].values())} for m in natural])
        return [m | {"team": groups[m["meeting"]]} for m in natural]
    scenes = json.loads((BASE / "ami_scenario/manifest.json").read_text())
    unseen = [r | {"source": "ami_scenario"} for r in scenes if r["split"] != "train"]
    if split == "scene_train":
        training = [m for m in inventory()[0] if m["source"] == "ami_scenario"]
        return distinct_teams(training, natural + unseen)
    if split == "scene_function":
        return unseen
    return [r for r in unseen if r["split"] == split.removeprefix("scene_")]


def read_channel(nodes, speaker, fixes, counts):
    events, units, utterance = [], [], []
    valid = True
    for el in nodes:
        word = el.tag == "w"
        if word and el.get("punc") == "true":
            if el.text in (".", "?"):
                if valid:
                    units.extend(sentences([*utterance, el], fixes))
                else:
                    counts["invalid_sentences"] += 1
                utterance, valid = [], True
            continue
        if not word and not (el.tag == "vocalsound" and el.get("type") == "laugh"):
            continue
        start = float(el.get("starttime", "nan"))
        end = fixes.get(el.get(ID), float(el.get("endtime", "nan")))
        if not 0 <= start <= end < float("inf"):
            counts["invalid_times"] += 1
            if word:
                valid = False
            continue
        events.append((start, end, "word" if word else "laugh", speaker, el.text or ""))
        if word:
            utterance.append(el)
    return units, events


def information_acts(nodes, acts, counts):
    positions = {w.get(ID): i for i, w in enumerate(nodes)}
    for act in acts:
        labels = [e.get("href") for e in act if e.get("role") == "da-aspect"]
        children = [e.get("href") for e in act if e.tag.endswith("child")]
        if len(labels) != 1 or len(children) != 1:
            continue
        match = re.fullmatch(r"da-types.xml#id\(ami_da_([45])\)", labels[0])
        if not match:
            continue
        refs = re.findall(r"id\(([^)]+)\)", children[0])
        if not refs or not all(r in positions for r in refs):
            raise ValueError("Unaligned AMI dialogue act")
        items = nodes[positions[refs[0]] : positions[refs[-1]] + 1]
        words = [w for w in items if w.tag == "w" and w.get("punc") != "true"]
        times = [(float(w.get("starttime", "nan")), float(w.get("endtime", "nan"))) for w in words]
        if not times or any(not 0 <= a <= b < float("inf") for a, b in times):
            counts["invalid_acts"] += 1
            continue
        start, end = times[0][0], times[-1][1]
        if not 0.24 <= end - start <= 5.12 or any(b[0] - a[1] > 0.75 for a, b in pairwise(times)):
            continue
        text = " ".join(tokens(" ".join(w.text or "" for w in words)))
        if text:
            yield act.attrib[ID], start, end, text, int(match[1] == "5")


def meeting_rows(archive, entry, split, counts, fixes):
    name = entry["meeting"]
    people, events = {}, []
    for channel, speaker in entry["speakers"].items():
        nodes = ElementTree.fromstring(archive.read(f"words/{name}.{channel}.words.xml"))
        people[speaker], active = read_channel(nodes, speaker, fixes, counts)
        events.extend(active)
        if split == "scene_function":
            acts = ElementTree.fromstring(archive.read(f"dialogueActs/{name}.{channel}.dialog-act.xml"))
            people[speaker] = list(information_acts(nodes, acts, counts))
    frames = np.load(frame_path(split) / f"{name}.npy", mmap_mode="r")
    if frames.shape != (entry["ticks"] * 4, 42):
        raise ValueError("Incorrect AMI acoustic cache")
    frames = frames[: entry["samples"] // 320]
    for speaker, units in people.items():
        overlap = interference(events, speaker)
        for key, start, end, text, target in units:
            counts["timed_acts" if split == "scene_function" else "timed_sentences"] += 1
            i, j = frame_range(start, end)
            if not 0 <= i < j <= len(frames):
                counts["outside_audio"] += 1
            elif overlap(start, end):
                counts["other_speech"] += 1
            elif not eligible({"text": text}):
                counts["protected"] += 1
            else:
                yield {
                    "key": key,
                    "meeting": name,
                    "team": entry["team"],
                    "split": split,
                    "speaker": f"{name}/{speaker}",
                    "start": i,
                    "end": j,
                    "text": text,
                    "voice": contour(frames[i:j]),
                    "target": target,
                }


def collect(split):
    from prepare_conversation import ANNOTATIONS, DIGEST, WORD_END_FIXES

    if digest(BASE / ANNOTATIONS) != DIGEST:
        raise ValueError("Unexpected manual annotations")
    selection = entries(split)
    counts = Counter()
    path = CACHE / f"{split}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with ZipFile(BASE / ANNOTATIONS) as archive, tmp.open("w") as out:
        for item in selection:
            for row in meeting_rows(archive, item, split, counts, WORD_END_FIXES):
                out.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
                counts["eligible"] += 1
    tmp.replace(path)
    records = sorted(e["meeting"] for e in selection)
    meta = {"meetings": records, "counts": dict(counts), "sha256": digest(path), "nxt_sha256": DIGEST}
    path.with_suffix(".json").write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n")
    print(split, len(selection), counts, meta["sha256"], flush=True)


def observations(split):
    path = CACHE / f"{split}.jsonl"
    metadata = json.loads(path.with_suffix(".json").read_text())
    expected = {m["meeting"]: m["team"] for m in entries(split)}
    if sorted(expected) != metadata["meetings"] or digest(path) != metadata["sha256"]:
        raise ValueError("Changed AMI partition")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if not rows or len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Missing or duplicated AMI utterances")
    for r in rows:
        if r["split"] != split or expected.get(r["meeting"]) != r["team"] or r["target"] not in (0, 1):
            raise ValueError("Mismatched meeting")
    return rows, metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=SPLITS)
    collect(parser.parse_args().split)
