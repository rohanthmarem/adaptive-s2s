import csv
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from scripts.v6_cache import digest

PLAN = Path("experiments/encoder_v6/multilingual_plan.json")
SPEC = json.loads(PLAN.read_bytes())
ROOT = Path("out/encoder_v6/external_ser")
LABELS = SPEC["class_order"]


def urdu(path):
    p = Path(path)
    match = re.fullmatch(r"(S[FM]\d+)_F\d+_([AHNS])\d+\.wav", p.name)
    categories = ["Angry", "Happy", "Neutral", "Sad"]
    if not match or p.parent.name not in categories:
        raise ValueError("Unknown Urdu utterance")
    label = categories.index(p.parent.name)
    if categories[label][0] != match[2]:
        raise ValueError("Filename and folder disagree")
    return match[1], label


def emodb(z):
    def field(name, key):
        rows = list(
            csv.DictReader(
                io.StringIO(z.read("emodb/db." + name + ".csv").decode("utf-8-sig"))
            )
        )
        result = {row["file"]: row[key] for row in rows}
        if len(result) != len(rows):
            raise ValueError("Repeated EmoDB identifier")
        return result

    speakers = field("files", "speaker")
    labels = field("emotion", "emotion")
    if speakers.keys() != labels.keys():
        raise ValueError("Missing EmoDB metadata")
    return {"emodb/" + p: (speakers[p], LABELS.index(labels[p])) for p in speakers}


def identity(records):
    return hashlib.sha256(
        json.dumps(records, separators=(",", ":")).encode()
    ).hexdigest()


def read(name):
    path = ROOT / (name + ".zip")
    spec = SPEC["archives"][name]
    if digest(path) != spec["sha256"]:
        raise ValueError(f"Unrecognized {name} archive")
    with ZipFile(path) as z:
        paths = sorted(f for f in z.namelist() if f.lower().endswith(".wav"))
        labels = emodb(z) if name == "emodb" else {p: urdu(p) for p in paths}
    if (
        len(paths) != spec["n"]
        or set(paths) != labels.keys()
        or len(labels) != len(paths)
    ):
        raise ValueError("Missing or duplicate audio")
    records = [(p, *labels[p]) for p in paths]
    counts = Counter(y for p, s, y in records)
    speakers = defaultdict(set)
    for p, s, y in records:
        speakers[s].add(y)
    if len(speakers) != spec["speakers"] or counts != dict(
        enumerate(spec["per_class"])
    ):
        raise ValueError("Speaker or class totals changed")
    return records


def folds(groups, seed, stage):
    groups = np.asarray(groups)
    if stage not in ("clip", "speaker"):
        raise ValueError("Unknown split")
    keys = np.unique(groups) if stage == "speaker" else len(groups)
    chunks = np.array_split(
        np.random.default_rng(seed).permutation(keys), SPEC["folds"]["n"]
    )
    if stage == "speaker":
        chunks = [np.flatnonzero(np.isin(groups, c)) for c in chunks]
    if not all(len(c) for c in chunks):
        raise ValueError("Insufficient groups")
    for i, held in enumerate(chunks):
        rotated = chunks[i + 1 :] + chunks[:i]
        yield np.concatenate(rotated[1:]), rotated[0], held


def audit(name):
    records = read(name)
    speakers = np.array([s for _, s, y in records])
    y = np.array([y for _, s, y in records])
    counts = Counter(speakers)
    exclusive = [s for s in counts if len(np.unique(y[speakers == s])) == 1]
    if len(exclusive) != SPEC["archives"][name].get("single_emotion_speakers", 0):
        raise ValueError("Unexpected label support")
    report = {
        "order": identity(records),
        "clips": len(y),
        "speakers": len(counts),
        "largest_group": max(counts.values()),
        "per_class": np.bincount(y).tolist(),
        "single_emotion_speakers": len(exclusive),
        "single_emotion_clips": sum(counts[s] for s in exclusive),
    }
    for stage in ("speaker", "clip"):
        summary = []
        for seed in SPEC["folds"]["seeds"]:
            overlap = mode = known = unseen = 0
            for train, valid, held in folds(speakers, seed, stage):
                by_speaker = {}
                for s in np.unique(speakers[train]):
                    by_speaker[s] = np.bincount(y[train][speakers[train] == s]).argmax()
                prior = np.bincount(y[train], minlength=len(report["per_class"]))
                overlap += sum(s in by_speaker for s in speakers[held])
                mode += int(np.sum(y[held] == prior.argmax()))
                known += sum(
                    int(y[i] == by_speaker.get(speakers[i], prior.argmax()))
                    for i in held
                )
                unseen += int(np.sum(prior[y[held]] == 0))
                if stage == "speaker" and (
                    overlap or set(speakers[valid]).intersection(by_speaker)
                ):
                    raise ValueError("Speaker crossed partition")
            summary.append(
                {
                    "seed": seed,
                    "shared": overlap,
                    "absent_class": unseen,
                    "train_mode": mode / len(y),
                    "train_speaker_mode": known / len(y),
                }
            )
        report[stage] = summary
    return report


if __name__ == "__main__":
    print(json.dumps({name: audit(name) for name in SPEC["archives"]}, indent=2))
