from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
from benchmark_policy_check import cluster_effect, eligible, evaluate, shuffle_report
from policy_ami import templates
from policy_check_data import DEST, components, digest, frame_range, read_split
from policy_icsi import ARCHIVE_SHA256, DATA, ID, causal_frames, interference, words_in
from train_policy_check import ARTIFACT

from inkling_duplex.policy_check import CheckPlanner, contour
from inkling_duplex.policy_planner import tokens

RESULTS = Path("experiments/policy/check_mrda.json")


def intent(tag):
    if tag == "s":
        return "statement"
    if "." in tag or "|" in tag:
        return None
    base, *modifiers = tag.split("^")
    if base not in ("qy", "qw", "qo", "qr"):
        return None
    return "declarative" if "d" in modifiers else "question"


def utterances(archive, meeting):
    for name in sorted(archive.namelist()):
        if not name.startswith(f"ICSIplus/DialogueActs/{meeting}.") or not name.endswith(
            ".dialogue-acts.xml"
        ):
            continue
        prefix = Path(name).name.removesuffix(".dialogue-acts.xml")
        words = list(ElementTree.fromstring(archive.read(f"ICSIplus/Words/{prefix}.words.xml")))
        positions = {w.attrib[ID]: i for i, w in enumerate(words)}
        for act in ElementTree.fromstring(archive.read(name)):
            label = intent(act.get("type", ""))
            if not label or not (speaker := act.get("participant")):
                continue
            items = words_in(act, words, positions)
            if not items or not all(w.get("starttime") and w.get("endtime") for w in items):
                continue
            a, b = float(items[0].get("starttime")), float(items[-1].get("endtime"))
            if a < 0 or not 0.24 <= b - a <= 5.12:
                continue
            clean = [x for x in tokens(" ".join(w.text for w in items)) if x not in ("um", "uh")]
            if clean:
                yield (
                    {
                        "key": act.attrib[ID],
                        "speaker": speaker,
                        "meeting": meeting,
                        "target": int(label != "statement"),
                        "intent": label,
                        "text": " ".join(clean),
                    },
                    a,
                    b,
                )


def record(data, archive, meeting, team):
    frames = causal_frames(data / "audio" / f"{meeting}.interaction.wav")
    events = [json.loads(line) for line in (data / f"{meeting}.jsonl").read_text().splitlines()]
    others = {s: interference(events, s) for s in {event[3] for event in events}}
    for row, start, end in utterances(archive, meeting):
        i, j = frame_range(start, end)
        if i < 0 or j > len(frames) or row["speaker"] not in others:
            raise ValueError(f"Invalid ICSI alignment {row['key']}")
        overlap = others[row["speaker"]](start, end)
        yield row | {
            "team": team,
            "speaker": f"{meeting}/{row['speaker']}",
            "overlap": overlap,
            "voice": {} if overlap else contour(frames[i:j]),
        }


def observations(data):
    import torch

    torch.set_num_threads(1)
    archive_path = data / "ICSI_plus_NXT.zip"
    if digest(archive_path) != ARCHIVE_SHA256:
        raise ValueError("Unexpected ICSI archive")
    manifest = json.loads((data / "manifest.json").read_text())
    entries = [entry for entry in manifest if entry["split"] == "test"]
    teams = components(entries)
    checked = json.loads(Path("scripts/icsi_headsets.json").read_text())
    if set(teams) != set(checked):
        raise ValueError("Unexpected ICSI recording list")
    rows = []
    with ZipFile(archive_path) as archive:
        for meeting, team in sorted(teams.items()):
            path = data / "audio" / f"{meeting}.interaction.wav"
            if digest(path) != checked[meeting]:
                raise ValueError(f"Unexpected ICSI recording {meeting}")
            rows.extend(record(data, archive, meeting, team))
            print(meeting, len(rows), flush=True)
    if not rows or len({row["key"] for row in rows}) != len(rows):
        raise ValueError("Duplicate or missing ICSI dialogue acts")
    return rows


def transfer(rows, out, artifact):
    planner = CheckPlanner.from_file(artifact)
    selection = json.loads(artifact.read_text())["selection"]
    train, fitting = read_split(out, "train")
    if selection["train_sha256"] != fitting["sha256"]:
        raise ValueError("Unexpected SBC train inputs")
    seen = set().union(*(templates(r["text"]) for r in train))
    active = [r for r in rows if eligible(r)]
    ev = evaluate(active, planner, selection["budget_cutoffs"]["text"])
    clear = np.array([not r["overlap"] for r in active])
    novel = np.array([seen.isdisjoint(templates(r["text"])) for r in active])
    declarative = np.array([r["intent"] != "question" for r in active])
    clean = ev.subset(clear)
    return {
        "model_sha256": digest(artifact),
        "annotation_sha256": ARCHIVE_SHA256,
        "meetings": len({r["meeting"] for r in rows}),
        "all_intents": dict(Counter(r["intent"] for r in rows)),
        "eligible": ev.metrics(),
        "nonoverlap": clean.metrics(),
        "nonoverlap_novel": ev.subset(clear & novel).metrics(),
        "nonoverlap_declarative_vs_plain_statements": ev.subset(clear & declarative).metrics(),
        "nonoverlap_same_speaker_same_word_count": shuffle_report(clean),
        "nonoverlap_paired": cluster_effect(clean),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--icsi", type=Path, default=DATA)
    parser.add_argument("--data", type=Path, default=DEST)
    parser.add_argument("--model", type=Path, default=ARTIFACT)
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    result = transfer(observations(args.icsi), args.data, args.model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, sort_keys=True, allow_nan=False, indent=2) + "\n")
    print(json.dumps(result["nonoverlap"], indent=2))


if __name__ == "__main__":
    main()
