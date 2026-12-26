from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from tarfile import open as open_tar
from urllib.request import urlopen

import numpy as np
from benchmark_policy_check import cluster_effect, eligible, evaluate, shuffle_report
from benchmark_policy_check_pairs import all_pairs
from policy_ami import templates
from policy_check_data import DEST, components, digest, frame_range, read_split
from train_policy_check import ARTIFACT

from inkling_duplex.policy_check import CheckPlanner, contour, question_form
from inkling_duplex.policy_planner import tokens

DATA = Path("data/conversation/coraal")
RESULTS = Path("experiments/policy/check_interviews.json")
MANIFEST = "3376a1712f84f257a82dbab01461b9675f0ad8f775e6fa3a7e894b40ca025e82"
FROZEN = "79f24dd9b7ab7d858a32ed317b1d9530c71c6e044a737c71bb8fa01f54694c47"
ARCHIVES = {
    "atl/2020.05/ATL_textfiles_2020.05.tar.gz": "ee71bb079b3a9999f7a0f4c8652d629de6ba20854b0459e35ed747280aab668f",
    "dcb/2018.10.06/DCB_textfiles_2018.10.06.tar.gz": "77331dd56ed5ab1b3d9ae5a4833cdf5fd8174e8c1752439d817124e787fe22d5",
    "les/2021.07/LES_textfiles_2021.07.tar.gz": "00a421603874cac9506f6047467fab4f694b36462bbd089ece286629e538be03",
    "roc/2020.05/ROC_textfiles_2020.05.tar.gz": "3b05701bc1f65c41047b3050c58ced0a54dae834ae1ec1b15739921b44d66961",
    "vld/2021.07/VLD_textfiles_2021.07.tar.gz": "38918ca4f2858a31cfa69277a4fdc5afcff0cbe8a112c7d30c3a67ec13f7eb09",
}
GUIDE = "https://lingtools.uoregon.edu/coraal/userguide/CORAALUserGuide_current.pdf#page=21"


def read_archives(folder, meetings, fetch=False):
    missing = set(meetings)
    for location, sha in ARCHIVES.items():
        path = folder / Path(location).name
        if fetch and not path.exists():
            folder.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".tmp")
            with urlopen("https://lingtools.uoregon.edu/coraal/" + location, timeout=15) as response:
                temp.write_bytes(response.read(4 << 20))
            if digest(temp) != sha:
                raise ValueError("Unexpected CORAAL archive contents")
            temp.replace(path)
        if digest(path) != sha:
            raise ValueError(f"Wrong transcription archive {path}")
        with open_tar(path) as archive:
            for member in archive:
                file = Path(member.name)
                if file.stem not in missing or file.suffix != ".txt" or not member.isfile():
                    continue
                lines = archive.extractfile(member).read().decode("utf-8-sig").splitlines()
                if lines[0].split("\t") != ["Line", "Spkr", "StTime", "Content", "EnTime"]:
                    raise ValueError("Unexpected CORAAL transcript schema")
                yield file.stem, [line.split("\t") for line in lines[1:]]
                missing.remove(file.stem)
    if missing:
        raise ValueError(f"Missing {len(missing)} recording transcripts")


def role(name, person):
    if person == name.rsplit("_", 1)[0]:
        return "participant"
    if re.fullmatch(r"[A-Z]{3}_int_\d+", person):
        return "interviewer"
    return None


def parse(name, line):
    index, person, start, raw, end = line
    who = role(name, person)
    raw = raw.strip()
    first, last = frame_range(float(start), float(end))
    if not who or not 0.24 <= float(end) - float(start) <= 5.12:
        return None
    if not raw.endswith((".", "?")) or re.search(r"[.?!/<>\[\]()]", raw[:-1]):
        return None
    text = " ".join(tokens(raw))
    if not text:
        return None
    return {
        "key": f"{name}/{index}",
        "meeting": name,
        "speaker": f"{name}/{person}",
        "person": person,
        "role": who,
        "start": first,
        "end": last,
        "text": text,
        "target": int(raw.endswith("?")),
    }


def records(args, manifest, planner):
    rows, groups, counts = [], [], Counter()
    files = {Path(item["path"]).stem: item for a in manifest["archives"] for item in a["items"]}
    for name, lines in read_archives(args.data / "coraal", files, args.fetch):
        item = files[name]
        path = args.coraal / "causal" / f"{name}.npy"
        stamp = path.with_suffix(".sha256").read_text()
        if stamp != item["sha256"] or stamp != digest(args.coraal / item["path"]):
            raise ValueError("Stale audio cache")
        frames = np.load(path, mmap_mode="r")
        if frames.shape != (item["samples"] // 320, 42):
            raise ValueError("Wrong causal frame shape")
        people = {r[1] for r in lines if role(name, r[1])}
        groups.append({"meeting": name, "speakers": people})
        counts["lines"] += len(lines)
        for line in lines:
            row = parse(name, line)
            if not row:
                continue
            counts["single_sentence_period_or_question"] += 1
            if not 0 <= row["start"] < row["end"] <= len(frames):
                counts["unavailable_timing"] += 1
                continue
            if not eligible(row):
                counts["protected"] += 1
                continue
            x = frames[row["start"] : row["end"]]
            text = row["text"]
            if planner.plan(text, x, evidence="weak") != planner.plan(text, mode="text"):
                raise ValueError("Weak evidence changed a transcript-only decision")
            voice = contour(x)
            triggered = planner.score(text) + planner.strength * planner.voice(voice) >= planner.threshold
            if (planner.plan(text, x).action == "answer_check") != triggered:
                raise ValueError("Runtime plan differs from measured decision")
            rows.append(row | {"voice": voice})
        print(name, len(rows), flush=True)
    teams = components(groups)
    if not rows or len({row["key"] for row in rows}) != len(rows):
        raise ValueError("Empty or duplicated observations")
    return [row | {"team": teams[row["meeting"]]} for row in rows], counts


def report(args):
    manifest = args.coraal / "manifest.json"
    if digest(manifest) != MANIFEST or digest(args.model) != FROZEN:
        raise ValueError("Use the predeclared 50.51 hour sample and frozen SBC policy")
    train, inputs = read_split(args.data, "train")
    selection = json.loads(args.model.read_text())["selection"]
    if inputs["sha256"] != selection["train_sha256"]:
        raise ValueError("Different SBC training sample")
    seen = set().union(*(templates(r["text"]) for r in train))
    planner = CheckPlanner.from_file(args.model)
    source = json.loads(manifest.read_text())
    rows, counts = records(args, source, planner)
    result = {
        "policy_sha256": FROZEN,
        "recordings_sha256": MANIFEST,
        "transcript_sha256": ARCHIVES,
        "credit": source["credit"],
        "license": source["license"],
        "question_convention": GUIDE,
        "counts": dict(counts),
        "eligible_weak_differences": 0,
    }
    for name in ("participant", "interviewer", "all"):
        subset = rows if name == "all" else [r | {"team": r["person"]} for r in rows if r["role"] == name]
        ev = evaluate(subset, planner, selection["budget_cutoffs"]["text"])
        novel = np.array(
            [seen.isdisjoint(templates(r["text"])) and not question_form(r["text"]) for r in subset]
        )
        result[name] = {
            "recordings": len({r["meeting"] for r in subset}),
            "speakers": len({r["person"] for r in subset}),
            "eligible": ev.metrics(),
            "paired_effect": cluster_effect(ev),
            "same_speaker_same_words": all_pairs(ev),
            "novel_without_question_opener": ev.subset(novel).metrics(),
            "within_recording_speaker_word_count_shuffle": shuffle_report(ev),
        }
        print(name, result[name]["paired_effect"], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEST)
    parser.add_argument("--coraal", type=Path, default=DATA)
    parser.add_argument("--model", type=Path, default=ARTIFACT)
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    result = report(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, sort_keys=True, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
