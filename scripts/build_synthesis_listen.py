from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from benchmark_synthesis_delivery import OUTPUT_RATE, STUDY, digest, locked_choice, prior_records, rows
from check_synthesis_contour import waveform
from summarize_synthesis_contour import listening_gain
from synthesis_study import PRIOR, PRIOR_MISSES, SEED, panel_pairs, source_profile


def pack(audio):
    if audio.ndim != 1 or len(audio) < 96 or not np.isfinite(audio).all() or np.abs(audio).max() >= 1:
        raise ValueError("Expected a finite mono clip within full scale")
    buf = io.BytesIO()
    sf.write(buf, audio, OUTPUT_RATE, format="WAV", subtype="PCM_16")
    energy = np.array([np.mean(part**2) for part in np.array_split(audio, 96)])
    bars = 100 * (energy / max(float(energy.max()), 1e-12)) ** 0.28
    return dict(
        wav=base64.b64encode(buf.getvalue()).decode("ascii"), bars=bars.round().astype(int).tolist(),
        duration=round(len(audio) / OUTPUT_RATE, 4),
    )


def blind(pairs, audio):
    rng = random.Random(SEED)
    groups = defaultdict(list)
    for case, base, candidate in pairs:
        groups[base, candidate].append((case, base, candidate))
    positions = {}
    first = 0
    for group in groups.values():
        rng.shuffle(group)
        for pair in group:
            positions[pair] = ("A", "B")[first % 2]
            first += 1
    sequence = list(pairs)
    rng.shuffle(sequence)
    items, key = [], {}
    for pair in sequence:
        case, left, right = pair
        a, b = (right, left) if positions[pair] == "A" else (left, right)
        clips = [audio((case, arm)) for arm in (a, b)]
        gain = listening_gain(clips)
        uid = f"{rng.getrandbits(64):016x}"
        items.append(dict(id=uid, cue=right[-1], A=pack(clips[0] * gain), B=pack(clips[1] * gain)))
        key[uid] = dict(case=case, A=a, B=b, candidate=positions[pair], common_gain=gain)
    return items, key


def write_page(folder, items, answer_key):
    if not items or {item["id"] for item in items} != set(answer_key) or len(items) != len(answer_key):
        raise ValueError("Each listening pair must have one unique key")
    template = Path(__file__).with_name("synthesis_listen.html").read_text()
    payload = json.dumps(items, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    study = hashlib.sha256(payload.encode()).hexdigest()[:16]
    folder.mkdir(exist_ok=True, parents=True)
    document = template.replace("__STUDY_ID__", study).replace("__PAIRS__", payload)
    page = folder / "listen.html"
    page.write_text(document)
    key = dict(study=study, trials=answer_key)
    (folder / "listen-key.json").write_text(json.dumps(key, indent=2) + "\n")
    return page


def count_votes(key, votes):
    trials = key["trials"]
    if not isinstance(votes, dict) or votes.get("study") != key["study"] or not isinstance(votes.get("responses"), list):
        raise ValueError("The responses must belong to this study")
    counts = dict(candidate=0, control=0, tie=0, unsure=0)
    seen = set()
    for answer in votes["responses"]:
        if not isinstance(answer, dict):
            raise ValueError("Expected a response")
        uid = answer.get("id")
        choice = answer.get("choice")
        if not isinstance(uid, str) or uid not in trials or uid in seen or choice not in ("A", "B", "T", "U"):
            raise ValueError("Expected one valid response per answered trial")
        plays = answer.get("plays", {})
        if not isinstance(plays, dict) or any(type(plays.get(k)) is not int or plays[k] < 1 for k in ("A", "B")):
            raise ValueError("Both recordings must have played to the end")
        side = "candidate" if choice == trials[uid]["candidate"] else "control"
        counts[{"T": "tie", "U": "unsure"}.get(choice, side)] += 1
        seen.add(uid)
    return counts | {"remaining": len(trials) - len(seen)}


def tally(key, votes):
    count_votes(key, votes)
    groups = defaultdict(dict)
    for uid, pair in key["trials"].items():
        groups[pair["coverage"]][uid] = pair
    return {
        name: count_votes(
            key | {"trials": group}, votes | {"responses": [r for r in votes["responses"] if r["id"] in group]},
        )
        for name, group in groups.items()
    }


def build():
    profile, selection = locked_choice(STUDY)
    new = STUDY / "holdout"
    old = STUDY / "development"
    report = json.loads((new / "summary.json").read_text())
    if report["config"]["selection_sha256"] != selection or report["table_sha256"] != digest(new / "observations.csv"):
        raise ValueError("Test samples do not belong to the selected condition")
    misses = defaultdict(list)
    with (new / "observations.csv").open() as stream:
        for row in csv.DictReader(stream):
            if not row["arm"].startswith(("both_", "hold_")):
                continue
            option = row["key"], row["reference"], row["arm"]
            if int(row["whisper_new_edits"]):
                misses["whisper"].append(option)
            if int(row["ctc_new_edits"]) and int(row["ctc_shifted_new_edits"]):
                misses["ctc_both_offsets"].append(option)
    samples = {
        (r["key"], r["arm"]): r for path in (new, old) for r in rows(path / "contour/renders.jsonl")
    }
    previous = prior_records()

    def audio(item):
        case, arm = item
        if case not in PRIOR_MISSES:
            return waveform(new, samples[item])
        if arm == "old_h":
            return waveform(PRIOR, previous[case, "hold_h"])
        choice = source_profile(profile, samples[case, "fixed"]["phonemes"])
        return waveform(old, samples[case, choice + "_h"])

    pairs = panel_pairs(misses)
    items, key = blind(pairs, audio)
    stress = {p[0] for p in pairs[-2:]}
    for pair in key.values():
        case = pair["case"]
        if case in PRIOR_MISSES:
            pair["coverage"] = "prior_misses"
        elif case in stress:
            pair["coverage"] = "holdout_diagnostics"
        else:
            pair["coverage"] = samples[case, "fixed"]["split"]
    return write_page(STUDY, items, key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build an offline listening test or tally one local export")
    parser.add_argument("--votes", type=Path)
    args = parser.parse_args()
    if args.votes:
        key = json.loads((STUDY / "listen-key.json").read_text())
        print(json.dumps(tally(key, json.loads(args.votes.read_text())), indent=2))
    else:
        print(build())
