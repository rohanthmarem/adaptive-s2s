from __future__ import annotations

import argparse
import json
import re
import wave
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import decode_live_asr_assets as assets
from spoken_reasoning import ASR_REVISION, ASR_WEIGHTS, digest, encode, sha, write_json

ROOT = assets.ROOT
PROTOCOL = ROOT / "protocol.json"
DATA = ROOT / "inputs.json"
SEAL = ROOT / "implementation.json"
SOURCE = Path("data/conversation")
SCENARIO = SOURCE / "ami_scenario"
SPEAKERS = SOURCE / "manifest.json"
MEETINGS = SCENARIO / "manifest.json"
MANUAL = SOURCE / "ami_public_manual_1.6.2.zip"
PRIOR = Path("out/encoder_v6/alignment/clips.json")
SR = 16000
PAD = 2560
SEED = 2026122708
FILLERS = frozenset(("uh", "um", "er", "erm"))
SETS = ("development", "confirmation")


def read(path):
    return json.loads(path.read_bytes())


def signature(data):
    return sha(encode(data).encode())


def path_for(meeting):
    return SCENARIO / "audio_samples" / f"{meeting}.Mix-Headset.wav"


def split():
    records = read(MEETINGS)
    avoid = {s for m in read(SPEAKERS) for s in m["speakers"].values()}
    avoid.update(s for m in records if m["split"] != "train" for s in m["speakers"].values())
    groups = defaultdict(set)
    for row in records:
        if row["split"] == "train":
            groups[row["team"]].update(row["speakers"].values())
    teams = sorted(
        (t for t, people in groups.items() if not people & avoid), key=lambda t: signature([SEED, t])
    )
    if len(teams) != 18 or sum(len(groups[t]) for t in teams) != len(
        set().union(*(groups[t] for t in teams))
    ):
        raise ValueError("Speaker separation changed")
    return {
        k: [r for r in records if r["split"] == "train" and r["team"] in subset]
        for k, subset in zip(SETS, (teams[:8], teams[8:]), strict=True)
    }


def events(bank, meeting):
    result = []
    key = meeting["meeting"]
    for channel, speaker in meeting["speakers"].items():
        tree = ElementTree.fromstring(bank.read(f"words/{key}.{channel}.words.xml"))
        for element in tree:
            if element.tag not in ("w", "vocalsound", "gap") or element.get("punc") == "true":
                continue
            a, b = (float(element.get(k, "nan")) for k in ("starttime", "endtime"))
            if not 0 <= a <= b < float("inf"):
                if element.tag == "w":
                    return []
                if not 0 <= a < float("inf"):
                    continue
                b = a + 0.5
            token = (element.text or "").lower().replace("’", "'")
            if (
                element.tag != "w"
                or element.get("trunc") == "true"
                or not re.fullmatch("[a-z]+(?:['-][a-z]+)*", token)
            ):
                token = ""
            result.append((round(a * SR), round(b * SR), speaker, token))
    return sorted(result)


def sequences(rows):
    group = []
    until = 0
    for start, stop, speaker, word in rows:
        if group and start - until >= 2 * PAD:
            yield group
            group = []
        group.append((start, stop, speaker, word))
        until = max(until, stop)
    if group:
        yield group


def eligible(group, meeting, blocked):
    start = group[0][0] - PAD
    stop = group[-1][1] + PAD
    if start < 0 or stop > meeting["samples"] or any(start < b and stop > a for a, b in blocked):
        return None
    last = start
    person = group[0][2]
    words = []
    for a, b, s, w in group:
        if s != person or not w or not last <= a < b:
            return None
        words.append((w, a - start, b - start))
        last = b
    length = stop - start
    nfill = sum(w in FILLERS for w, _, _ in words)
    if SR * 4 <= length <= SR * 10 and len(words) >= 4:
        kind = "long" if length >= SR * 6 else "main"
    elif SR // 2 <= length <= 5 * SR // 2 and 1 <= len(words) <= 3:
        kind = "brief"
    else:
        return None
    key = meeting["meeting"]
    return {
        "id": signature([SEED, key, start, stop]),
        "meeting": key,
        "team": meeting["team"],
        "speaker": person,
        "start": start,
        "stop": stop,
        "kind": kind,
        "filled": nfill > 0,
        "words": words,
    }


def pool(stage):
    blocked = defaultdict(list)
    for row in read(PRIOR)["rows"]:
        if row["kind"] == "ami":
            blocked[row["meeting"]].append((row["start"], row["stop"]))
    by_team = defaultdict(list)
    with ZipFile(MANUAL) as bank:
        for m in split()[stage]:
            for group in sequences(events(bank, m)):
                row = eligible(group, m, blocked[m["meeting"]])
                if row:
                    by_team[row["team"]].append(row)
    return by_team


def choose(items, count):
    selected = []
    speakers = Counter()
    for target in ("long", "main") * (count // 2) + ("brief", "brief"):
        filled = len(selected) % 4 in (0, 3)
        options = [r for r in items if (r["kind"] == "brief") == (target == "brief") and r not in selected]
        if not options:
            continue
        row = min(
            options,
            key=lambda r: (r["filled"] != filled, r["kind"] != target, speakers[r["speaker"]], r["id"]),
        )
        speakers[row["speaker"]] += 1
        selected.append(row)
    return selected


def panel(stage):
    by_team = pool(stage)
    rows = [row for team in sorted(by_team) for row in choose(by_team[team], 6 if stage == SETS[0] else 10)]
    return sorted(rows, key=lambda r: r["id"])


def pcm(row):
    n = row["stop"] - row["start"]
    with wave.open(str(path_for(row["meeting"]))) as stream:
        if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) != (1, 2, SR):
            raise ValueError("Expected AMI mono PCM16")
        stream.setpos(row["start"])
        data = stream.readframes(n)
        if len(data) != 2 * n:
            raise ValueError("Truncated clip")
        return data


def public(row):
    return {k: row[k] for k in ("id", "team", "meeting", "start", "stop", "kind")} | {"pcm": sha(pcm(row))}


def inventory(rows):
    words = [w for r in rows if r["kind"] != "brief" for w in r["words"]]
    return {
        "selection": signature(rows),
        "speakers": len({r["speaker"] for r in rows}),
        "team_counts": dict(Counter(r["team"] for r in rows)),
        "clips": dict(Counter(r["kind"] for r in rows)),
        "samples": sum(r["stop"] - r["start"] for r in rows),
        "main_words": len(words),
        "main_filled_pauses": sum(w in FILLERS for w, _, _ in words),
        "main_short": sum(b - a <= PAD for _, a, b in words),
        "brief_words": sum(len(r["words"]) for r in rows if r["kind"] == "brief"),
        "rows": [public(r) for r in rows],
    }


def sources():
    paths = (
        PROTOCOL,
        assets.PINS,
        SPEAKERS,
        MEETINGS,
        MANUAL,
        PRIOR,
        Path("src/inkling_duplex/speech.py"),
        Path("src/adaptive_s2s/asr.py"),
        *(Path(key) for key in read(PROTOCOL)["prior_work"]),
    )
    return {
        "data": {str(path): digest(path) for path in paths},
        "versions": {k: version(k) for k in ("numpy", "faster-whisper", "ctranslate2", "soxr", "tokenizers")},
        "whisper": {"revision": ASR_REVISION, "sha256": ASR_WEIGHTS},
        "panels": {stage: inventory(panel(stage)) for stage in SETS},
    }


def freeze(path, data):
    if path.exists():
        raise FileExistsError(path)
    write_json(path, data)
    print(path, digest(path))


def implementation():
    auxiliary = (
        "spoken_reasoning",
        "spoken_reasoning_numbers",
        "decode_word_note_align",
        "v6_note_alignment",
        "guard_spoken_reasoning",
        "decode_note_process_study",
        "synthesis_focus_slot",
        "synthesis_focus_guard",
    )
    paths = [
        DATA,
        PROTOCOL,
        assets.PINS,
        *Path("scripts").glob("decode_live_asr*.py"),
        *Path("tests").glob("test_decode_live_asr*.py"),
        *(Path("scripts") / (n + ".py") for n in auxiliary),
    ]
    return {str(path): digest(path) for path in paths}


def confirm():
    if implementation() != read(SEAL) or sources() != read(DATA):
        raise ValueError("Changed study dependency")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("sources", "seal", "check"))
    action = parser.parse_args().action
    if action == "sources":
        freeze(DATA, sources())
    elif action == "seal":
        if sources() != read(DATA):
            raise ValueError("Input registration changed")
        freeze(SEAL, implementation())
    else:
        confirm()
        print("verified", digest(SEAL))
