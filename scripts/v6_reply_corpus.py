import hashlib
import json
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from scripts import v6_prosem as ps

ROOT = Path("out/encoder_v6/replies")
SOURCE = Path("out/phase6/cremad_disjoint.jsonl")
META = Path("out/causal_prosody_v4/cache/affect_meta.json")
DESIGN = ps.RESULTS / "reply_plan.json"
PLAN = json.loads(DESIGN.read_bytes())
CODES = {"NEU": "neutral", "ANG": "angry", "SAD": "sad", "FEA": "fearful", "HAP": "happy"}
AUDIO_PATH = re.compile(r"data/delivery/audio/(1\d{3})_([A-Z]{3})_([A-Z]{3})_(XX|HI|MD|LO)\.wav")


def fingerprint(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf8")).hexdigest()


def receipt(name):
    if name not in PLAN["locks"]:
        raise ValueError("Unknown English reply stage")
    return ps.RESULTS / f"reply_{name}.json"


def seal(name, data):
    ps.write_json(receipt(name), dict(**data, design=ps.committed(DESIGN)))


def read(name):
    path = receipt(name)
    ps.committed(path)
    data = json.loads(path.read_bytes())
    if data["design"] != ps.committed(DESIGN):
        raise ValueError("Reply design changed")
    return data


def public_rows(lines):
    rows = []
    for line in lines:
        datum = json.loads(line)
        if datum.get("pair_id"):
            validate_source(datum)
            rows.append(datum)
    return rows


def validate_source(row):
    match = AUDIO_PATH.fullmatch(row["audio_path"])
    if (
        not match
        or CODES.get(match[3]) != row["delivery"]
        or row["delivery"] not in PLAN["labels"]
        or row["speaker"] != "cremad_" + match[1]
        or row["script_id"] != "cremad_" + match[2]
        or row["recording_setup"] != "cremad_studio"
        or row["split"] not in PLAN["cohort"]
        or row["needs_audio"] is not True
        or row["evidence"] != "good"
        or not row["history"]
        or not row["target_reply"].strip()
        or not row["pair_id"]
    ):
        raise ValueError("Only complete public studio pairs are accepted")


def verify_fold(row, info):
    valid = {"train": (0, 1, 2, 3), "val": (4,), "test": (-1,)}
    if (
        info["fold"] not in valid[row["split"]]
        or info["corpus"] != "cremad"
        or row["speaker"] != info["speaker"]
        or row["script_text"] != info["text"]
        or row["delivery"] != info["label"]
        or info["label"] != info["modal_human_label"]
        or not 0.5 <= info["human_agree_acted"] <= 1
    ):
        raise ValueError("Actor split, scenario or perception filter changed")


def form_panel(rows):
    clips, pairs, scenarios, replies = {}, defaultdict(list), {}, defaultdict(dict)
    for row in rows:
        validate_source(row)
        key = row["audio_path"]
        clip = {k: v for k, v in row.items() if k not in ("example_id", "pair_id")}
        if clips.setdefault(key, clip) != clip:
            raise ValueError("Conflicting annotations for one recording")
        script = row["script_id"]
        context = tuple(row[k] for k in ("system_prompt", "history", "script_text", "split"))
        if scenarios.setdefault(script, context) != context:
            raise ValueError("Language inputs must match for a given script")
        if replies[script].setdefault(row["delivery"], row["target_reply"]) != row["target_reply"]:
            raise ValueError("Conflicting reply for a scenario")
        pairs[row["pair_id"]].append(key)
    if not pairs or len({x["example_id"] for x in rows}) != len(rows):
        raise ValueError("Empty panel or duplicate example ID")
    keys = sorted(clips, key=lambda name: ps.sha("anon-utterance:" + name))
    indices = {k: i for i, k in enumerate(keys)}
    primary = []
    groups = defaultdict(list)
    for key in sorted(pairs):
        if len(pairs[key]) != 2:
            raise ValueError("Partial comparison")
        a, b = sorted(pairs[key], key=lambda k: clips[k]["delivery"] != "neutral")
        x, y = clips[a], clips[b]
        if (
            x["delivery"] != "neutral"
            or y["delivery"] == "neutral"
            or x["speaker"] != y["speaker"]
            or x["script_id"] != y["script_id"]
        ):
            raise ValueError("Expected two deliveries of the same line from the same speaker")
        primary.append((indices[a], indices[b]))
        groups[indices[a]].append(indices[b])
    if len(set(primary)) != len(primary) or len({b for _, b in primary}) != len(primary):
        raise ValueError("Repeated expressive comparison")
    choices = {}
    for script, mapping in replies.items():
        if len(set(mapping.values())) != len(mapping):
            raise ValueError("Delivery replies must be distinct within scenario")
        choices[script] = sorted(mapping.values(), key=lambda s: ps.sha("option:" + s))
    return {
        "clips": [clips[k] for k in keys],
        "pairs": primary,
        "choices": choices,
        "expressive_pairs": [
            pair for a in sorted(groups) for pair in combinations(sorted(groups[a]), 2)
        ],
    }


def assert_disjoint(panels):
    for column in ("speaker", "script_id", "target_reply", "audio_path", "script_text"):
        seen = set()
        for panel in panels:
            current = {r[column] for r in panel["clips"]}
            if current & seen:
                raise ValueError(f"Reused {column} across partitions")
            seen.update(current)


def describe(panel):
    rows = panel["clips"]
    return {
        "pairs": len(panel["pairs"]),
        "clips": len(rows),
        "scripts": len(panel["choices"]),
        "expressive_pairs": len(panel["expressive_pairs"]),
        "speakers": len({r["speaker"] for r in rows}),
        "replies": len({r["target_reply"] for r in rows}),
    }


def panels(source=SOURCE, metadata=META):
    with source.open(encoding="utf8") as stream:
        rows = public_rows(stream)
    if fingerprint(rows) != PLAN["sources"]["sha256"]:
        raise ValueError("Public pair inventory changed")
    index = {x["path"]: x for x in json.loads(metadata.read_bytes()) if x["corpus"] == "cremad"}
    for row in rows:
        verify_fold(row, index[row["audio_path"]])
    output = {}
    for split, count in PLAN["cohort"].items():
        panel = form_panel([r for r in rows if r["split"] == split])
        if describe(panel) != count:
            raise ValueError("Unexpected split counts")
        output[split] = panel
    assert_disjoint(output.values())
    return output


if __name__ == "__main__":
    for name, panel in panels().items():
        print(name, describe(panel))
