from __future__ import annotations

import json
from collections import Counter

from decode_opening_clock import Trial
from spoken_reasoning import ROOT, digest, encode
from synthesis_schedule import DECODE, PROTOCOL, TRACES, key

DEST = ROOT / "experiments/decode/opening"
SOURCE = ROOT / "out/synthesis/streaming"
UPSTREAM = ROOT / "experiments/synthesis/stream_results.json"
SETTINGS = ROOT / "experiments/synthesis/pacing_protocol.json"
PANELS = {"development": "paceddev4", "held": "pacedheld4", "diagnostic": "paceddiagnostic4"}
LOCK = DEST / "protocol.json"
RECORDS = ("current", "reuse")


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def labels():
    return {x["example_id"]: x for x in read(DECODE / "controls.json")}


def token_rows():
    rows = {}
    for i, source in enumerate(TRACES):
        for row in lines(source):
            name = f"q2-{i}-{row['id']}"
            if name in rows:
                raise ValueError("Repeated trace id")
            rows[name] = row
    return rows


def audit():
    protocol = read(PROTOCOL)["data"]
    upstream = read(UPSTREAM)
    if digest(SETTINGS) != upstream["pacing_protocol_sha256"]:
        raise ValueError("Unmatched speech observer")
    for path in (*TRACES, DECODE / "controls.json"):
        if protocol["files"][str(path.relative_to(ROOT))] != digest(path):
            raise ValueError("Unmatched cached token traces")
    inputs = {
        "protocol": digest(PROTOCOL),
        "observer": digest(SETTINGS),
        "summary": digest(UPSTREAM),
        "token_sources": {str(path.relative_to(ROOT)): digest(path) for path in TRACES},
        "cases": digest(DECODE / "controls.json"),
    }
    for name, folder in PANELS.items():
        base = SOURCE / folder
        settings = read(base / "config.json")
        if (
            settings["panel"] != name
            or settings["protocol"] != inputs["protocol"]
            or settings != upstream["runs"][folder]["config"]
        ):
            raise ValueError("Replayed settings have drifted")
        inputs[name] = {
            "settings": digest(base / "config.json"),
            "observations": digest(base / "details-0-0-asr.json"),
            "source_panel": protocol["panels"][name],
            "timings": {
                arm: key(encode({p.name: digest(p) for p in sorted((base / arm).glob("*.json"))}))
                for arm in RECORDS
                if arm in settings["arms"]
            },
        }
    return inputs


def load(panel, arm="current"):
    root = SOURCE / PANELS[panel]
    examples, traces = labels(), token_rows()
    data = []
    for item in read(root / "details-0-0-asr.json"):
        if item["arm"] != arm:
            continue
        name = item["id"]
        record = read(root / arm / (name + ".json"))
        row = traces[name]
        case = examples.get(row["id"])
        if item["suite"] == "control" and (
            not case or item["group"] != case["group_id"] or case["condition"] != row["condition"]
        ):
            raise ValueError("Mismatched prompt and outcome")
        if not case and item["group"] != row["id"]:
            raise ValueError("Unknown replay group")
        data.append(Trial.load(item, case, row, record))
    manifest = read(PROTOCOL)["data"]["panels"][panel]
    if (
        len({r.key for r in data}) != len(data)
        or len(data) != manifest["n"]
        or Counter(r.suite for r in data) != manifest["suites"]
    ):
        raise ValueError("Duplicate or incomplete trial set")
    semantic = {r.key: r for r in data}
    panel_order = [
        {
            **{k: row[k] for k in ("suite", "text", "pieces", "token_times", "first_token_s", "total_s")},
            "group": semantic[name].group,
            "speed": semantic[name].observed["speed"],
            "id": name,
        }
        for name, row in traces.items()
        if name in semantic
    ]
    if key(encode(panel_order)) != manifest["digest"]:
        raise ValueError("Timing panel differs from the pre-existing freeze")
    return data


def group_overlaps(left, right):
    a = {r.group for r in left}
    b = {r.group for r in right}
    return {
        "scenarios": len(a & b),
        "replies": len({r.tokens["text"] for r in left} & {r.tokens["text"] for r in right}),
        "speaker_ids": len({r.case["speaker"] for r in left if r.case} & {r.case["speaker"] for r in right if r.case}),
    }
