import ast
import base64
import json
import os
import struct
import sys
from array import array
from collections import Counter
from zipfile import ZipFile

from reasoning_floor_data import line
from reasoning_gap_data import (
    ACTIONS,
    EXPERIMENT,
    ROOT,
    SPLITS,
    checked,
    digest,
    fingerprint,
    manifest,
    require,
    sessions,
    validate_manifest,
    write_json,
)
from reasoning_gap_data import CACHE as GAMMA
from reasoning_gap_external_data import COUNTS, committed, inventory
from reasoning_gap_external_store import check_scripts, read
from reasoning_gap_rearm import POLICIES, simulate
from reasoning_gap_trigger import track

PLAN = EXPERIMENT / "gap_rearm_plan.json"
LOCK = EXPERIMENT / "gap_rearm_predictions.json"
OUTPUT = EXPERIMENT / "gap_rearm_results.json"
CACHE = ROOT / "out/reasoning/gap_rearm"
SETTINGS = json.loads(PLAN.read_bytes())


def provenance():
    committed(PLAN)
    validate_manifest(SETTINGS["pins"])
    record = {
        "plan": digest(PLAN),
        "scripts": manifest([ROOT / path for path in SETTINGS["files"]]),
        "interpreter": sys.version.split()[0],
    }
    check_scripts(record)
    return record


def numbers(payload, dtype, shape):
    require(payload[:8] == b"\x93NUMPY\x01\x00", "Unsupported NPY version")
    length = struct.unpack_from("<H", payload, 8)[0]
    require(0 < length <= 1024, "Invalid NPY header size")
    header = ast.literal_eval(payload[10 : 10 + length].decode("ascii"))
    require(
        header == {"descr": dtype, "fortran_order": False, "shape": shape},
        "Unexpected array metadata",
    )
    data = array({"<i2": "h", "<f4": "f"}[dtype])
    data.frombytes(payload[10 + length :])
    if sys.byteorder != "little":
        data.byteswap()
    require(
        len(data) == shape[0] * (shape[1] if len(shape) == 2 else 1), "Truncated NPY"
    )
    return data


def held_rows():
    all_rows = sessions(*SPLITS)
    vad = committed(EXPERIMENT / "gap_vad_train_validation_test.json")
    seals = [json.loads(row.file("vad", ".json").read_bytes()) for row in all_rows]
    require(vad["records"] == fingerprint(seals), "VAD metadata changed")
    decisions = json.loads((GAMMA / "decision_files.json").read_bytes())
    prior = committed(EXPERIMENT / "gap_predictions.json")
    require(prior["predictions"] == fingerprint(decisions), "Changed Gamma inventory")
    for row, item in zip(all_rows, seals, strict=True):
        if row.split == "test":
            yield row, item["file"], decisions[row.meeting]


def generate(probabilities, events, limits, waits, previous=None):
    stops = [e.stop for e in events]
    lookup = {}
    eligible = {}
    for arm, values in waits.items():
        require(all(w in ACTIONS for w in values), "Out-of-grid wait")
        lookup[arm] = dict(zip(stops, values, strict=True))
        eligible[arm] = [
            [stop, stop + wait]
            for stop, wait, limit in zip(stops, values, limits, strict=True)
            if wait <= limit
        ]
        if previous is not None:
            require(
                [32 * t for _, t in eligible[arm]] == previous[f"gamma_{arm}"],
                "Original Gamma release clock changed",
            )
    trace = simulate(probabilities, lookup)
    for name, (arm, mode) in POLICIES.items():
        releases = trace[name]["endpoints"]
        require(not trace[name]["qualified_recoveries"], "Missing learned result")
        require(
            releases == sorted(releases)
            and len({s for s, _ in releases}) == len(releases),
            "Invalid endpoint order",
        )
        expected = eligible[arm]
        if mode == "fresh":
            require(releases == expected, "Fresh rearming changed a qualified release")
        else:
            require(
                set(map(tuple, expected)) <= set(map(tuple, releases)),
                "A qualified endpoint disappeared",
            )
    return {"packets": len(probabilities), "stops": stops, "controllers": trace}


def ami_inputs():
    for row, vad_sha, decision_sha in held_rows():
        path = row.file("vad", ".npy")
        checked(path, vad_sha)
        p = numbers(path.read_bytes(), "<f4", (row.count,))
        events, limits, _ = track(p)
        path = row.file("decisions")
        checked(path, decision_sha)
        with ZipFile(path) as archive:
            flat = numbers(archive.read("gamma_int8.npy"), "<i2", (len(events), 25))
        waits = {k: flat[k::25].tolist() for k in (18, 19)}
        data = generate(p, events, limits, waits)
        data.update(source="ami", key=row.meeting, team=row.team, length_us=row.length)
        yield data


def external_inputs():
    seal = committed(EXPERIMENT / "gap_external_gate.json")
    seen = {}
    for clip in inventory():
        item = read("gate", clip, seal["pipeline_hash"])
        seen[clip.key] = item["hash"]
        gate = item["trace"]
        raw = base64.b64decode(gate["vad"], validate=True)
        p = struct.unpack(f"<{gate['packets']}f", raw)
        events, limits, _ = track(p)
        require(
            [e.stop for e in events] == gate["stops"]
            and list(limits) == gate["limits"],
            "Incompatible trigger",
        )
        waits = {k: gate["waits"][f"gamma_{k}"] for k in (18, 19)}
        data = generate(p, events, limits, waits, gate["releases_ms"])
        data.update(
            source=clip.source, key=clip.key, length_us=clip.us, pcm=clip.sha256
        )
        yield data
    require(
        fingerprint(seen) == seal["trace_manifest_sha256"], "Stale external decision"
    )


def seal():
    proof = provenance()
    directory = CACHE / fingerprint(proof)
    directory.mkdir(parents=True, exist_ok=True)
    manifests = {}
    total = Counter()
    for part, generate_rows in (("ami", ami_inputs), ("external", external_inputs)):
        path = directory / (part + ".jsonl")
        temp = path.with_suffix(".part")
        with temp.open("w") as writer:
            for item in generate_rows():
                total[item["source"]] += 1
                writer.write(line(item))
        if path.exists():
            require(digest(path) == digest(temp), "Nonreproducible controller trace")
            temp.unlink()
        else:
            os.replace(temp, path)
        manifests[part] = digest(path)
    require(dict(total) == {"ami": 20, **COUNTS}, "Incomplete populations")
    write_json(LOCK, {"inputs": proof, "files": manifests, "counts": dict(total)})
    print("sealed", dict(total), digest(LOCK), flush=True)


def latched():
    seal = committed(LOCK)
    proof = provenance()
    require(seal["inputs"] == proof, "Controller sources changed")
    files = {}
    for part in ("ami", "external"):
        path = CACHE / fingerprint(proof) / (part + ".jsonl")
        checked(path, seal["files"][part])
        files[part] = path
    return files


def decoded(path):
    with path.open() as source:
        for row in source:
            yield json.loads(row)
