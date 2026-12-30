import math
from pathlib import Path

from scripts import reasoning_replay_common as proof
from scripts import reasoning_softprefix as p97
from scripts import reasoning_softprefix_lock as old


require = proof.require
ROOT = Path("out/reasoning/replay")
RECORDS = old.RECORDS
JOB = ROOT / "job"
LEASE = ROOT / "attempt.json"
EXIT = ROOT / "release.json"
WEIGHT = p97.JOB / "g960.pt"
CHAIN = ("sources", "preview", "predictions", "independent", "verified", "result", "reverified")
PLAN_SHA = proof.PLAN_SHA


def record(name):
    require(name in (*CHAIN, "plan"), "Unknown replay receipt")
    return RECORDS / f"replay_{name}.json"


def parent_record(name):
    return RECORDS / f"softprefix_{name}.json"


def committed(path, expected=None):
    actual = old.committed(path, expected)
    return proof.read(path, actual)


def plan():
    spec = committed(record("plan"), PLAN_SHA)
    require(spec["study"] == "P111" and tuple(spec["publication"]["chain"]) == CHAIN
            and spec["runtime"]["local"] == str(ROOT), "Wrong replay protocol")
    return spec


def sources():
    spec = plan()
    sha = old.committed(record("sources"))
    pins = proof.read(record("sources"), sha)
    require(pins["study"] == "P111" and pins["plan"] == PLAN_SHA
            and set(pins["files"]) == set(spec["sources"]), "Incomplete replay code lock")
    for name, expected in pins["files"].items():
        old.committed(Path(name), expected)
    return sha


def read(stage):
    require(stage in CHAIN[1:], "Unknown replay stage")
    anchor = prior = sources()
    for name in CHAIN[1:CHAIN.index(stage) + 1]:
        path = record(name)
        sha = old.committed(path)
        data = proof.read(path, sha)
        require(set(data) == {"study", "stage", "plan", "sources", "prior", "utc", "result"}
                and data["study"] == "P111" and data["stage"] == name and data["plan"] == PLAN_SHA
                and data["sources"] == anchor and data["prior"] == prior and data["utc"]
                and isinstance(data["result"], dict) and data["result"], "Broken replay evidence chain")
        prior = sha
    return data["result"]


def publish(stage, result):
    require(stage in CHAIN[1:], "Unexpected publication")
    previous = CHAIN[CHAIN.index(stage) - 1]
    if previous != "sources":
        read(previous)
    row = {
        "study": "P111", "stage": stage, "plan": PLAN_SHA, "sources": sources(),
        "prior": old.committed(record(previous)), "utc": old.now(), "result": result,
    }
    old.write(record(stage), row)
    print(stage, old.digest(record(stage)), flush=True)


def prior_records(spec):
    pins = spec["original"]["pins"]
    rows = {name: committed(parent_record(name), sha) for name, sha in pins.items()}
    require(old.PLAN_SHA == pins["plan"] and old.read("preview") == rows["preview"]["result"]
            and not any(old.record(k).exists() for k in ("predictions", "verified", "result")),
            "P97 must remain stopped before publication")
    old.references()
    for key in ("prepare", "recovery"):
        amendment = rows[key]
        require(all(pins[k] == sha for k, sha in amendment["prior"].items()), "Changed P97 source history")
        for path, expected in amendment.get("previous", {}).items():
            old.committed(Path(path), expected)
    inputs = rows["inputs"]["result"]
    owner = rows["owner"]["result"]
    require(inputs["correction"] == pins["prepare"] and inputs["recovery"] == pins["recovery"]
            and all(inputs["files"][k] == v for k, v in rows["audit"]["result"]["files"].items())
            and owner["rows_sha"] == rows["plan"]["sources"]["cohort_sha256"], "Different P97 inputs")
    for path, expected in inputs["preparation"].items():
        old.committed(Path(path), expected)
    proof.checked(old.ROOT / "owner.json", owner["public"])
    return rows


def prior_release(spec, stop, first, release):
    original, runtime = spec["original"], spec["runtime"]
    require(release == original["release"] | {
        "job": stop["job"], "source": stop["attempt_sha256"], "released": True,
    } and release["issued"] == first["allocated"] and release["issued"] < release["ended"] <= first["stop"] + 240,
            "Wrong release for stopped run")
    elapsed = max(release["ended"] - release["issued"], release["pool_seconds"])
    require(math.ceil(elapsed) == runtime["original_charge_seconds"]
            and runtime["original_charge_seconds"] + runtime["max_attempt_seconds"] == runtime["total_seconds"] == 7200
            and runtime["max_session_seconds"] + runtime["cleanup_seconds"] == runtime["max_attempt_seconds"],
            "Wrong replay time debit")


def stopped(spec, rows):
    stop = rows["stop"]
    old.require_local(p97.JOB)
    require({file.name for file in p97.JOB.iterdir()} == set(stop["inventory"]), "Unexpected stopped inventory")
    for name, sha in stop["inventory"].items():
        proof.checked(p97.JOB / name, sha)
    proof.checked(Path(spec["original"]["log"]), stop["log_sha256"])
    first = proof.read(p97.LEASE, stop["attempt_sha256"])
    require(first == proof.read(p97.JOB / "source.json", stop["attempt_sha256"]), "Changed stopped lease")
    prior_release(spec, stop, first, proof.read(p97.EXIT, spec["original"]["release_sha256"]))
    cfg = rows["plan"]
    preview = rows["preview"]["result"]
    proof.origin(spec, cfg, preview, stop, first)
    setup, fits = (proof.read(p97.JOB / k, stop["inventory"][k]) for k in ("preflight.json", "fits.json"))
    proof.validate_fits(spec, cfg, stop, setup, fits)
    return first, setup, fits


def payload():
    spec = plan()
    anchor = sources()
    src = proof.read(record("sources"), anchor)
    rows = prior_records(spec)
    first, setup, fits = stopped(spec, rows)
    stopped_run = rows["stop"]
    previous = rows["preview"]["result"]
    original, metadata = p97.payload()
    require(previous == metadata | {"workload": previous["workload"]}, "Different P97 source or input packet")
    files = {name: original[name] for name in proof.CLIPS | proof.CODE}
    files.update({"p97/" + k: p97.JOB / k for k in stopped_run["inventory"]})
    files.update({
        proof.WORKER: Path("scripts") / proof.WORKER, proof.COMMON: Path("scripts") / proof.COMMON,
        "replay_plan.json": record("plan"), "replay_sources.json": record("sources"),
        "softprefix_preview.json": old.record("preview"), "softprefix_stop.json": parent_record("stop"),
    })
    pins = proof.expected_files(spec, src, previous, stopped_run, anchor)
    require(files.keys() == pins.keys(), "Unexpected upload scope")
    for name, path in files.items():
        proof.checked(path, pins[name])
    size = sum(path.stat().st_size for path in files.values())
    require(size + 65536 <= spec["runtime"]["upload_bytes"], "Replay payload too large")
    meta = {
        "study": proof.STUDY, "plan": PLAN_SHA, "sources": anchor, "files": pins,
        "origin": first["job"], "trainer": pins[proof.WORKER], "payload_bytes": size,
        "workload": first["workload"], "forecast_seconds": proof.forecast(first["workload"], setup, True),
    }
    return files, meta, setup, fits


def validated():
    files, meta, setup, fits = payload()
    require(meta == read("preview"), "Replay inputs changed since preview")
    return files, meta, setup, fits
