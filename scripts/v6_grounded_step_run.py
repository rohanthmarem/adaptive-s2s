from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
import zipfile
from importlib import metadata
from pathlib import Path

START = time.perf_counter()
THREADS = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
)
ENV = {
    **dict.fromkeys(THREADS, "1"), "TOKENIZERS_PARALLELISM": "false", "CUDA_VISIBLE_DEVICES": "",
    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTORCH_ENABLE_MPS_FALLBACK": "0",
}
if __name__ == "__main__":
    os.environ.update(ENV)
    os.umask(0o077)

import numpy as np

from scripts import v6_copy_reply_store as store
from scripts import v6_grounded_step as step
from scripts import v6_grounded_step_capture as capture
from scripts import v6_grounded_step_data as data
from scripts import v6_grounded_step_encoder as features
from scripts.v6_cache import digest
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed


PROTOCOL = "3bb0c5db6c45a574953dff0994a4937e51281b7bede41764e8dd604d8de30cb7"
PLAN = Path("experiments/encoder_v6/grounded_step_plan.json")
LOCK = PLAN.with_name("grounded_step_sources.json")
HELD = PLAN.with_name("grounded_step_held.json")
WORK = Path("out/encoder_v6/grounded_step")
PUBLIC = WORK.with_name("grounded_step_held") / "public.jsonl"
KEY = PUBLIC.with_name("key.jsonl")
NAMES = {
    "plan-memory": "memory", "encode": "features", "fit": "fit",
    "references": "references", "verify-references": "references_verified",
    "predict": "predictions", "verify": "verified", "score": "score",
}
STAGES = ("preflight", *NAMES, "replay")
RECEIPT = {k: PLAN.with_name("grounded_step_" + v + ".json") for k, v in NAMES.items()}
ARTIFACT = {
    "encode": WORK / "features.f16", "fit": WORK / "fit.npz",
    "references": WORK / "references.npz", "predict": WORK / "predictions.npz",
}
REPEAT = {"verify-references": "references", "verify": "predict"}
SECONDS = 2700
MAX_PACKET = 32 * 1024 ** 2


def peak():
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(raw if sys.platform == "darwin" else raw * 1024)


class Budget:
    def __init__(self, start):
        self.start = start
        self.prior = 0.0

    def __call__(self):
        size = peak()
        elapsed = time.perf_counter() - self.start
        if not 0 < size <= features.BUDGET:
            raise MemoryError("P84 process outside memory budget")
        if not 0 <= elapsed or not 0 <= self.prior or not self.prior + elapsed < SECONDS:
            raise TimeoutError("P84 cumulative stage budget exhausted")
        return {"peak_rss_bytes": size, "seconds": elapsed, "cumulative": self.prior + elapsed}


def environment():
    from scripts import v6_scope_choice_run as previous

    if any(os.environ.get(k) != v for k, v in ENV.items()):
        raise ValueError("P84 requires single-threaded offline CPU execution")
    return previous._environment() | {"torch": metadata.version("torch"), "env": ENV}


def registration():
    if sha(store.local(PLAN)) != PROTOCOL:
        raise ValueError("Changed P84 plan")
    plan = committed(PLAN)
    lock = committed(store.local(LOCK))
    held = committed(store.local(HELD))
    if (
        plan["study"] != step.STUDY or plan["promotion"] is not False or plan["deployment"] is not False
        or plan["primary"] != step.SYSTEMS[0] or plan["evaluation"]["systems"] != list(step.SYSTEMS)
        or plan["training"]["sources"] != data.SOURCES or plan["training"]["rows"] != data.SIZE
        or plan["execution"]["stages"] != list(STAGES) or plan["execution"]["limit_bytes"] != features.BUDGET
        or plan["execution"]["limit_seconds"] != SECONDS or plan["held"]["receipt"] != str(HELD)
        or plan["held"]["path"] != str(PUBLIC.parent) or plan["held"]["rows"] != step.COUNT
        or lock["study"] != step.STUDY or lock["plan"] != PROTOCOL or lock["held"] != sha(HELD)
        or set(plan["sources"]) != set(lock["sources"]) or set(plan["pins"]) & set(lock["sources"])
        or held["study"] != step.STUDY or held["protocol"] != PROTOCOL or held["sealed"] is not True
        or held["ordered_shape"] != list(step.SHAPE) or held["rows"] != step.COUNT
        or held["commands"] != 24 or held["histories"] != step.COUNT // 2
        or held["state_counts"] != dict.fromkeys(step.AVAILABILITY, step.COUNT // 4)
        or any(
            type(held[k]) is not str or len(held[k]) != 64 or any(c not in "0123456789abcdef" for c in held[k])
            for k in ("public", "key")
        ) or held["public"] == held["key"]
    ):
        raise ValueError("Invalid P84 source or held seal")
    for name, expected in (plan["pins"] | lock["sources"]).items():
        if sha(store.local(Path(name))) != expected:
            raise ValueError(f"Changed registered source or predecessor {name}")
    return {
        "study": step.STUDY, "protocol": PROTOCOL, "source": sha(LOCK), "held": sha(HELD),
        "public": held["public"], "key": held["key"], "environment": environment(),
    }


def verify_proof(records, stage):
    target = REPEAT[stage]
    original = records[target]["result"]
    proof = records[stage]["result"]
    if (
        proof.get("verified") is not True or proof["repeated"] != target
        or any(proof[k] != original[k] for k in ("sha256", "arrays", "fields", "bytes"))
    ):
        raise ValueError("Prediction verification did not bind original artifact")


def history(stage, identity):
    records, chain = {}, {}
    seconds = 0.0
    for k in STAGES[1:STAGES.index(stage)]:
        receipt = store.local(RECEIPT[k])
        row = committed(receipt)
        cost = row["cost"]
        if (
            row["stage"] != k or row["identity"] != identity or row["parents"] != chain
            or row["promotion"] is not False or row["deployment"] is not False
            or not 0 < cost["peak_rss_bytes"] <= features.BUDGET or not 0 < cost["seconds"] < SECONDS
            or cost["cumulative"] != seconds + cost["seconds"] or not cost["cumulative"] < SECONDS
        ):
            raise ValueError(f"Invalid committed P84 stage {k}")
        seconds = cost["cumulative"]
        records[k] = row
        chain[k] = sha(receipt)
        if k in REPEAT:
            verify_proof(records, k)
    return records, chain, seconds


def stamp(path):
    stat = store.local(path).stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def read_packet(path, info):
    before = stamp(path)
    if before[2] > MAX_PACKET or digest(path) != info["sha256"]:
        raise ValueError("Changed or oversized P84 artifact")
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if (
            sum(x.file_size for x in members) > MAX_PACKET
            or any(x.compress_type != zipfile.ZIP_STORED for x in members)
            or sorted(x.filename for x in members) != sorted(k + ".npy" for k in info["fields"])
        ):
            raise ValueError("P84 archives must have exact uncompressed tensor fields")
    with np.load(path, allow_pickle=False) as packet:
        arrays = {k: packet[k] for k in packet.files}
    if (
        stamp(path) != before or store.fingerprint(arrays) != info["arrays"]
        or sum(v.nbytes for v in arrays.values()) != info["bytes"]
    ):
        raise ValueError("Invalid P84 tensor archive")
    return arrays


def save_packet(path, arrays):
    total = sum(v.nbytes for v in arrays.values())
    if not arrays or total > MAX_PACKET or any("/" in k or "\\" in k or not k for k in arrays):
        raise ValueError("Invalid tensor collection")
    record = {"arrays": store.fingerprint(arrays), "fields": sorted(arrays), "bytes": total}
    store._create(path, lambda stream: np.savez(stream, **arrays))
    record["sha256"] = digest(path)
    read_packet(path, record)
    return record


def memory(tokenize, guard):
    rows = data.training()
    views = tuple(step.view(row.item) for row in rows)
    plan = features.plan(rows, views, tokenize, guard)
    if plan["rows"] != data.SIZE or plan["max_wordpieces"] > step.MAX_PIECES:
        raise ValueError("Unexpected training packet dimensions")
    return rows, views, plan


def training(stage, records, guard):
    tokenize = features.Tokenizer()
    rows, views, plan = memory(tokenize, guard)
    if stage == "plan-memory":
        return plan
    if plan != records["plan-memory"]["result"]:
        raise ValueError("Training inputs differ from the committed allocation plan")
    path = ARTIFACT["encode"]
    if stage == "encode":
        encode = features.Encoder(tokenize)
        store._create(path, lambda f: features.write(f, views, encode, guard))
        if stamp(path)[2] != plan["bytes_on_disk"] or encode.calls != data.SIZE or encode.pieces != plan["wordpieces"]:
            raise ValueError("Encoder allocation or input coverage drift")
        return {"bytes": stamp(path)[2], "sha256": digest(path), "encoder": encode.stats()}
    info = records["encode"]["result"]
    before = stamp(path)
    if (
        stage != "fit" or before[2] != info["bytes"] or before[2] != plan["bytes_on_disk"]
        or digest(path) != info["sha256"]
    ):
        raise ValueError("Training feature lineage mismatch")
    from scripts import v6_grounded_step_fit as fit

    guard()
    with path.open("rb", buffering=0) as stream:
        values, diagnostics = fit.train(rows, views, features.Packed(stream, views), guard)
    if stamp(path) != before:
        raise ValueError("Training file was replaced during fit")
    return save_packet(ARTIFACT[stage], values) | {"diagnostic": diagnostics}


def public(identity):
    from scripts import v6_grounded_step_references as references

    path = store.local(PUBLIC)
    if path.stat().st_size > step.COUNT * 8192:
        raise ValueError("Oversize public panel")
    raw = path.read_bytes()
    if step.digest(raw) != identity["public"]:
        raise ValueError("Changed P84 public panel")
    return references.panels(step.public(raw))


def forecasts(stage, panels, records, guard):
    from scripts import v6_grounded_step_references as references

    first = REPEAT.get(stage, stage)
    if first == "references":
        values, costs = references.forecast(panels, guard)
    elif first == "predict":
        fitted = read_packet(ARTIFACT["fit"], records["fit"]["result"])
        values, costs = references.predict(panels, fitted, guard)
    else:
        raise ValueError("Unknown blind stage")
    output = capture.unpack(values, panels, first == "references")
    guard()
    if first == "predict":
        previous = capture.unpack(read_packet(ARTIFACT["references"], records["references"]["result"]), panels, True)
        for name in output:
            capture.check_alignment(output[name], previous[name])
    if first == stage:
        return save_packet(ARTIFACT[first], values) | {"measurements": costs}
    saved = records[first]["result"]
    original = read_packet(ARTIFACT[first], saved)
    if (
        store.fingerprint(values) != saved["arrays"] or set(original) != set(values)
        or any(not np.array_equal(arr, original[k]) for k, arr in values.items())
    ):
        raise ValueError("Blind replay changed an output, path, candidate, index or margin")
    return {k: saved[k] for k in ("sha256", "arrays", "fields", "bytes")} | {
        "verified": True, "repeated": first, "measurements": costs,
    }


def release(identity, records):
    for stage in REPEAT:
        verify_proof(records, stage)
        if records[stage] != committed(store.local(RECEIPT[stage])):
            raise ValueError("Both verification receipts must be committed before key access")
    path = store.local(KEY)
    if path.stat().st_size > step.COUNT * 4096:
        raise ValueError("Oversize held key")
    raw = path.read_bytes()
    if step.digest(raw) != identity["key"]:
        raise ValueError("Held key changed after preregistration")
    return raw


def evaluate(identity, panels, records, guard):
    from scripts import v6_delivery_reply_inputs as previous
    from scripts import v6_grounded_step_references as references

    groups = {}
    for k in ("references", "predict"):
        packed = read_packet(ARTIFACT[k], records[k]["result"])
        groups[k] = capture.unpack(packed, panels, k == "references")
    main, baseline = groups["predict"], groups["references"]
    for name in panels:
        capture.check_alignment(main[name], baseline[name])
    guard()
    private = release(identity, records)
    from scripts import v6_grounded_step_legacy as legacy
    from scripts import v6_grounded_step_score as score

    state, _ = references.frozen_surface()
    codec = previous.tokenizer()
    fresh = score.evaluate(panels["held"], main["held"], baseline["held"], state.decoder, private, codec, guard)
    historical = legacy.evaluate(panels, main, baseline, state.decoder, codec, guard)
    return {"prospective": fresh, "legacy": historical, "promotion": False, "deployment": False}


def execute(stage, start):
    if stage not in STAGES:
        raise ValueError("Unknown P84 stage")
    guard = Budget(start)
    guard()
    identity = registration()
    records, chain, guard.prior = history(stage, identity)
    guard()
    if stage == "preflight":
        features.assets()
        return {"identity": identity, "cost": guard(), "promotion": False}
    if stage != "replay":
        targets = set(STAGES[STAGES.index(stage):])
        store.unused(*(path for k, path in (*RECEIPT.items(), *ARTIFACT.items()) if k in targets))
    if stage in ("plan-memory", "encode", "fit"):
        result = training(stage, records, guard)
    else:
        panels = public(identity)
        guard()
        if stage in ("score", "replay"):
            result = evaluate(identity, panels, records, guard)
        else:
            result = forecasts(stage, panels, records, guard)
    if registration() != identity or history(stage, identity)[1] != chain:
        raise ValueError("Sources or stage records changed during execution")
    if stage == "replay":
        if step.canonical(result) != step.canonical(records["score"]["result"]):
            raise ValueError("P84 score changed after sealing")
        return {"reproduced": True, "score": chain["score"], "cost": guard(), "promotion": False}
    record = {
        "stage": stage, "identity": identity, "parents": chain, "result": result,
        "cost": guard(), "promotion": False, "deployment": False,
    }
    store.publish(RECEIPT[stage], record)
    return {"receipt": str(RECEIPT[stage]), "sha256": digest(RECEIPT[stage]), "cost": guard(), "promotion": False}


def main(argv=None):
    cli = argparse.ArgumentParser()
    commands = cli.add_mutually_exclusive_group(required=True)
    for stage in STAGES:
        commands.add_argument("--" + stage, dest="stage", action="store_const", const=stage)
    args = cli.parse_args(argv)
    print(json.dumps(execute(args.stage, START), allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
