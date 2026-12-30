from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

if __name__ == "__main__":
    for setting in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[setting] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np

from scripts import v6_reasoning_acts_store as store
from scripts import v6_reasoning_acts_text as worker
from scripts.v6_reasoning_acts_inputs import Recordings, digest
from scripts.v6_reasoning_acts_panel import check_export, panel, protocol
from scripts.v6_reasoning_acts_score import score as grade
from scripts.v6_reasoning_acts_score import validate_blind


ROOT = store.ROOT
TOKENIZER = store.PRIVATE / "qwen/0.8B" / worker.REVISION
public_prompts = worker.public_prompts


def capture(model, tokenizer):
    _, template = worker.tokenizer_files(TOKENIZER)
    return worker.capture(model, tokenizer, template)


def _export(root, expected=None):
    directory = store.local(root / "text")
    path = store.local(directory / "states.npz")
    receipt = store.local(directory / "complete.json")
    summary = json.loads(receipt.read_bytes())
    if (
        summary["source"] != worker.sha(worker.__file__) or summary["base"] != worker.BASE
        or summary["study"] != "P54" or summary["transformers"] != worker.VERSION
        or summary["replay"] is not True or summary["rows"] != 240 or summary["sha"] != worker.sha(path)
    ):
        raise ValueError("Unverified public text export")
    with np.load(path, allow_pickle=False) as archive:
        if len(archive.files) != len(set(archive.files)):
            raise ValueError("Repeated public fields")
        pack = dict(archive.items())
    worker.validate(pack)
    if summary["choices"] != pack["choices"].tolist() or worker.sha(path) != summary["sha"]:
        raise ValueError("Altered public bank")
    source = store.sources(public=True)
    if expected is not None and (
        expected["source"] != source or expected["export"] != summary
        or expected["receipt"] != worker.sha(receipt) or expected["arrays"] != digest(pack)
    ):
        raise ValueError("Public export differs from the committed lock")
    return pack, {
        "source": source, "export": summary, "arrays": digest(pack), "receipt": worker.sha(receipt)
    }


def text(root=ROOT):
    root = store.local(root)
    store.unused(root, "text")
    pack, receipt = _export(root)
    if check_export(pack, TOKENIZER) != receipt["export"]["tokens"]:
        raise ValueError("Unexpected public token count")
    return store.publish(root, "text", receipt)


def _acoustic(split):
    from scripts import v6_acts_audio as audio

    seal = audio.fingerprint(split)
    if not isinstance(seal, str) or not re.fullmatch("[a-f0-9]{64}", seal):
        raise ValueError("Expected committed capture fingerprint")
    data = Recordings(split, audio.bank(split))
    valid = int(data.valid.sum())
    return data, {
        "capture": seal, "arrays": digest(data.bank), "rows": data.count, "available": valid,
        "coverage": valid / data.count, "excluded_triplets": (data.count - valid) // 3,
        "reported_ids_with_data": len(np.unique(data.actor[data.valid])),
    }


def _fit_parent(root):
    from scripts import v6_reasoning_acts_fit as engine

    engine.cpu()
    stamp, header = store.sealed("text")
    pack, _ = _export(root, header)
    engine.readout(pack)
    binding = {
        "source": store.sources(), "text": stamp, "numpy": np.__version__,
        "torch": str(engine.torch.__version__), "threads": engine.torch.get_num_threads(),
    }
    return engine, pack, binding


def _job(root, name):
    return store.local(root / "fit" / f"{name}.npz")


def fit(root=ROOT, *, arm=None, seed=None):
    from scripts import v6_acts_audio as audio

    start = time.perf_counter()
    root = store.local(root)
    store.unused(root, "fit")
    cfg = protocol()["adapter"]
    if (
        (arm is not None and arm not in (*cfg["fits"], "cheap"))
        or (seed is not None and (seed not in cfg["seeds"] or arm == "cheap"))
    ):
        raise ValueError("Unregistered arm or seed")
    engine, pack, parent = _fit_parent(root)
    data, acoustic = _acoustic("train")
    labels = audio.targets("train")
    acts = data.join(labels)
    binding = {
        **parent, "train": acoustic, "targets": digest(labels), "valid": int(data.valid.sum())
    }
    cheap_file = _job(root, "cheap")
    if not cheap_file.exists():
        state, costs = engine.fit_cheap(data, acts)
        store.save(cheap_file, state, binding, {"routes": costs, "peak": store.peak_bytes()})
        del state
    cheap, cheap_report = store.load(cheap_file, binding)
    print("cheap", cheap_report["sha"], flush=True)
    proof = {**binding, "cheap": cheap_report["sha"]}
    jobs = {}
    for s in cfg["seeds"]:
        for name in cfg["fits"]:
            key = f"{name}_{s}"
            path = _job(root, key)
            if not path.exists() and arm in (None, name) and seed in (None, s):
                state, metrics = engine.fit_one(data, acts, pack, cheap["oof.full"], name, s)
                store.save(path, state, proof, {**metrics, "peak": store.peak_bytes()})
            if path.exists():
                _, item = store.load(path, proof)
                if (
                    item["arm"] != name or item["seed"] != s
                    or item["actions"] != binding["valid"] * 24 or not item["identity"] or not item["reload"]
                ):
                    raise ValueError("Invalid job proof")
                jobs[key] = item
                print(key, round(item["seconds"], 3), item["peak"], flush=True)
    total = len(cfg["fits"]) * len(cfg["seeds"])
    if len(jobs) != total:
        return {"pending": total - len(jobs)}
    for s in cfg["seeds"]:
        matches = {(row["initial"], row["schedule"]) for row in jobs.values() if row["seed"] == s}
        if len(matches) != 1:
            raise ValueError("Unpaired initialization or training order")
    if (
        len({r["initial"] for r in jobs.values()}) != len(cfg["seeds"])
        or store.sources() != parent["source"] or audio.fingerprint("train") != acoustic["capture"]
        or digest(data.bank) != acoustic["arrays"] or digest(labels) != binding["targets"]
    ):
        raise ValueError("Seed or training input drift")
    return store.publish(root, "fit", {
        "binding": binding, "cheap": cheap_report, "jobs": jobs, "last_invocation_s": time.perf_counter() - start,
        "fit_seconds": sum(job["seconds"] for job in jobs.values())
        + sum(route["seconds"] for route in cheap_report["routes"].values()),
    })


def predict(root=ROOT):
    from scripts import v6_acts_audio as audio

    start = time.perf_counter()
    root = store.local(root)
    store.unused(root, "predict")
    destination = store.local(root / "blind/predictions.npz")
    if destination.exists():
        raise FileExistsError("Predictions already written")
    fit_hash, fitted = store.sealed("fit")
    engine, pack, parent = _fit_parent(root)
    binding = fitted["binding"]
    if any(binding[k] != v for k, v in parent.items()) or binding["train"]["capture"] != audio.fingerprint("train"):
        raise ValueError("Different environment, inputs or source since fitting")
    cheap_sha = fitted["cheap"]["sha"]
    cheap, _ = store.load(_job(root, "cheap"), binding, cheap_sha)
    data, acoustic = _acoustic("held")
    if acoustic["capture"] != binding["train"]["capture"]:
        raise ValueError("Training and held features must share the P54C capture receipt")
    predicted = engine.predict_cheap(data, cheap)
    predicted["id"] = data.bank["id"]
    predicted["native_text"] = pack["native"][panel().rows[data.phrase - 1]]
    cfg = protocol()["adapter"]
    costs = {}
    for index, seed in enumerate(cfg["seeds"]):
        for name in cfg["fits"]:
            key = f"{name}_{seed}"
            tic = time.perf_counter()
            state, job = store.load(_job(root, key), {**binding, "cheap": cheap_sha}, fitted["jobs"][key]["sha"])
            if job != fitted["jobs"][key]:
                raise ValueError("Job receipt changed")
            values = engine.predict_one(data, pack, predicted["full"], state, name, seed)
            for k, array in values.items():
                if index == 0:
                    predicted[k] = np.full((len(cfg["seeds"]), *array.shape), np.nan, np.float32)
                predicted[k][index] = array
            costs[key] = time.perf_counter() - tic
    validate_blind(data, predicted)
    if (
        store.sources() != parent["source"] or audio.fingerprint("held") != acoustic["capture"]
        or acoustic["arrays"] != digest(data.bank)
    ):
        raise ValueError("Source or capture changed during blind prediction")
    proof = {"source": parent["source"], "fit": fit_hash, "train": binding["train"], "held": acoustic}
    store.save(destination, predicted, proof, {})
    return store.publish(root, "predict", {
        "binding": proof, "sha": worker.sha(destination), "blind": True,
        "valid": int(data.valid.sum()), "rows": data.count, "seconds": time.perf_counter() - start,
        "jobs_seconds": costs,
    })


def _blind(root):
    stamp, receipt = store.sealed("predict")
    fit_hash, trained = store.sealed("fit")
    binding = receipt["binding"]
    if (
        binding["source"] != store.sources() or binding["fit"] != fit_hash or receipt["blind"] is not True
        or binding["train"] != trained["binding"]["train"]
        or binding["train"]["capture"] != binding["held"]["capture"]
    ):
        raise ValueError("Broken prediction provenance")
    blind, _ = store.load(root / "blind/predictions.npz", binding, receipt["sha"])
    return blind, {"predict": stamp, **binding}


def score(root=ROOT):
    start = time.perf_counter()
    root = store.local(root)
    store.unused(root, "score")
    blind, proof = _blind(root)
    data, acoustic = _acoustic("held")
    if acoustic != proof["held"]:
        raise ValueError("Capture changed before scoring")
    validate_blind(data, blind)
    destination = store.local(root / "joined/key.npz")
    if not destination.exists():
        from scripts import v6_acts_audio as audio

        labels = audio.targets("held")
        native = audio.native("held")
        data.join(labels)
        data.native_complete(native)
        if digest(data.bank) != acoustic["arrays"] or audio.fingerprint("held") != acoustic["capture"]:
            raise ValueError("Capture changed at join")
        key = {
            **labels, "bank_id": data.bank["id"], "native": native, "valid": data.valid,
            "actor": data.actor, "phrase": data.phrase,
        }
        store.save(destination, key, proof, {})
    key, joined = store.load(destination, proof)
    acts = data.join({"id": key["id"], "act": key["act"]})
    for name in ("valid", "actor", "phrase", "id"):
        if not np.array_equal(key["bank_id" if name == "id" else name], data.bank[name]):
            raise ValueError("Held key misalignment")
    results = grade(data, blind, acts, key["native"])
    floor = store.scope()["minimum_coverage"]
    results["evidence"]["coverage_pass"] = all(proof[split]["coverage"] >= floor for split in ("train", "held"))
    if not results["evidence"]["coverage_pass"]:
        results["evidence"]["added_value"] = False
    return store.publish(root, "score", {
        "binding": proof, "key": joined["sha"], "results": results, "seconds": time.perf_counter() - start,
    })


def replay(root=ROOT):
    from scripts.v6_reasoning_acts_replay import reconcile

    start = time.perf_counter()
    root = store.local(root)
    store.unused(root, "replay")
    stamp, report = store.sealed("score")
    blind, proof = _blind(root)
    if report["binding"] != proof:
        raise ValueError("Changed score dependencies")
    key, _ = store.load(root / "joined/key.npz", proof, report["key"])
    checks = reconcile(blind, key, report["results"])
    return store.publish(root, "replay", {"score": stamp, "checks": checks, "seconds": time.perf_counter() - start})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=store.STAGES)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--arm", choices=["cheap", *protocol()["adapter"]["fits"]])
    parser.add_argument("--seed", type=int, choices=protocol()["adapter"]["seeds"])
    args = parser.parse_args()
    if args.stage == "fit":
        status = fit(args.root, arm=args.arm, seed=args.seed)
        if "pending" in status:
            print("pending", status["pending"])
    elif args.arm is not None or args.seed is not None:
        parser.error("Only fit accepts a subset of jobs")
    else:
        {"text": text, "predict": predict, "score": score, "replay": replay}[args.stage](args.root)


if __name__ == "__main__":
    main()
