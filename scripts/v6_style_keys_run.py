from __future__ import annotations

import argparse
import os
import resource
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter


THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
if __name__ == "__main__":
    for key in THREADS:
        os.environ[key] = "1"

import numpy as np
import scipy

from scripts import v6_style_keys as model
from scripts import v6_style_keys_data as data
from scripts.reasoning_direct_store import (
    ROOT, committed, digest, encode, file_hash, parse, read, require, save, sha, timestamp,
)
from scripts.reasoning_styletalk_model import Words


PLAN = ROOT / "experiments/encoder_v6/style_keys_plan.json"
MANIFEST = PLAN.with_name("style_keys_sources.json")
PROTOCOL = "accbdbc5a182790fcc12b3137212285bfc23ae9a680779807d59d02874963417"
LOCAL = ROOT / "out/encoder_v6/style_keys"
STAGES = ("prepare", "fit", "predict", "score", "replay")
BANKS = {"prepare": ("train", "blind"), "fit": ("state",), "predict": ("predictions",), "score": (), "replay": ()}
LIMIT = 600 * 2**20


def peak():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


def path(stage):
    require(stage in STAGES, "unknown_stage")
    return PLAN.with_name("style_keys_" + stage + ".json")


def pinned(source):
    require(source.resolve(strict=True) == source and source.is_file(), "pinned_path")
    committed(source)
    return file_hash(source)


def preflight():
    from scripts.v6_style_keys_score import GATE

    require(pinned(PLAN) == PROTOCOL, "preregistration")
    spec = read(PLAN)
    stamp = pinned(MANIFEST)
    sources = {src: pinned(ROOT / src) for src in spec["sources"]}
    require(read(MANIFEST) == {"study": "P80", "plan": PROTOCOL, "sources": sources}, "changed_code")
    require({src: pinned(ROOT / src) for src in spec["pins"]} == spec["pins"], "changed_upstream")
    require(spec["study"] == "P80" and spec["version"] == 1 and not spec["promotion"] and not spec["deployment"]
            and spec["operation"]["stages"] == list(STAGES) and spec["operation"]["threads"] == 1
            and spec["operation"]["peak_limit_mib"] * 2**20 == LIMIT
            and spec["readout"]["blind"] == list(model.ARMS)
            and spec["readout"]["postseal"] == [*model.ORACLES, "within_emotion", "pair_swap",
                                                "other_context", "other_context_soft"]
            and spec["analysis"]["gate"]["both_lower95_above_zero_vs"] == list(GATE), "design_mismatch")
    return spec, {
        "plan": PROTOCOL, "manifest": stamp, "python": sys.version,
        "numpy": np.__version__, "scipy": scipy.__version__, "receipts": {},
    }


def registration(stage):
    spec, binding = preflight()
    reports = {}
    for previous in STAGES[:STAGES.index(stage)]:
        earlier = path(previous)
        locked = pinned(earlier)
        record = read(earlier)
        require(record["study"] == "P80" and record["stage"] == previous and record["binding"] == binding
                and record["promotion"] is False and record["deployment"] is False
                and set(record["archives"]) == set(BANKS[previous])
                and 0 < record["peak_rss_bytes"] <= LIMIT and 0 < record["seconds"] < float("inf")
                and file_hash(earlier) == locked, "changed_stage")
        reports[previous] = record
        binding["receipts"][previous] = locked
    return spec, binding, reports


def pack(obj):
    return np.frombuffer(encode(obj), np.uint8)


def serialize(queries):
    return {
        "inputs": pack([[key, w.history, w.current] for key, w in zip(queries.ids, queries.words, strict=True)]),
        "audio": queries.audio, "valid": queries.valid,
    }


def unpack(arrays):
    require(set(arrays) == {"inputs", "audio", "valid"} and arrays["inputs"].dtype == np.uint8, "query_fields")
    rows = parse(arrays["inputs"].tobytes())
    return data.Queries(tuple(k for k, _, _ in rows), tuple(Words(h, c) for _, h, c in rows),
                        arrays["audio"], arrays["valid"])


def serialize_training(training):
    return serialize(training.queries) | {
        "roots": pack(training.roots), "responses": pack(training.replies), "styles": training.styles,
    }


def unpack_training(arrays):
    queries = unpack({k: v for k, v in arrays.items() if k not in ("roots", "responses", "styles")})
    return data.Training(queries, tuple(parse(arrays["roots"].tobytes())),
                         tuple(parse(arrays["responses"].tobytes())), arrays["styles"])


def numeric_digest(arrays):
    stamps = {}
    for name, x in arrays.items():
        require(name.isidentifier() and name != "binding" and isinstance(x, np.ndarray)
                and x.dtype.kind in "biuf" and np.isfinite(x).all(), "archive_shape")
        stamps[name] = [x.dtype.str, list(x.shape), sha(np.ascontiguousarray(x).tobytes())]
    return digest(stamps)


def archive(name):
    require(any(name in values for values in BANKS.values()), "unknown_bank")
    require(LOCAL.resolve() == LOCAL, "archive_path")
    return LOCAL / (name + ".npz")


def sealed(name, record):
    target = archive(name)
    proof = record["archives"][name]
    require(target.resolve(strict=True) == target and target.is_file() and target.stat().st_nlink == 1
            and target.stat().st_size == proof["bytes"] and file_hash(target) == proof["sha256"], "bank_identity")
    with np.load(target, allow_pickle=False) as bank:
        require(len(bank.files) == len(set(bank.files))
                and np.array_equal(bank["binding"], pack(record["binding"] | {"bank": name})), "bank_binding")
        values = {key: bank[key] for key in bank.files if key != "binding"}
    require(numeric_digest(values) == proof["digest"], "bank_digest")
    return values


def persist(name, arrays, binding):
    target = archive(name)
    target.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
    require(not target.parent.stat().st_mode & 0o077 and not target.is_symlink() and not target.exists(), "new_archive")
    fingerprint = numeric_digest(arrays)
    with NamedTemporaryFile(dir=target.parent) as temp:
        np.savez(temp, binding=pack(binding | {"bank": name}), **arrays)
        temp.flush()
        os.fsync(temp.fileno())
        os.link(temp.name, target)
    proof = {"sha256": file_hash(target), "digest": fingerprint, "bytes": target.stat().st_size}
    sealed(name, {"binding": binding, "archives": {name: proof}})
    return proof


def aligned(train, blind, audit, record):
    require(audit == record["audit"] and numeric_digest(serialize_training(train)) == record["archives"]["train"]["digest"]
            and numeric_digest(serialize(blind)) == record["archives"]["blind"]["digest"], "changed_split")


def forecast(state, blind):
    output = model.predict(state, blind)
    require(set(output) == set(model.ARMS) | {"posterior"}
            and all(output[k].shape == (len(blind.ids), len(state["reply_idf"])) for k in model.ARMS),
            "prediction_coverage")
    return output | {"order": pack(blind.ids)}


def join(spec, records, state, predictions):
    from scripts.v6_style_keys_score import score

    require(records["predict"]["audit"]["blind"] is True, "forecast_required")
    train, blind, audit, truth = data.prepare(spec, reveal=True)
    aligned(train, blind, audit, records["prepare"])
    require(np.array_equal(predictions["order"], pack(blind.ids)), "forecast_order")
    return score(state, train, blind, truth, {k: v for k, v in predictions.items() if k != "order"})


def replay(spec, records):
    train, blind, audit, truth = data.prepare(spec)
    require(truth is None, "early_key")
    aligned(train, blind, audit, records["prepare"])
    state, fit_audit = model.fit(train)
    require(fit_audit == records["fit"]["audit"]
            and numeric_digest(state) == records["fit"]["archives"]["state"]["digest"], "fit_replay")
    predictions = forecast(state, blind)
    require(numeric_digest(predictions) == records["predict"]["archives"]["predictions"]["digest"], "prediction_replay")
    result = join(spec, records, state, predictions)
    require(result == records["score"]["audit"], "score_replay")
    return {"split": True, "fit": True, "blind": True, "score": True, "score_sha256": digest(result)}


def execute(stage, spec, binding, records):
    if stage == "prepare":
        train, blind, audit, truth = data.prepare(spec)
        require(truth is None, "early_answers")
        return audit, {
            "train": persist("train", serialize_training(train), binding),
            "blind": persist("blind", serialize(blind), binding),
        }
    if stage == "fit":
        train = unpack_training(sealed("train", records["prepare"]))
        state, audit = model.fit(train)
        return audit, {"state": persist("state", state, binding)}
    if stage == "predict":
        state = sealed("state", records["fit"])
        blind = unpack(sealed("blind", records["prepare"]))
        start = perf_counter()
        predictions = forecast(state, blind)
        elapsed = perf_counter() - start
        audit = {"blind": True, "rows": len(blind.ids), "usable": int(blind.valid.sum()),
                 "arms": list(model.ARMS), "all_arms_batch_seconds": elapsed}
        return audit, {"predictions": persist("predictions", predictions, binding)}
    if stage == "score":
        predictions = sealed("predictions", records["predict"])
        state = sealed("state", records["fit"])
        return join(spec, records, state, predictions), {}
    require(stage == "replay", "invalid_stage")
    for record in records.values():
        for name in record["archives"]:
            sealed(name, record)
    return replay(spec, records), {}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("preflight", *STAGES))
    stage = parser.parse_args().stage
    require(all(os.environ[k] == "1" for k in THREADS), "threads")
    if stage == "preflight":
        _, binding = preflight()
        print(encode(binding).decode(), end="")
        return
    start = perf_counter()
    when = timestamp()
    spec, binding, reports = registration(stage)
    target = path(stage)
    require(not target.exists() and not target.is_symlink() and target.parent.resolve() == target.parent, "new_receipt")
    audit, archives = execute(stage, spec, binding, reports)
    require(registration(stage)[1] == binding and set(archives) == set(BANKS[stage]), "binding_drift")
    record = {
        "study": "P80", "stage": stage, "start": when, "end": timestamp(), "seconds": perf_counter() - start,
        "binding": binding, "archives": archives, "peak_rss_bytes": peak(), "audit": audit,
        "promotion": False, "deployment": False,
    }
    require(0 < record["peak_rss_bytes"] <= LIMIT, "peak_limit")
    save(target, record)
    print(stage, file_hash(target), record["seconds"], record["peak_rss_bytes"])


if __name__ == "__main__":
    main()
