import argparse
import hashlib
import json
import math
import os
import platform
import struct
import subprocess
import time
from pathlib import Path

if __name__ == "__main__":
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[variable] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch

from scripts import run_v6_rule_transfer as job
from scripts import v6_fast_rule as fast
from scripts import v6_fast_rule_timing as timing
from scripts import v6_reversal_inputs as chat
from scripts import v6_rule_transfer_data as data
from scripts import v6_rule_transfer_report as original
from scripts.v6_cache import digest
from scripts.v6_prosem import committed


WORK = Path("out/decode/fast_rule")
LOCK = Path("experiments/decode/fast_rule")
PACK = LOCK / "pack.json"
PAIRED = LOCK / "paired.json"
COMPACT = WORK / "compact.pt"
ATTEMPT = WORK / "attempt.json"
RAW = WORK / "timing.json"
BACKBONE = job.ROOT / "backbone" / fast.REVISION
SHARD = "model.safetensors-00001-of-00001.safetensors"
INDEX = "model.safetensors.index.json"
EMBEDDING = "model.language_model.embed_tokens.weight"
SHARD_SHA = "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696"
INDEX_SHA = "d8a08838a613b025eb7952ed9db11696213e57e76a375661ef5c12f9dd5dcf4e"
PRED_SHA = "a48832e75c7445f68bfbc1e54d29938920371043fb92011e0324d4629c1d47bf"
PLAN_SHA = "e238b45c233b77a671e58f2ba0358a5659398d9f671e2a4292383ba6efcf7a76"
STRIDE_SHA = "0917803f3c1e674b0bdd16ed4963616ec31aea88db22201226b3c1eff261a165"
WIDTHS = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "Duplicate JSON key")
    return obj


def read(path):
    require(path.is_file() and not path.is_symlink(), f"Missing or redirected {path.name}")
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def create(path, value):
    encoded = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        f.write(encoded)


def checked(path, expected):
    require(path.is_file() and not path.is_symlink() and digest(path) == expected, f"Changed {path.name}")
    return expected


def layout(index, header, total):
    names = index["weight_map"]
    require(
        set(names) == set(header) - {"__metadata__"} and set(names.values()) == {SHARD}
        and EMBEDDING in names and index["metadata"]["total_size"] == total,
        "Inconsistent safetensors index",
    )
    ranges = []
    for name in names:
        entry = header[name]
        shape, offsets, dtype = entry["shape"], entry["data_offsets"], entry["dtype"]
        require(
            dtype in WIDTHS and isinstance(shape, list) and all(type(n) is int and n > 0 for n in shape)
            and isinstance(offsets, list) and len(offsets) == 2
            and all(type(n) is int and 0 <= n <= total for n in offsets)
            and offsets[1] - offsets[0] == math.prod(shape) * WIDTHS[dtype],
            "Invalid safetensors field",
        )
        ranges.append(offsets)
    end = 0
    for start, stop in sorted(ranges):
        require(start == end, "Gap or overlap in safetensors offsets")
        end = stop
    target = header[EMBEDDING]
    require(
        end == total and target["dtype"] == "BF16" and target["shape"] == [fast.VOCAB, fast.rule.EMBED],
        "Invalid Qwen embedding layout",
    )
    return target


def selected_rows(stream, index, token_ids, expected_sha, size):
    before = os.fstat(stream.fileno())
    require(before.st_size == size and stream.tell() == 0, "Unexpected shard size or start")
    require(hashlib.file_digest(stream, "sha256").hexdigest() == expected_sha, "Wrong checkpoint digest")

    def fetch(count, offset):
        chunk = os.pread(stream.fileno(), count, offset)
        require(len(chunk) == count, "Short checkpoint read")
        return chunk

    length = struct.unpack("<Q", fetch(8, 0))[0]
    require(0 < length <= 4 * 2**20 and length % 8 == 0 and length + 8 < size, "Bad header size")
    header = json.loads(fetch(length, 8), object_pairs_hook=unique)
    target = layout(index, header, size - 8 - length)
    require(
        token_ids.ndim == 1 and token_ids.dtype == torch.int64 and token_ids.device.type == "cpu"
        and 0 < len(token_ids) < fast.VOCAB and token_ids[0] >= 0 and token_ids[-1] < fast.VOCAB
        and (token_ids[1:] > token_ids[:-1]).all(),
        "Bad compact row selection",
    )
    base = 8 + length + target["data_offsets"][0]
    width = fast.rule.EMBED * 2
    raw = bytearray()
    for number in token_ids.tolist():
        raw.extend(fetch(width, base + number * width))
    after = os.fstat(stream.fileno())
    require(
        (before.st_size, before.st_mtime_ns, before.st_ctime_ns)
        == (after.st_size, after.st_mtime_ns, after.st_ctime_ns),
        "Checkpoint changed during extraction",
    )
    rows = torch.frombuffer(raw, dtype=torch.bfloat16).view(len(token_ids), fast.rule.EMBED).half()
    require(rows.isfinite().all(), "Nonfinite selected embedding")
    return rows, {
        "tensor": EMBEDDING, "layout": target, "header_bytes": length, "tensor_count": len(index["weight_map"]),
        "shard_bytes": size, "shard_sha256": expected_sha, "selected_bytes": len(raw),
        "selected_rows": len(token_ids), "selected_bf16_sha256": hashlib.sha256(raw).hexdigest(),
        "offset_in_file": base, "row_bytes": width, "packed_dtype": "float16",
    }


def extract(ids):
    index, shard = BACKBONE / INDEX, BACKBONE / SHARD
    require(not BACKBONE.is_symlink() and index.stat().st_size == 50900, "Wrong index location or size")
    checked(index, INDEX_SHA)
    require(not shard.is_symlink() and shard.is_file(), "Redirected checkpoint")
    with shard.open("rb", buffering=0) as stream:
        rows, info = selected_rows(stream, read(index), ids, SHARD_SHA, 1746942600)
    return rows, info | {"index_sha256": INDEX_SHA, "revision": fast.REVISION}


def sources():
    plan, stride = LOCK / "plan.json", LOCK / "stride.json"
    require(committed(plan) == PLAN_SHA and committed(stride) == STRIDE_SHA, "Changed D33 registration")
    revision = read(stride)
    pins = read(plan)["git_blobs"]
    path = revision["path"]
    require(pins[path] == revision["previous_git_blob"], "Broken stride revision")
    pins[path] = revision["corrected_git_blob"]
    checked(Path(path), revision["corrected_sha256"])
    blobs = subprocess.check_output(["git", "hash-object", "--", *pins], text=True).splitlines()
    require(blobs == list(pins.values()), "Changed D33 dependency")
    return {
        "plan": PLAN_SHA, "stride": STRIDE_SHA, "git_blobs": pins,
        "controller": committed(Path("scripts/v6_fast_rule_report.py")),
        "controller_tests": committed(Path("tests/test_v6_fast_rule_report.py")),
    }


def p44():
    require(committed(job.PRED) == PRED_SHA, "Changed e9426e02 predictions receipt")
    pred = read(job.PRED)
    record = pred["record"]
    folder = job.folder(pred["job"])
    require(
        not folder.is_symlink() and read(folder / "complete.json") == record
        and record["job"] == pred["job"] and record["device"] == "Tesla T4"
        and record["unchanged"] is True and record["replay"] is True
        and record["model_sha"] == job.BASE and record["seeds"] == original.SEEDS
        and record["seeds"][0] == fast.SEED,
        "Mismatched P44 completion",
    )
    original.training(record["training"])
    checked(folder / "source.json", record["source"])
    meta = read(folder / "source.json")
    require(
        meta == job.header(meta["experiment"], meta["reader"], meta["files"], meta["timing"])
        and meta["experiment"]["backbone"]["revision"] == fast.REVISION
        and record["row_order"]["original"] == meta["files"]["original.npz"]
        and set(record["outputs"]) == {"outputs.npz", "reader.pt", "timing.json"},
        "Mismatched P44 signature",
    )
    for name, sha in record["outputs"].items():
        checked(folder / name, sha)
    inputs = job.PLAN.with_name("rule_transfer_inputs.json")
    require(committed(inputs) == job.SEALED, "P44 input seal changed")
    seal = read(inputs)
    for name, sha in seal["sources"].items():
        checked(Path(name), sha)
    require(chat.assets()[0] == seal["tokenizer"], "Changed P44 tokenizer")
    path = job.ROOT / "original.npz"
    sha = checked(path, record["row_order"]["original"])
    with np.load(path, allow_pickle=False) as z:
        table = dict(z)
    ids = fast.vocabulary(table)
    require(
        table["ids"].shape == (timing.ROWS, timing.WIDTH)
        and seal["tables"]["original"]["sha"] == sha,
        "Wrong blind population",
    )
    with np.load(folder / "outputs.npz", allow_pickle=False) as z:
        scores = dict(z)
    original.validate(scores)
    info = {
        "receipt_commit": "e9426e021c3f8402aae7485c4c7d998beade7be6", "receipt_sha256": PRED_SHA,
        "job": pred["job"], "source": record["source"], "complete": digest(folder / "complete.json"),
        "outputs": record["outputs"], "model_sha": record["model_sha"], "input_seal": job.SEALED,
        "tokenizer": seal["tokenizer"], "original": sha, "rows": len(table["ids"]),
        "arm": "reader", "seed_index": 0, "seed": fast.SEED, "device": record["device"],
        "torch": record["torch"], "batch": 64, "cue_substitution": False,
    }
    return info, table, ids, scores["reader"][0]


def materialize(info, ids):
    checkpoint = job.folder(info["job"]) / "reader.pt"
    panel = torch.load(checkpoint, weights_only=True, map_location="cpu")
    require(
        set(panel) == {"reader", "shuffled"}
        and all(type(arm) is list and len(arm) == len(original.SEEDS) for arm in panel.values()),
        "Wrong P44 state panel",
    )
    state = panel["reader"][0]
    del panel
    rows, metadata = extract(ids)
    sha = fast.compact_digest(ids, rows, state)
    fast.rule.RuleReader.restore(state)
    return {"ids": ids, "rows": rows, "state": state}, metadata, sha


def retrieve(seal, ids):
    checked(COMPACT, seal["compact_sha256"])
    payload = torch.load(COMPACT, weights_only=True, map_location="cpu")
    require(
        set(payload) == {"ids", "rows", "state"} and torch.equal(payload["ids"], ids)
        and COMPACT.stat().st_size == seal["compact_bytes"]
        and fast.compact_digest(payload["ids"], payload["rows"], payload["state"]) == seal["binding"],
        "Compact artifact does not match the observed vocabulary and reader",
    )
    return payload


def pack():
    require(not PACK.exists() and not COMPACT.exists(), "Existing D33 package")
    start = time.perf_counter_ns()
    pins = sources()
    info, _, ids, _ = p44()
    payload, metadata, sha = materialize(info, ids)
    WORK.mkdir(parents=True, exist_ok=True)
    with COMPACT.open("xb") as f:
        torch.save(payload, f)
    seal = {
        "study": "D33", "sources": pins, "P44": info, "checkpoint": metadata, "binding": sha,
        "compact_sha256": digest(COMPACT), "compact_bytes": COMPACT.stat().st_size,
        "closed_vocabulary": True, "promotion": False,
    }
    retrieve(seal, ids)
    seal["packaging_ns"] = time.perf_counter_ns() - start
    create(PACK, seal)
    return seal


def validate_pair(row, index, table):
    require(
        row["index"] == index and row["order"] == ("AB" if index % 2 == 0 else "BA")
        and row["prompt_tokens"] == int((table["ids"][index] >= 0).sum())
        and row["turn_width"] == int(max(table[k][index].sum() for k in ("prior", "current"))),
        "Unexpected pair or row order",
    )
    for arm, stage in (("A", "inputs"), ("B", "gather")):
        total, token, post, remap, prep, reader = (
            row[arm + key + "_ns"]
            for key in ("", "_tokenize", "_post_tokenize", "_validate_remap", "_" + stage, "_reader")
        )
        margin = row[arm + "_logit"]
        require(
            all(type(ns) is int and ns >= 0 for ns in (total, token, post, remap, prep, reader))
            and token > 0 and reader > 0 and token + post == total and remap + prep + reader == post
            and type(margin) is float and math.isfinite(margin) and float(np.float32(margin)) == margin
            and row[arm + "_ask"] is (margin > 0),
            "Bad stage accounting or action",
        )
    require(
        row["action_match"] is (row["A_ask"] == row["B_ask"])
        and row["abs_logit_delta"] == abs(row["A_logit"] - row["B_logit"]),
        "Incorrect paired delta",
    )


def audit(raw, policy, table):
    rows, warmup = raw["rows"], raw["warmup"]
    ok = raw["status"] == "passed"
    require(
        raw["study"] == "D33" and raw["reader_seed"] == fast.SEED
        and len(rows) <= timing.ROWS and len(warmup) <= len(timing.WARMUP)
        and raw["summary"] == timing._summary(rows),
        "Timing summary mismatch",
    )
    for group, indices in ((rows, range(timing.ROWS)), (warmup, timing.WARMUP)):
        for n, row in enumerate(group):
            if not ok and n == len(group) - 1 and "action_match" not in row:
                continue
            validate_pair(row, indices[n], table)
            if ok or n != len(group) - 1:
                require(row["action_match"] and row["abs_logit_delta"] == 0, "Lost exact CPU parity")
    if not ok:
        require(
            raw["status"] in ("parity_failed", "error") and raw["failures"]
            and raw["first_failure"] == raw["failures"][0] and raw["first_failure"]["status"] == raw["status"]
            and raw["parity_pass"] is False and raw["speedup"] is False,
            "Unsubstantiated timing failure",
        )
        return False
    env, start = raw["environment"], raw["startup"]
    guards = {key: {"A": True, "B": True} for key in ("unknown", "padding", "span", "cue", "extra")}
    require(
        not raw["failures"] and raw["first_failure"] is None and raw["parity_pass"] is True
        and len(rows) == raw["parser_rows"] == timing.ROWS and len(warmup) == len(timing.WARMUP)
        and raw["identity"] == {"before": policy.sha256, "after": policy.sha256}
        and raw["storage_bytes"] == policy.storage_bytes and raw["guards"] == guards
        and env["threads"] == env["interop_threads"] == env["timed_batch"] == 1
        and env["embedding"] == "float16" and env["activation"] == "float32"
        and env["sequence_width"] == timing.WIDTH and env["batch_limit"] == fast.BATCH,
        "Invalid timing panel or execution environment",
    )
    require(
        start["first_call_ns"] == {k: warmup[0][k + "_ns"] for k in "AB"}
        and all(
            type(start[k + "_ns"]) is int and start[k + "_ns"] > 0
            for k in ("retrieval", "tokenizer_load", "bind", "preflight", "first_tokenize", "full_parser_check", "guard")
        ) and all(
            type(raw["timing"][k]) is int and raw["timing"][k] > 0
            for k in ("process_cpu_ns", "loop_wall_ns", "exit_verify_ns")
        )
        and raw["timing"]["loop_wall_ns"] >= sum(r["A_ns"] + r["B_ns"] for r in rows),
        "Invalid startup or loop clocks",
    )
    summary = raw["summary"]
    faster = (
        summary["wall"]["median_A_over_B"] > 1
        and summary["B_ms"]["p95"] <= summary["A_ms"]["p95"]
        and summary["B_ms"]["sum"] < summary["A_ms"]["sum"]
    )
    require(raw["speedup"] is faster, "Incorrect registered relative speed decision")
    return faster


def drift(rows, reference):
    require(
        reference.shape == (timing.ROWS,) and reference.dtype == np.float32 and np.isfinite(reference).all(),
        "Wrong T4 seed-zero score panel",
    )
    result = {}
    for arm in "AB":
        logits = [r[arm + "_logit"] for r in rows if "action_match" in r]
        delta = [abs(x - float(y)) for x, y in zip(logits, reference)]
        flips = [i for i, (x, y) in enumerate(zip(logits, reference)) if (x > 0) != (y > 0)]
        result[arm] = {
            "compared": len(logits), "exact_logits": delta.count(0.0),
            "abs_logit_delta": timing._stats(delta),
            "mean_abs_logit_delta": math.fsum(delta) / len(delta) if delta else None,
            "action_mismatches": len(flips), "first_mismatch_index": flips[0] if flips else None,
        }
    return result


def aggregate(raw, policy, table, reference, stamp):
    speed = audit(raw, policy, table)
    comparison = drift(raw["rows"], reference)
    actions = all(x["compared"] == timing.ROWS and x["action_mismatches"] == 0 for x in comparison.values())
    return {
        **stamp, "timing_sha256": digest(RAW), "attempt_sha256": digest(ATTEMPT),
        "measurement": {k: v for k, v in raw.items() if k not in ("rows", "warmup")},
        "P44_T4_batch64_vs_CPU_batch1": comparison,
        "same_host_exact": raw["parity_pass"], "P44_action_parity": actions,
        "relative_speed_pass": speed, "all_checks_and_speed": actions and speed,
        "promotion": False, "scope": "closed_vocabulary_single_request_raw_observed_cue",
    }


def replay(raw, policy, table, prompts, tokenizer):
    timing._match(timing._pack(prompts, tokenizer), table)
    checks = {}
    timing._guards(policy, {k: v[:1] for k, v in table.items()}, checks)
    require(checks == raw["guards"], "Changed rejection controls")
    for group in (raw["warmup"], raw["rows"]):
        for row in group:
            i = row["index"]
            parsed = timing._pack((prompts[i],), tokenizer)
            timing._match(parsed, {k: v[i:i + 1] for k, v in table.items()})
            for arm in row["order"]:
                if arm + "_logit" in row:
                    score = policy.eager(parsed) if arm == "A" else policy(parsed)
                    require(
                        score.dtype == torch.float32 and score.shape == (1,)
                        and score.item() == row[arm + "_logit"] and (score.item() > 0) is row[arm + "_ask"],
                        f"Changed untimed score at {i} in {arm}",
                    )
    require(policy.verify() == policy.sha256, "Changed replay identity")


def run(verify):
    if not verify:
        require(not any(p.exists() for p in (PAIRED, ATTEMPT, RAW)), "D33 attempt already reserved")
    stamp = {"study": "D33", "pack_sha256": committed(PACK)}
    seal = read(PACK)
    require(
        seal["study"] == "D33" and seal["sources"] == sources()
        and seal["closed_vocabulary"] is True and seal["promotion"] is False
        and type(seal["packaging_ns"]) is int and seal["packaging_ns"] > 0,
        "Unsealed D33 package",
    )
    info, table, ids, reference = p44()
    require(info == seal["P44"], "Changed P44 input or result")
    checkpoint = seal["checkpoint"]
    require(
        checkpoint["revision"] == fast.REVISION and checkpoint["shard_sha256"] == SHARD_SHA
        and checkpoint["index_sha256"] == INDEX_SHA and checkpoint["tensor"] == EMBEDDING
        and checkpoint["selected_rows"] == len(ids) and checkpoint["packed_dtype"] == "float16"
        and checkpoint["layout"]["shape"] == [fast.VOCAB, fast.rule.EMBED]
        and checkpoint["layout"]["dtype"] == "BF16",
        "Changed checkpoint seal",
    )
    if verify:
        require(read(ATTEMPT) == stamp, "Different attempt seal")
        _, metadata, binding = materialize(info, ids)
        require(metadata == seal["checkpoint"] and binding == seal["binding"], "Wrong selected source rows")
        payload = retrieve(seal, ids)
        tokenizer = chat.tokenizer()
    else:
        create(ATTEMPT, stamp)
        start = time.perf_counter_ns()
        payload = retrieve(seal, ids)
        retrieval_ns = time.perf_counter_ns() - start
        start = time.perf_counter_ns()
        tokenizer = chat.tokenizer()
        tokenizer_load_ns = time.perf_counter_ns() - start
    policy = fast.FastRule(payload["ids"], payload["rows"], payload["state"], expected_sha256=seal["binding"])
    require(policy.covers_exactly(table), "Wrong closed vocabulary")
    prompts = data.blind()
    if verify:
        raw = read(RAW)
        report = aggregate(raw, policy, table, reference, stamp)
        require(report == read(PAIRED), "Different aggregate, raw timings or decisions")
        replay(raw, policy, table, prompts, tokenizer)
    else:
        raw = timing.measure(
            policy, table, prompts, tokenizer, retrieval_ns=retrieval_ns, tokenizer_load_ns=tokenizer_load_ns,
        )
        create(RAW, raw)
        report = aggregate(raw, policy, table, reference, stamp)
        create(PAIRED, report)
    return report


def main():
    cli = argparse.ArgumentParser()
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--pack", action="store_true")
    action.add_argument("--time", action="store_true")
    action.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    require(
        platform.system() == "Darwin" and platform.machine() == "arm64"
        and torch.get_num_threads() == torch.get_num_interop_threads() == 1
        and os.environ.get("TOKENIZERS_PARALLELISM") == "false",
        "Expected a single-threaded Apple Silicon CPU process",
    )
    if args.pack:
        seal = pack()
        print(PACK, digest(PACK), seal["checkpoint"]["selected_rows"], seal["compact_bytes"])
        return
    report = run(args.verify)
    print("verified" if args.verify else "measured", PAIRED, digest(PAIRED))
    print(json.dumps({k: report[k] for k in (
        "same_host_exact", "P44_action_parity", "relative_speed_pass", "all_checks_and_speed",
        "P44_T4_batch64_vs_CPU_batch1", "promotion",
    )}, allow_nan=False))
    if not report["same_host_exact"] or not report["P44_action_parity"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
