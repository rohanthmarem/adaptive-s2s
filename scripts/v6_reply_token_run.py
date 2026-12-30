from __future__ import annotations

import argparse
import fcntl
import io
import math
import os
import resource
import signal
import sys
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS")
if __name__ == "__main__":
    for variable in THREADS:
        os.environ[variable] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    os.environ.update(MLX_ENABLE_TF32="0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")

import numpy as np
import scipy

from scripts import v6_reply_token as rt
from scripts import v6_reply_token_data as data
from scripts.reasoning_direct_store import (
    ROOT, committed, digest, encode, file_hash, parse, read, save, save_bytes, timestamp,
)
from scripts.v6_reply_token import check


PLAN = data.DIRECTORY / "reply_token_plan.json"
MANIFEST = data.DIRECTORY / "reply_token_sources.json"
PROTOCOL = "85bfb88ca7006581d8b86a019431ad1bcd812c2e0d7a431354c52eeec0af10d2"
LOCAL = ROOT / "out/encoder_v6/reply_token"
STAGES = ("train", "fit", "dev", "panel", "generate", "references", "teacher", "replay", "score")
CAPTURES = ("generate", "teacher", "replay")
BANKS = ("train", "fit", "dev", "panel", "references")
BUDGET = {"cpu": 5400, "mlx": 3000}
MIB = 2**20


def peak():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else 1024 * rss)


def path(stage):
    check(stage in STAGES, "stage")
    return PLAN.with_name("reply_token_" + stage + ".json")


def pinned(file):
    check(file.resolve(strict=True) == file and file.is_file(), "source_path")
    committed(file)
    return file_hash(file)


def preflight():
    check(Path.cwd() == ROOT and pinned(PLAN) == PROTOCOL, "protocol")
    spec = read(PLAN)
    pin = pinned(MANIFEST)
    manifest = read(MANIFEST)
    check(manifest["study"] == spec["study"] == "P83" and manifest["plan"] == PROTOCOL
          and set(spec["sources"]) == manifest["sources"].keys()
          and not spec["promotion"] and not spec["deployment"], "source_manifest")
    for group in (manifest["sources"], spec["pins"], manifest["dependencies"]):
        for name, stamp in group.items():
            source = ROOT / name
            check(source.is_relative_to(ROOT) and source.resolve(strict=True) == source
                  and pinned(source) == stamp, "source_lock")
    check(read(data.P80)["archives"]["train"] == spec["inputs"]["archive"], "training_lock")
    controls = spec["policy"]
    run = spec["operation"]
    check(tuple(spec["arms"]) == rt.ARMS and tuple(run["stages"]) == STAGES
          and tuple(run["replay_indices"]) == data.REPLAY and run["max_cpu_seconds"] == BUDGET["cpu"]
          and run["max_mlx_seconds"] == BUDGET["mlx"] and run["fit_mib"] == 600
          and run["preparation_mib"] == 1024 and spec["inputs"]["panel"]["count"] == data.SAMPLE
          and tuple(spec["acoustics"]["p40_map"]) == rt.MAP
          and spec["acoustics"]["axes"] == list(map(list, data.AXES))
          and controls["system"] == data.SYSTEM and controls["user"] == data.USER
          and controls["vocabulary"] == rt.VOCAB and controls["ordinary_below"] == rt.ORDINARY
          and controls["prompt_cap"] == rt.PROMPT and controls["first_positions"] == rt.LIMIT
          and controls["greedy_cap_including_stop"] == rt.GREEDY
          and controls["reference_cap_including_stop"] == rt.TEACHER
          and tuple(controls["stops"]) == rt.STOPS and controls["revision"] == data.prompt.REVISION,
          "registration")
    return {"plan": PROTOCOL, "sources": pin, "python": sys.version, "numpy": np.__version__,
            "scipy": scipy.__version__, "receipts": {}}


def registration(stage):
    binding, records = preflight(), {}
    for earlier in STAGES[:STAGES.index(stage)]:
        target = path(earlier)
        stamp = pinned(target)
        record = read(target)
        check(record["study"] == "P83" and record["stage"] == earlier and record["binding"] == binding
              and record["promotion"] is False and record["deployment"] is False and file_hash(target) == stamp,
              "receipt_chain")
        records[earlier] = record
        binding["receipts"][earlier] = stamp
    return binding, records


def directory(folder):
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    check(folder.resolve() == folder and folder.is_dir() and not folder.stat().st_mode & 0o077, "unsafe_folder")
    return folder


def private(file):
    check(file.resolve(strict=True) == file and file.is_file() and file.stat().st_nlink == 1
          and not file.stat().st_mode & 0o077 and 0 < file.stat().st_size <= 64 * MIB, "private_file")
    return {"sha256": file_hash(file), "bytes": file.stat().st_size}


def bank(stage):
    check(stage in BANKS, "private_stage")
    return LOCAL / (stage + (".npz" if stage == "fit" else ".json"))


def store(stage, payload, binding):
    target = bank(stage)
    if stage == "fit":
        rt.Head(payload)
        buffer = io.BytesIO()
        np.savez(buffer, binding=np.frombuffer(encode(binding), np.uint8), **payload)
        save_bytes(target, buffer.getvalue())
    else:
        save(target, {"binding": binding, "stage": stage, "payload": payload})
    proof = private(target)
    if stage == "fit":
        rt.load(target, proof["sha256"])
    return proof


def fetch(stage, records):
    target = bank(stage)
    record = records[stage]
    proof = record["archive"]
    check(private(target) == proof, "bank_changed")
    if stage == "fit":
        with np.load(target, allow_pickle=False) as blob:
            check(blob["binding"].tobytes() == encode(record["binding"]), "model_binding")
        return rt.load(target, proof["sha256"])
    document = read(target)
    check(document["binding"] == record["binding"] and document["stage"] == stage
          and private(target) == proof, "bank_binding")
    return document["payload"]


def reserve(folder, budget, binding, allowance):
    directory(folder)
    prior, spent = None, 0.0
    files = {p.name for p in folder.iterdir()}
    index = 0
    while files:
        stem = f"{index:05d}"
        opened = stem + ".open.json"
        closed = stem + ".close.json"
        check(opened in files, "budget_gap")
        files.remove(opened)
        private(folder / opened)
        start = read(folder / opened)
        check(start["prior"] == prior and 0 < start["reserved_s"] <= budget
              and start["binding"] == binding, "budget_chain")
        prior = digest(start)
        seconds = start["reserved_s"]
        if closed in files:
            files.remove(closed)
            private(folder / closed)
            stop = read(folder / closed)
            check(stop["open"] == prior and 0 < stop["seconds"] < math.inf, "budget_close")
            seconds = stop["seconds"]
            prior = digest(stop)
        spent += seconds
        index += 1
    remaining = min(allowance, budget - spent)
    check(remaining > 2, "time_budget")
    start = {"prior": prior, "binding": binding, "reserved_s": remaining, "utc": timestamp()}
    stem = f"{index:05d}"
    save(folder / (stem + ".open.json"), start)
    return folder / (stem + ".close.json"), digest(start), spent, remaining


@contextmanager
def guarded(stage, binding, until):
    engine = "mlx" if stage in CAPTURES else "cpu"
    now = datetime.now(UTC)
    allowance = BUDGET[engine] if until is None else (until - now).total_seconds()
    scope = {"sources": binding["sources"], "plan": binding["plan"], "engine": engine}
    close, stamp, spent, remaining = reserve(LOCAL / "budget" / engine, BUDGET[engine], scope, allowance)
    start = perf_counter()
    finish = start + remaining
    cap = 6144 if engine == "mlx" else 600 if stage == "fit" else 1024

    def check_clock(*_):
        if perf_counter() >= finish or until is not None and datetime.now(UTC) >= until:
            raise TimeoutError("Time limit")
        if peak() > cap * MIB:
            raise MemoryError("RSS limit")

    previous = signal.signal(signal.SIGALRM, check_clock)
    signal.setitimer(signal.ITIMER_REAL, min(.5, remaining), .5)
    passed = False
    try:
        check_clock()
        yield check_clock, spent
        check_clock()
        passed = True
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        save(close, {"open": stamp, "stage": stage, "completed_call": passed,
                     "seconds": perf_counter() - start, "peak": peak(), "utc": timestamp()})


def ordered(stage):
    return data.REPLAY if stage == "replay" else tuple(range(data.SAMPLE))


class Blocks:
    def __init__(self, folder, stage, binding, order):
        self.folder = folder
        self.stage = stage
        self.order = tuple(order)
        check(self.order and len(set(self.order)) == len(self.order), "block_order")
        self.rows = []
        self.cost = 0.0
        self.maximum = 0
        self.device = 0
        self.engine = None
        self.chain = digest({"binding": binding, "stage": stage, "order": list(self.order)})
        files = sorted(p.name for p in folder.iterdir() if p.name.endswith(".json"))
        check(files == [self.name(i) for i in range(len(files))] and len(files) <= len(order), "block_gap")
        for name in files:
            file = folder / name
            private(file)
            block = read(file)
            check(set(block) == {"sha256", "payload"} and block["sha256"] == digest(block["payload"]),
                  "block_integrity")
            self.accept(block["payload"])

    @staticmethod
    def name(i):
        return f"pair_{i:04d}.json"

    def validate(self, item):
        check(set(item) == {"previous", "index", "engine", "row", "seconds", "peak_rss", "peak_device"}
              and item["previous"] == self.chain and item["index"] == self.order[len(self.rows)]
              and type(item["index"]) is int and isinstance(item["engine"], str) and len(item["engine"]) == 64
              and (self.engine is None or self.engine == item["engine"]) and 0 < item["seconds"] < math.inf
              and min(item["peak_rss"], item["peak_device"]) >= 0, "block_binding")

    def accept(self, item):
        self.validate(item)
        self.engine = item["engine"]
        self.cost += item["seconds"]
        self.maximum = max(self.maximum, item["peak_rss"])
        self.device = max(self.device, item["peak_device"])
        self.chain = digest(item)
        self.rows.append(item["row"])

    def append(self, row, engine, elapsed, device):
        item = {"previous": self.chain, "index": self.order[len(self.rows)], "engine": engine,
                "seconds": elapsed, "peak_rss": peak(), "peak_device": device, "row": row}
        self.validate(item)
        target = self.folder / self.name(len(self.rows))
        check(not target.exists(), "block_exists")
        block = {"payload": item, "sha256": digest(item)}
        save(target, block)
        private(target)
        check(read(target) == block, "block_write")
        self.accept(item)

    def receipt(self):
        return {"blocks": len(self.rows), "chain": self.chain, "engine": self.engine,
                "peak_rss_bytes": self.maximum, "peak_device_bytes": self.device, "capture_seconds": self.cost}


def sealed(stage, records):
    record = records[stage]
    blocks = Blocks(LOCAL / stage, stage, record["binding"], ordered(stage))
    check(len(blocks.rows) == len(blocks.order) and blocks.receipt() == record["archive"], "capture_seal")
    return blocks.rows


def capture(stage, records, binding, limit, guard):
    from scripts import v6_reply_token_capture as model

    blocks = Blocks(directory(LOCAL / stage), stage, binding, ordered(stage))
    head = fetch("fit", records)
    query = fetch("panel", records)
    rows = query["rows"]
    check(len(rows) == data.SAMPLE, "panel_size")
    if stage != "generate":
        targets = fetch("references", records)
        check(targets["order"] == query["order"] and len(targets["rows"]) == len(rows), "query_binding")
        identity = records["generate"]["archive"]["engine"]
        check(blocks.engine in (None, identity), "model_drift")
    if stage == "replay":
        free = sealed("generate", records)
        forced = sealed("teacher", records)
        check(records["teacher"]["archive"]["engine"] == identity, "teacher_engine")
    pending = blocks.order[len(blocks.rows):][:limit]
    if pending:
        with model.apple(guard) as runtime:
            check(runtime.identity == (identity if stage != "generate" else blocks.engine or runtime.identity),
                  "runtime_drift")
            for index in pending:
                guard()
                start = perf_counter()
                if stage == "generate":
                    value = model.generate(runtime, head, rows, index)
                elif stage == "teacher":
                    value = model.teacher(runtime, head, rows, index, targets["rows"][index])
                else:
                    value = model.replay(runtime, head, rows, index, targets["rows"][index], free[index], forced[index])
                guard()
                blocks.append(value, runtime.identity, perf_counter() - start, runtime.peak())
                print(encode({"stage": stage, "complete": len(blocks.rows), "required": len(blocks.order)}).decode(),
                      end="", flush=True)
    if len(blocks.rows) < len(blocks.order):
        return None
    proof = blocks.receipt()
    check(sealed(stage, {stage: {"binding": binding, "archive": proof}}) == blocks.rows, "capture_reread")
    if stage == "replay":
        active = [item for item in blocks.rows if item["available"]]
        check(active, "no_replay_anchor")
        return proof, {"checked_pairs": len(active), "unchanged": True,
                       "max_normalization_error": max(i["max_normalization_error"] for i in active),
                       "max_logp_error": max(i["max_logp_error"] for i in active),
                       "checks": {key: sum(x["checked"].get(key, 0) for x in active)
                                  for key in sorted(set().union(*(x["checked"] for x in active)))}}
    return proof, {"transfer_outcomes_released": False}


def execute(stage, records, binding, limit, guard):
    if stage in CAPTURES:
        return capture(stage, records, binding, limit, guard)
    if stage == "train":
        payload, audit = data.train()
    elif stage == "fit":
        from scripts import v6_reply_token_fit as model

        payload, audit = model.fit(data.examples(fetch("train", records)))
    elif stage == "dev":
        payload, audit = data.development(fetch("fit", records))
    elif stage == "panel":
        payload, audit = data.panel(fetch("fit", records), fetch("dev", records))
    elif stage == "references":
        sealed("generate", records)
        payload, audit = data.references(fetch("panel", records))
    else:
        check(stage == "score" and records["replay"]["audit"]["unchanged"], "score_gate")
        from scripts import v6_reply_token_score as report

        query, targets = fetch("panel", records), fetch("references", records)
        free, forced = sealed("generate", records), sealed("teacher", records)
        sealed("replay", records)
        vocab = data.tokenizer()
        guard()
        assignments = data.join(query, targets, vocab)
        return {}, report.score(vocab, query["rows"], targets["rows"], free, forced, assignments)
    guard()
    return store(stage, payload, binding), audit


def run(stage, limit, until):
    if stage == "preflight":
        return preflight()
    check(until is None or until > datetime.now(UTC), "expired_window")
    check(stage in STAGES and not path(stage).exists(), "already_recorded")
    if stage in CAPTURES:
        check(until is not None and type(limit) is int and 1 <= limit <= len(ordered(stage)), "capture_limits")
    else:
        check(limit is None, "unexpected_blocks")
    binding, records = registration(stage)
    directory(LOCAL)
    with (LOCAL / "lease").open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        check(not path(stage).exists(), "already_running")
        when, start = timestamp(), perf_counter()
        with guarded(stage, binding, until) as (guard, spent):
            result = execute(stage, records, binding, limit, guard)
            if result is None:
                return {"stage": stage, "sealed": False, "next": "resume_same_stage"}
            proof, audit = result
            guard()
            check(registration(stage)[0] == binding, "changed_binding")
            guard()
            seconds = perf_counter() - start
            record = {"study": "P83", "stage": stage, "binding": binding, "archive": proof, "audit": audit,
                      "start": when, "end": timestamp(), "seconds": seconds, "prior_engine_seconds": spent,
                      "peak_rss_bytes": peak(), "promotion": False, "deployment": False}
        save(path(stage), record)
        check(read(path(stage)) == record, "receipt_write")
        return {"stage": stage, "sealed": True, "sha256": file_hash(path(stage)), "seconds": seconds,
                "peak_rss_bytes": record["peak_rss_bytes"]}


def utc(text):
    stamp = datetime.fromisoformat(text)
    if stamp.utcoffset() != UTC.utcoffset(stamp):
        raise argparse.ArgumentTypeError("Use an absolute UTC deadline")
    return stamp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("preflight", *STAGES))
    parser.add_argument("--until", type=utc)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    try:
        result = run(args.stage, args.limit, args.until)
    except Exception as exc:
        reason = str(exc) if type(exc) in (TimeoutError, MemoryError, ValueError) else ""
        code = reason if reason.isidentifier() and reason.isascii() and len(reason) <= 48 else type(exc).__name__
        raise SystemExit("P83 stopped at " + args.stage + " (" + code + ")") from None
    print(encode(result).decode(), end="")


if __name__ == "__main__":
    main()
