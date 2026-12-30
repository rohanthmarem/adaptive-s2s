from __future__ import annotations

import argparse
import hashlib
import math
import os
import resource
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from scripts import policy_spokenwoz_data as data
from scripts import policy_spokenwoz_eval as grading
from scripts import policy_spokenwoz_reader as reader


CONFIG = data.SPEC["execution"]
WORK = Path(CONFIG["local"])
RESULTS = Path(CONFIG["receipts"])
LOCK = Path(CONFIG["source_lock"])
STAGES = tuple(CONFIG["stages"])
BATCH = CONFIG["batch_rows"]
SECONDS = CONFIG["max_cumulative_seconds"]
BYTES = CONFIG["max_rss_bytes"]
THREADS = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
)
ENV = {
    **dict.fromkeys(THREADS, "1"), "TOKENIZERS_PARALLELISM": "false", "CUDA_VISIBLE_DEVICES": "",
    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTORCH_ENABLE_MPS_FALLBACK": "0",
}


def peak():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else 1024 * value)


class Budget:
    def __init__(self, prior=0.0, start=None):
        self.start = time.perf_counter() if start is None else start
        self.base = self.prior = prior
        self.inherited = 0

    def check(self):
        rss = max(self.inherited, peak())
        elapsed = time.perf_counter() - self.start
        if not 0 < rss <= BYTES:
            raise MemoryError("P87 RSS limit")
        if not 0 <= self.base <= self.prior or not 0 <= elapsed or not self.prior + elapsed < SECONDS:
            raise TimeoutError("P87 cumulative time limit")
        return {"cumulative": self.prior + elapsed, "seconds": self.prior - self.base + elapsed, "peak_rss_bytes": rss}

    def resume(self, cost):
        validate_cost(cost, self.base)
        if cost["cumulative"] <= self.prior:
            raise ValueError("Nonmonotonic continuation")
        self.prior = cost["cumulative"]
        self.inherited = max(self.inherited, cost["peak_rss_bytes"])


def validate_cost(cost, prior):
    if (
        set(cost) != {"seconds", "cumulative", "peak_rss_bytes"}
        or not 0 < cost["peak_rss_bytes"] <= BYTES or not 0 < cost["seconds"] < SECONDS
        or not prior < cost["cumulative"] < SECONDS
        or not math.isclose(cost["cumulative"], prior + cost["seconds"], rel_tol=0, abs_tol=1e-8)
    ):
        raise ValueError("Invalid resource record")


def local(path):
    if path.absolute() != path.resolve() or path.is_symlink():
        raise ValueError("Redirected local path")
    return path


def read(path, limit):
    if not local(path).is_file():
        raise ValueError("Missing regular file")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise ValueError("Invalid file shape")
        raw = stream.read(info.st_size)
        after = os.fstat(stream.fileno())
        if (
            len(raw) != info.st_size or info.st_mtime_ns != after.st_mtime_ns
            or info.st_ctime_ns != after.st_ctime_ns or info.st_size != after.st_size
            or not os.path.samestat(info, path.stat())
        ):
            raise ValueError("Changed local file")
    return raw


def checked(path, expected, limit):
    raw = read(path, limit)
    if data.digest(raw) != expected:
        raise ValueError("Digest mismatch")
    return raw


def publish(path, raw):
    local(path)
    path.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
    local(path.parent)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        name = temp.name
        try:
            os.fchmod(temp.fileno(), 0o600)
            temp.write(raw)
            temp.flush()
            os.fsync(temp.fileno())
            os.link(name, path)
        finally:
            os.unlink(name)
    checked(path, data.digest(raw), len(raw))


def json_object(raw):
    obj = data.DECODER.decode(raw.decode("utf-8"))
    if type(obj) is not dict:
        raise ValueError("Expected object")
    return obj


def committed(paths):
    names = [str(p) for p in paths]
    result = subprocess.run(
        ["git", "ls-tree", "-z", "HEAD", "--", *names],
        check=True, stdin=subprocess.DEVNULL, capture_output=True, timeout=5,
    )
    table = {}
    for entry in result.stdout.split(b"\0"):
        if not entry:
            continue
        meta, name = entry.split(b"\t", 1)
        mode, kind, expected = meta.split()
        if kind != b"blob" or mode not in (b"100644", b"100755"):
            raise ValueError("Uncommitted input")
        path = name.decode("ascii")
        blob = read(Path(path), 16 * 1024 ** 2)
        hashed = hashlib.new("sha1" if len(expected) == 40 else "sha256")
        hashed.update(b"blob " + str(len(blob)).encode() + b"\0")
        hashed.update(blob)
        if hashed.hexdigest().encode() != expected:
            raise ValueError("Dirty source or receipt")
        table[path] = blob
    if set(names) != table.keys():
        raise ValueError("Missing committed dependency")
    return table


def pin(files):
    table = committed(files)
    if any(data.digest(table[k]) != value for k, value in files.items()):
        raise ValueError("Unregistered source digest")
    return table


def registration():
    package = committed([data.PLAN, LOCK])
    lock = json_object(package[str(LOCK)])
    if (
        data.digest(package[str(data.PLAN)]) != data.PROTOCOL or lock["study"] != "P87"
        or lock["protocol"] != data.PROTOCOL or set(lock["sources"]) != set(CONFIG["sources"])
    ):
        raise ValueError("Invalid P87 source registration")
    pin(lock["sources"])
    upstream = data.SPEC["predict"]["pin"]
    frozen = pin(upstream)
    root = "experiments/encoder_v6/grounded_step_"
    plan = json_object(frozen[root + "plan.json"])
    sources = json_object(frozen[root + "sources.json"])
    fit = json_object(frozen[root + "fit.json"])
    memory_name = root + "memory.json"
    memory = json_object(pin({memory_name: fit["parents"]["plan-memory"]})[memory_name])
    if (
        sources["plan"] != upstream[root + "plan.json"] or sources["study"] != "P84"
        or fit["identity"]["source"] != upstream[root + "sources.json"]
        or fit["identity"]["protocol"] != sources["plan"] or fit["identity"]["study"] != "P84"
        or fit["stage"] != "fit" or fit["result"]["sha256"] != data.SPEC["predict"]["fit_sha256"]
        or memory["stage"] != "plan-memory" or memory["identity"] != fit["identity"]
        or fit["identity"]["environment"]["env"] != ENV or set(sources["sources"]) != set(plan["sources"])
        or tuple(plan["evaluation"]["systems"]) != data.HEADS
    ):
        raise ValueError("Invalid reader lineage")
    inherited = {
        path: sha for path, sha in (plan["pins"] | sources["sources"]).items()
        if path.endswith(".py") or path.endswith("_protocol.json") or path.endswith("_plan.json")
    }
    pin(inherited)
    return {
        "study": "P87", "plan": data.PROTOCOL, "sources": data.digest(package[str(LOCK)]),
        "p84_fit": fit["result"]["sha256"], "source": data.SPEC["source"]["sha256"],
        "p84_training": memory["result"]["training"],
    }, fit | {"training": memory["result"]}


def source():
    spec = data.SPEC["source"]
    raw = checked(Path(spec["path"]), spec["sha256"], spec["max_bytes"])
    return data.dialogues(raw, spec["dialogs"])


def binding(identity, parents):
    return data.digest(data.canonical([identity, parents]))


def history(stage, identity):
    earlier = STAGES[:STAGES.index(stage)]
    blobs = committed([RESULTS / (s + ".json") for s in earlier]) if earlier else {}
    records, parents, prior = {}, {}, 0.0
    for s in earlier:
        raw = blobs[str(RESULTS / (s + ".json"))]
        info = json_object(raw)
        if (
            data.canonical(info) != raw or info["stage"] != s or info["identity"] != identity
            or info["parents"] != parents or info["binding"] != binding(identity, parents)
            or info["promotion"] is not False or info["deployment"] is not False
        ):
            raise ValueError("Changed stage ancestry")
        validate_cost(info["cost"], prior)
        prior = info["cost"]["cumulative"]
        result = info["result"]
        if s == "freeze" and result["survey"] != records["census"]["result"]:
            raise ValueError("Frozen denominator drift")
        if s in ("predict", "verify"):
            n = records["freeze"]["result"]["survey"]["unique_inputs"]
            if result["complete"] is not True or result["seen"] != n or result["total"] != n:
                raise ValueError("Partial forecast receipt")
        if s == "verify":
            original = records["predict"]["result"]
            if (
                result.get("verified") is not True or result["readouts_sha256"] != original["readouts_sha256"]
                or result["summary"] != original["summary"]
            ):
                raise ValueError("Missing independent replay proof")
        records[s] = info
        parents[s] = data.digest(raw)
    return records, parents, prior


def rows_hash(table):
    state = hashlib.sha256()
    for prompt, row in table.items():
        state.update(data.canonical([prompt.key(), row]))
    return state.hexdigest()


def coordinates(work, stage, index):
    stem = work / stage / f"{index:05d}"
    return stem.with_suffix(".reserved"), stem.with_suffix(".json")


def reservation(stage, bound, index, previous, group):
    return {
        "stage": stage, "binding": bound, "index": index, "previous": previous,
        "inputs": data.digest(b"".join(prompt.encoded() for prompt in group)), "rows": len(group),
    }


def load_batches(work, stage, bound, prompts):
    if stage not in ("predict", "verify") or tuple(sorted(set(prompts), key=data.Prompt.key)) != prompts:
        raise ValueError("Unexpected stage or prompt ordering")
    folder = local(work / stage)
    files = set(folder.iterdir()) if folder.exists() else set()
    table, costs, times = {}, [], []
    previous = bound
    for index, offset in enumerate(range(0, len(prompts), BATCH)):
        marker, path = coordinates(work, stage, index)
        if marker not in files and path not in files:
            break
        if marker not in files or path not in files:
            raise ValueError("Interrupted reservation")
        group = prompts[offset:offset + BATCH]
        header = reservation(stage, bound, index, previous, group)
        if read(marker, 2048) != data.canonical(header):
            raise ValueError("Changed batch binding")
        raw = read(path, 4 * 1024 ** 2)
        batch = json_object(raw)
        if (
            data.canonical(batch) != raw or batch["header"] != header or len(batch["outputs"]) != len(group)
            or len(batch["elapsed_ns"]) != len(group)
            or any(type(t) is not int or t < 0 for t in batch["elapsed_ns"])
        ):
            raise ValueError("Invalid batch")
        for prompt, row in zip(group, batch["outputs"], strict=True):
            reader.paths(prompt, row)
            table[prompt] = row
        times.extend(batch["elapsed_ns"])
        previous = data.digest(raw)
        costs.append(batch["cost"])
        files.difference_update((marker, path))
    if files:
        raise ValueError("Noncontiguous or foreign batch files")
    return table, previous, costs, times


def summary(table, previous, total, times):
    ordered = sorted(times)
    timing = {"n": len(ordered)}
    if ordered:
        timing.update({
            "median_ms": ordered[math.ceil(len(ordered) * 0.50) - 1] / 1e6,
            "p95_ms": ordered[math.ceil(len(ordered) * 0.95) - 1] / 1e6,
            "sum_seconds": sum(ordered) / 1e9,
        })
    return {
        "complete": len(table) == total, "seen": len(table), "total": total,
        "batch_chain": previous, "readouts_sha256": rows_hash(table),
        "summary": reader.summarize(table), "per_unique_input_all_heads": timing,
    }


def collected(work, stage, bound, prompts, expected):
    table, previous, _, times = load_batches(work, stage, bound, prompts)
    result = summary(table, previous, len(prompts), times)
    if stage == "verify":
        result["verified"] = True
    if not result["complete"] or result != expected:
        raise ValueError("Unsealed or changed forecast")
    return table


def series(work, stage, bound, prompts, budget, factory, limit=None, reference=None):
    if (stage == "verify") != (reference is not None) or reference is not None and set(prompts) != reference.keys():
        raise ValueError("Unmatched verification")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("Expected positive batch count")
    table, previous, costs, times = load_batches(work, stage, bound, prompts)
    for cost in costs:
        budget.resume(cost)
    if reference is not None and any(table[p] != reference[p] for p in table):
        raise ValueError("Prior verification mismatch")
    predict, completed = None, 0
    while len(table) < len(prompts):
        guard = budget.check()
        reserve = max(45.0, 5.0 + 1.5 * sum(times[-BATCH:]) / 1e9)
        if (limit is not None and completed >= limit) or guard["cumulative"] + reserve >= SECONDS:
            break
        if predict is None:
            predict = factory()
            budget.check()
        offset, index = len(table), len(table) // BATCH
        group = prompts[offset:offset + BATCH]
        header = reservation(stage, bound, index, previous, group)
        marker, path = coordinates(work, stage, index)
        publish(marker, data.canonical(header))
        elapsed, outputs = [], []
        for prompt in group:
            budget.check()
            start = time.perf_counter_ns()
            row = predict(prompt)
            elapsed.append(time.perf_counter_ns() - start)
            reader.paths(prompt, row)
            if reference is not None and row != reference[prompt]:
                raise ValueError("P84 decisions changed on replay")
            outputs.append(row)
            table[prompt] = row
        times.extend(elapsed)
        raw = data.canonical({"header": header, "cost": budget.check(), "elapsed_ns": elapsed, "outputs": outputs})
        publish(path, raw)
        previous = data.digest(raw)
        completed += 1
    result = summary(table, previous, len(prompts), times)
    if reference is not None and result["complete"]:
        result["verified"] = True
    return result


def inputs(info):
    raw = checked(WORK / "inputs.jsonl", info["inputs_sha256"], info["bytes"])
    prompts = data.unpack(raw)
    if len(raw) != info["bytes"] or len(prompts) != info["survey"]["unique_inputs"]:
        raise ValueError("Changed input count")
    return prompts


def archives(stage, records, prompts):
    receipt = records[stage]
    return collected(WORK, stage, receipt["binding"], prompts, receipt["result"])


def measure(stage, records, bound, fit, budget, limit):
    if stage in ("census", "freeze"):
        probe, prompts = data.survey(source())
        if stage == "census":
            return probe
        if probe != records["census"]["result"]:
            raise ValueError("Unstable structure or membership")
        raw = b"".join(p.encoded() for p in prompts)
        if data.unpack(raw) != prompts:
            raise ValueError("Masked input round trip failed")
        publish(WORK / "inputs.jsonl", raw)
        return {"survey": probe, "inputs_sha256": data.digest(raw), "bytes": len(raw)}
    frame = records["freeze"]["result"]
    prompts = inputs(frame)
    original = archives("predict", records, prompts) if stage != "predict" else None
    if stage in ("predict", "verify"):
        return series(WORK, stage, bound, prompts, budget, lambda: reader.Pinned(fit), limit, original)
    if archives("verify", records, prompts) != original:
        raise ValueError("Decision archive differs from committed verification")
    forecasts = {p: reader.paths(p, row) for p, row in original.items()}
    overlap = {p: row["overlap"] for p, row in original.items()}
    survey, report = grading.evaluate(source(), forecasts, budget.check, overlap=overlap)
    if survey != frame["survey"]:
        raise ValueError("Cohort mismatch on join")
    if stage == "replay" and data.canonical(report) != data.canonical(records["score"]["result"]):
        raise ValueError("P87 aggregate replay mismatch")
    return report


def execute(stage, limit=None):
    start = time.perf_counter()
    if stage not in STAGES or limit is not None and (stage not in ("predict", "verify") or limit < 1):
        raise ValueError("Invalid continuation")
    identity, fit = registration()
    records, parents, prior = history(stage, identity)
    path = RESULTS / (stage + ".json")
    if stage != "replay" and local(path).exists():
        raise FileExistsError("Receipt already exists")
    budget = Budget(prior, start)
    budget.check()
    bound = binding(identity, parents)
    result = measure(stage, records, bound, fit, budget, limit)
    cost = budget.check()
    if stage in ("predict", "verify") and not result["complete"]:
        return {
            "stage": stage, "paused": True, "seen": result["seen"], "total": result["total"],
            "denominators": records["freeze"]["result"]["survey"]["counts"], "cost": cost,
        }
    if stage != "replay":
        packet = {
            "stage": stage, "identity": identity, "parents": parents, "binding": bound,
            "result": result, "cost": cost, "promotion": False, "deployment": False,
        }
        publish(path, data.canonical(packet))
    return {"stage": stage, "cost": cost, "result_sha256": data.digest(data.canonical(result)), "paused": False}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--batches", type=int)
    options = parser.parse_args(argv)
    os.environ.update(ENV)
    os.umask(0o077)
    try:
        report = execute(options.stage, options.batches)
    except Exception as exc:
        trace, location = exc.__traceback__, None
        while trace:
            name = Path(trace.tb_frame.f_code.co_filename).name
            if name in {Path(p).name for p in CONFIG["sources"]}:
                location = [name, trace.tb_lineno]
            trace = trace.tb_next
        report = {"stage": options.stage, "stopped": type(exc).__name__, "location": location}
        print(data.canonical(report).decode(), end="", file=sys.stderr)
        return 1
    print(data.canonical(report).decode(), end="")
    return 3 if report["paused"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
