import argparse
import json
import math
import os
import platform
import sys
import time
import traceback
from importlib.metadata import version
from contextlib import closing
from pathlib import Path

from scripts.reasoning_gain_store import (
    ROOT, Guard, Journal, WindowEnd, check, committed, contract, deadline, digest, encode, exclusive,
    read, receipt, reserve_seconds, rss, save, sha, timestamp,
)


LIMITS = {
    "train": 1, "pilot": 8, "slopes": 128, "fit": 1, "qualify": 81, "listen": 109,
    "panel": 1, "generate": 178, "references": 1, "teacher": 178, "facts": 12,
    "replay": 6, "score": 1,
}
STAGES = tuple(LIMITS)
PLAN_SHA = "de0ff71403df75c4ab541c5c48dcb40ef0e6d97bce46d87af11fd849a0cd7296"
PUBLIC = Path("experiments/encoder_v6")
LIBS = ("src", "scripts", "out/e2v_study/lib", "out/encoder_v6/lib", "out/encoder_v6/apple_inference/lib")


def configure():
    check(
        Path.cwd() == Path(__file__).resolve().parents[1] and os.environ.get("MLX_ENABLE_TF32") == "0"
        and not any(k.split(".")[0] in ("mlx", "mlx_lm", "numpy", "torch") for k in tuple(sys.modules)),
        "Launch a fresh process in the repository root with MLX_ENABLE_TF32=0",
    )
    for name in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS",
    ):
        os.environ[name] = "1"
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1", TOKENIZERS_PARALLELISM="false",
    )


def _metadata(name):
    return json.loads(read(PUBLIC / (name + ".json")))


def preflight(plan):
    train = _metadata("reply_inputs")
    fit = _metadata("wf_readout_fit")
    inputs = _metadata("wf_readout_inputs")
    old = _metadata("tone_attention_predictions")
    root = Path("out/encoder_v6")
    pool = root / "wf/pool"
    decoder = root / "tone/attention/runs" / old["job"]
    revision = plan["decoder"]["revision"]
    home = Path(os.environ.get("HF_HOME", Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "huggingface"))
    hub = Path(os.environ.get("HF_HUB_CACHE", os.environ.get("HUGGINGFACE_HUB_CACHE", home / "hub")))
    snapshot = hub / "models--Qwen--Qwen3.5-0.8B/snapshots" / revision
    heads = fit["models"]["gated"]["cases"][0]
    inventory = {
        "development": [
            Path("out/phase6/cremad_disjoint.jsonl"), Path("out/causal_prosody_v4/cache/affect_meta.json"),
            root / "frontend/conv.json", root / "replies/inputs" / train["inputs"]["train"]["data"]["language"]["file"],
            root / "listener_reference/development/guided_medium232.npz",
            root / "innovation/listener/development/wide_delta.npz",
        ],
        "bases": [pool / "pca" / f"{name}.npz" for name in ("small", "wide_delta", "wf4", "wf8", "wf16")],
        "heads": [pool / "heads" / f"gated.0.{r['seed']}.{ext}" for r in heads for ext in ("npz", "json")],
        "development_pool": [
            (pool / "development/wf" / filename).with_suffix(ext)
            for filename in inputs["parts"]["wf"]["parts"] for ext in (".npz", ".json")
        ],
        "p40": [decoder / name for name in ("source.json", "complete.json", "context.pt")],
        "vocabulary": [root / "qwen/0.8B" / revision / name for name in train["tokenizer"]],
        "snapshot": [snapshot / name for name in (
            "config.json", "model.safetensors.index.json", "model.safetensors-00001-of-00001.safetensors",
        )],
    }
    availability = {}
    for group, paths in inventory.items():
        present = sum(path.is_file() and path.stat().st_size > 0 for path in paths)
        availability[group] = {"expected": len(paths), "present": present}
    return {
        "study": "P86", "stage": "preflight", "stat_only": True, "availability": availability,
        "complete": all(v["expected"] == v["present"] for v in availability.values()),
        "deferred": ["clip_membership", "hash_checks", "runtime", "all_transfer_assets"],
    }


def _identity():
    return digest({
        "python": platform.python_version(), "platform": platform.platform(), "precision": "tf32=0",
        "packages": {n: version(n) for n in (
            "torch", "mlx", "mlx-lm", "numpy", "scipy", "tokenizers", "transformers", "soundfile",
        )},
    })


def replay_indices(queries):
    from scripts.reasoning_gain_data import CAPS, PANELS

    selected = []
    for name in PANELS:
        rows = [i for i, q in enumerate(queries) if q["cap"] == CAPS[name]]
        check(len(rows) == (107 if name == "aeq" else 71), "Blind replay support")
        check(rows == sorted(rows, key=lambda i: queries[i]["id"]), "Replay order")
        selected.extend([rows[0], rows[len(rows) // 2], rows[-1]])
    return selected


def _prior(stage, manifest, operation, runtime):
    remaining = dict(operation["max_seconds"])
    jobs = {}
    receipts = {}
    native = None
    for name in STAGES:
        engine = "mlx" if name in operation["engines"]["mlx"] else "cpu"
        scope = digest({
            "manifest": manifest, "runtime": runtime, "stage": name, "previous": receipts, "engine": engine,
        })
        job = Journal(ROOT / "journal" / name, scope, LIMITS[name])
        if name == stage:
            check(not receipt(name).exists(), "Existing P86 receipt")
            return jobs, job, remaining[engine] - job.seconds, engine, native
        raw = committed(receipt(name))
        proof = json.loads(raw)
        check(
            proof["study"] == "P86" and proof["stage"] == name and proof["scope"] == scope
            and proof["manifest"] == manifest and proof["previous"] == receipts and proof["engine"] == engine
            and proof["runtime"] == runtime and proof["passed"] is True
            and proof["journal"] == job.summary() and job.state == "complete" and not job.pending,
            "Incomplete, altered or negative stage",
        )
        if engine == "mlx":
            native = native or proof["native"]
            check(native and proof["native"] == native, "Different loaded native model")
        remaining[engine] -= job.seconds
        check(remaining[engine] >= 0, "Exceeded prior budget")
        receipts[name] = sha(raw)
        jobs[name] = job
    raise ValueError("Unknown P86 stage")


def _cpu(stage, jobs, start, end, guard):
    if stage in ("train", "listen", "panel", "score"):
        import torch

        torch.set_num_threads(1)
    from scripts import reasoning_gain_data as data

    if stage == "train":
        yield data.train(guard)
    elif stage == "fit":
        from scripts.reasoning_gain_fit import fit

        yield fit(jobs["train"].read(0), jobs["pilot"].all() + jobs["slopes"].all())
    elif stage == "listen":
        yield from data.listen(start, end, guard)
    elif stage == "panel":
        yield data.panel(jobs["train"].read(0), jobs["listen"].all(), guard)
    elif stage == "references":
        yield data.unlock(jobs["panel"].read(0), "references")
    elif stage == "score":
        from scripts.reasoning_gain_score import score

        panel = jobs["panel"].read(0)
        yield score(
            panel, jobs["generate"].all(), jobs["references"].read(0), jobs["teacher"].all(),
            data.unlock(panel, "assignment"), jobs["facts"].all(), guard,
        )
    else:
        raise ValueError("Wrong CPU stage")


def _native(stage, jobs, start, end, model):
    from scripts import reasoning_gain_apple as native
    from scripts import reasoning_gain_data as data

    if stage in ("pilot", "slopes", "qualify", "facts"):
        train = jobs["train"].read(0)
    if stage not in ("pilot", "slopes"):
        import numpy as np

        fitted = jobs["fit"].read(0)
        state = fitted["state"]
        check(np.array_equal(model.gains, state["codes"]), "Changed native gain order")
    if stage in ("generate", "teacher", "replay"):
        queries = jobs["panel"].read(0)["queries"]
    if stage in ("teacher", "replay"):
        references = jobs["references"].read(0)
    if stage == "facts":
        examples = data.facts(model.vocab)
    if stage == "replay":
        selection = replay_indices(queries)
    for i in range(start, end):
        model.guard()
        if stage in ("pilot", "slopes"):
            yield native.slope(model, train, i + (8 if stage == "slopes" else 0))
        elif stage == "qualify":
            yield native.qualify(model, train, fitted, i)
        elif stage == "generate":
            yield native.generate(model, queries[i], state)
        elif stage == "teacher":
            yield native.teacher(model, queries[i], state, references[i])
        elif stage == "facts":
            yield native.fact_probe(model, train, state, examples[i], i)
        elif stage == "replay":
            j = selection[i]
            yield native.replay(
                model, queries[j], state, references[j], jobs["generate"].read(j), jobs["teacher"].read(j),
            )
        else:
            raise ValueError("Wrong MLX stage")


def _records(job):
    return [entry["value"] for entry in job.all()]


def _report(stage, records):
    from scripts.reasoning_gain_score import timings

    check(len(records) == LIMITS[stage], "Incomplete stage evidence")
    first = records[0]
    if stage == "train":
        return {
            **first["checks"], "clips": len(first["ticks"]), "pairs": len(first["pairs"]),
            "references": len(first["cells"]), "ticks": int(first["ticks"].sum()),
        }
    if stage in ("pilot", "slopes"):
        result = {
            "cells": len(records), "teachers": len(records) * 33,
            "tokens": sum(row["labels"] for row in records), "timing_33_teachers": timings(
                [r["teacher_s"] for r in records]
            ),
        }
        if stage == "pilot":
            check(
                all(
                    r["checks"][k] is True for r in records
                    for k in ("teacher_exact", "greedy_exact", "incremental_exact")
                ), "Pilot hard parity",
            )
            result.update(
                exact_hard_checks=len(records), incremental_prefill_max_abs=max(
                    r["checks"]["incremental_prefill_max_abs"] for r in records
                ),
            )
        return result
    if stage == "fit":
        return first["report"]
    if stage == "qualify":
        from scripts.reasoning_gain_fit import nonlinear

        check(
            all(first["checks"][name] is True for name in ("teacher_exact", "greedy_exact", "incremental_exact")),
            "Independent pre-transfer parity",
        )
        result = nonlinear([row for record in records for row in record["margins"]])
        check(result["n"] == 405, "All training pairs required")
        return {"gate": result, "checks": first["checks"]}
    if stage == "listen":
        return {
            "scripts": len(records), "exact_streams": sum(len(row["x"]) for row in records),
            "clip_time": timings([v for record in records for v in record["seconds"]]),
        }
    if stage == "panel":
        indices = replay_indices(first["queries"])
        return {
            "pairs": len(first["queries"]), "seals": first["seals"], "crema": first["checks"],
            "blind_replay": {"indices": indices, "sha256": digest([first["queries"][i]["id"] for i in indices])},
        }
    if stage == "references":
        return {"unordered_sets": len(first), "options": sum(len(item["options"]) for item in first)}
    if stage == "replay":
        return {
            "pairs": len(records), "max_teacher_delta": max(r["max_teacher_delta"] for r in records),
            "zero_exact": all(r["checks"]["greedy_exact"] and r["checks"]["teacher_exact"] for r in records),
            "sha256": digest([r["id"] for r in records]),
        }
    if stage == "score":
        return first
    return {"blocks": len(records)}


class Prior:
    def __init__(self, journal):
        self.journal = journal

    def read(self, index):
        return self.journal.read(index)["value"]

    def all(self):
        return _records(self.journal)


def _native_binding(job, pinned):
    rows = job.all()
    if not rows:
        return pinned
    value = pinned or rows[0]["native"]
    check(value and all(row["native"] == value for row in rows), "Inconsistent loaded weights")
    return value


def _collect(source, guard, engine, native):
    longest = 0
    buffer = []
    while True:
        guard()
        if guard.left() < max(5, longest * 1.5) + (12 if engine == "mlx" else 0):
            break
        begin = time.monotonic()
        try:
            value = next(source)
        except StopIteration:
            break
        guard()
        elapsed = time.monotonic() - begin
        peak = int(native.mx.get_peak_memory()) if native is not None else 0
        buffer.append({
            "value": value, "block_s": elapsed, "device_peak_bytes": peak,
            "native": native.identity if native is not None else None,
        })
        longest = max(longest, elapsed)
    return buffer


def _launch(stage, jobs, job, engine, old_identity, limit, guard):
    begin = job.count
    end = min(begin + limit, LIMITS[stage])
    if engine == "cpu":
        with closing(_cpu(stage, jobs, begin, end, guard)) as source:
            buffer = _collect(source, guard, engine, None)
    else:
        from scripts.reasoning_gain_apple import apple

        expected = _native_binding(job, old_identity)
        with apple(guard) as model:
            check(not expected or expected == model.identity, "Native identity drift")
            with closing(_native(stage, jobs, begin, end, model)) as source:
                buffer = _collect(source, guard, engine, model)
    for row in buffer:
        guard()
        job.put(row)
    if job.count == begin and begin < job.limit:
        raise WindowEnd()


def _failure(error):
    frames = [
        [Path(frame.filename).name, frame.lineno] for frame in traceback.extract_tb(error.__traceback__)
        if Path(frame.filename).name.startswith(("reasoning_gain", "v6_", "tone_attention"))
    ]
    return {"error": type(error).__name__, "frames": frames[-6:]}


def run(stage, until, limit, plan, manifest):
    from scripts.reasoning_gain_score import timings

    guard = Guard(deadline(until) - 3)
    operation = plan["operation"]
    check(tuple(operation["stages"]) == STAGES and type(limit) is int and limit > 0, "P86 stages or limit")
    runtime = _identity()
    jobs, job, budget, engine, old_identity = _prior(stage, manifest, operation, runtime)
    previous = {name: sha(committed(receipt(name))) for name in jobs}
    views = {k: Prior(v) for k, v in jobs.items()}
    initial = job.count
    reserve = reserve_seconds(guard.left(), budget)
    job.begin(reserve)
    state = "partial"
    rejected = None
    aggregate = {}
    try:
        with guard.bounded(reserve):
            if job.count < job.limit:
                _launch(stage, views, job, engine, old_identity, limit, guard)
            if job.count == job.limit:
                aggregate = _report(stage, _records(job))
                if stage == "replay":
                    replay = json.loads(committed(receipt("panel")))["aggregate"]["blind_replay"]
                    check(aggregate["sha256"] == replay["sha256"] and aggregate["zero_exact"], "Blind replay coverage")
                state = "complete"
    except WindowEnd:
        job = Journal(job.root, job.binding, job.limit)
        state = "partial"
    except Exception as error:
        state = "failed"
        rejected = _failure(error)
    elapsed = min(reserve, max(1, math.ceil(time.monotonic() - guard.start)))
    peak = rss()
    if peak > operation["rss_mib"] * 2 ** 20:
        state = "failed"
        rejected = {"error": "RSS"}
    job.close(state, elapsed, peak)
    summary = {
        "stage": stage, "state": state, "completed": job.count, "new_blocks": job.count - initial,
        "total": job.limit, "last_call_seconds": elapsed, "charged_seconds": job.seconds,
        "peak_rss_bytes": job.peak,
    }
    if state == "partial":
        return summary
    records = job.all()
    decision = aggregate.get("gate", aggregate.get("screen", {}))
    passed = state == "complete" and decision.get("passed", True)
    proof = {
        "study": "P86", "stage": stage, "utc": timestamp(), "scope": job.binding,
        "manifest": manifest, "previous": previous, "engine": engine, "runtime": runtime,
        "native": records[0]["native"] if records else None,
        "journal": job.summary(), "aggregate": aggregate, "passed": passed,
        "failure": rejected, "promotion": False, "deployment": False,
        "timing": timings([entry["block_s"] for entry in records]) if records else None,
        "mlx_peak_bytes": max((r["device_peak_bytes"] for r in records), default=0),
    }
    if engine == "mlx" and passed:
        check(_native_binding(job, old_identity) == proof["native"], "Native seal")
    check({name: sha(committed(receipt(name))) for name in jobs} == previous, "Prior receipt changed during run")
    save(receipt(stage), json.dumps(proof, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n")
    return summary | {"passed": passed, "failure": rejected, "receipt": str(receipt(stage))}


def main():
    configure()
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("stage", choices=("preflight", *STAGES))
    parser.add_argument("--until")
    parser.add_argument("--limit", type=int)
    options = parser.parse_args()
    check(sha(read(receipt("plan"))) == PLAN_SHA, "Unexpected protocol")
    plan, manifest = contract()
    if options.stage == "preflight":
        check(options.until is options.limit is None, "Preflight takes no window")
        result = preflight(plan)
    else:
        check(options.until and options.limit and deadline(options.until) > time.time() + 8, "Window required")
        sys.path[:0] = [str(Path(p).absolute()) for p in LIBS]
        with exclusive():
            result = run(options.stage, options.until, options.limit, plan, manifest)
    print(encode(result).decode("ascii"), flush=True)
    return int(result.get("passed") is False or result.get("complete") is False or result.get("new_blocks") == 0 and result.get("state") == "partial")


if __name__ == "__main__":
    raise SystemExit(main())
