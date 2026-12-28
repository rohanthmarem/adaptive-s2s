import argparse
import json
import math
import os
import time
from functools import partial

import numpy as np
import torch

from inkling_duplex.delivery_guidance import Guidance, shifted
from scripts import v6_delivery_data as data
from scripts import v6_delivery_infer as infer
from scripts import v6_delivery_probe as probe
from scripts import v6_delivery_report as report
from scripts.local_gpu import acquire_gpu

PLAN = data.receipt("guidance_plan")
SPEC = data.ps.checked(PLAN, data.ps.digest(PLAN))
CFG = SPEC["change"]
ROOT = data.ROOT / "guidance"
LOCK = "guidance_predictions"
CODE = (
    *infer.SOURCES,
    "src/inkling_duplex/delivery_guidance.py",
    "scripts/v6_delivery_guidance.py",
)


def prompt(render, text, count):
    def grounded(**args):
        return render(**(args | {"system_prompt": CFG["system"]}))

    result = data.token_prompt(grounded, text, count)
    if len(result) > data.TRAINING["max_prompt"]:
        raise ValueError("Oversized spoken reply input")
    return result


def schedule(words, render):
    if not words or any(not isinstance(s, str) or not s.strip() for s in words):
        raise ValueError("Empty source")
    k = probe.K
    if probe.NAMES[0] != "neutral" or k != 5:
        raise ValueError("Wrong codebook order")
    slots = data.TABLE["tokens"]
    cases = {}
    rows = []

    def add(key):
        ident = infer.key(key)
        cases.setdefault(ident, key)
        return ident

    for s in words:
        text = prompt(render, s, 0)
        audio = prompt(render, s, slots)
        original = data.token_prompt(render, s, slots)
        prior = add({"mode": "text", "text": text})
        direct = [add({"mode": "direct", "audio": audio, "index": i}) for i in range(k)]
        steered = [prior] + [
            add({"mode": "steered", "text": text, "audio": original, "index": i})
            for i in range(1, k)
        ]
        rows.append({"text": prior, "direct": direct, "steered": steered})
    return cases, rows


def prepare():
    plan = data.ps.committed(PLAN)
    if (
        SPEC != data.ps.checked(PLAN, plan)
        or CFG["max_new"] != infer.LIMIT
        or CFG["stops"] != data.PLAN["decoding"]["stopping"]
    ):
        raise ValueError("Wrong guidance settings")
    render, _, stops = data.reply.tokenizer()
    if data.read("language")["stops"] != stops or not stops:
        raise ValueError("Changed vocabulary")
    pilot = data.read("guidance_dev")
    if (
        pilot["plan"] != plan
        or pilot["sources"] != data.pins((*CODE, "scripts/v6_guidance_dev.py"))
        or pilot["counters"]["neutral"] != 12
        or pilot["counters"]["reproduced"] != 12
        or pilot["max_abs"] > 1e-4
    ):
        raise ValueError("Incomplete development verification")
    panel = infer.roster()
    if any(x["text"] != y["text"] for x, y in panel):
        raise ValueError("Matched text required")
    cases, rows = schedule([a["text"] for a, b in panel], render)
    stamp = {
        "plan": plan,
        "locks": {
            key: data.ps.committed(data.receipt(key))
            for key in [
                "tables",
                "language",
                "pool_grid",
                "pool_posteriors",
                "pool_test",
                "guidance_dev",
            ]
        },
        "code": data.pins(CODE),
        "weights": infer.call.WEIGHTS,
        "rows": len(rows),
        "physical": len(cases),
        "schedule": infer.key(rows),
        "stops": stops,
    }
    return stamp, report.tables()["requested"], cases, rows


@torch.inference_mode()
def generate(model, table, stops, case):
    args = (infer.PAD, stops, infer.LIMIT)
    mode = case["mode"]
    if mode == "text":
        result = model.generate(torch.tensor([case["text"]]), *args)
    else:
        audio = torch.tensor([case["audio"]])
        index = case["index"]
        if type(index) is not int or not 0 <= index < probe.K:
            raise ValueError("Unknown tone")
        codes = torch.eye(probe.K)
        q = codes[[index]]
        if mode == "direct":
            result = model.generate(audio, *args, bridge=table, slots=q)
        elif mode == "steered" and index:
            result = shifted(
                model,
                torch.tensor([case["text"]]),
                audio,
                *args,
                table,
                q,
                codes[[0]],
                Guidance(CFG["floor"], CFG["clip_nats"], CFG["gain"]),
            )
        else:
            raise ValueError("Unexpected guidance mode")
    ids, first, elapsed = result
    return {"tokens": list(ids), "first": first, "elapsed": elapsed}


def validate(item, stops):
    if (
        set(item) != {"tokens", "first", "elapsed"}
        or any(
            type(x) not in (float, int) or not math.isfinite(x)
            for x in (item["first"], item["elapsed"])
        )
        or not 0 <= item["first"] <= item["elapsed"]
    ):
        raise ValueError("Invalid token trace")
    seq = item["tokens"]
    if (
        not isinstance(seq, list)
        or not 0 < len(seq) <= infer.LIMIT
        or any(type(t) is not int or t < 0 for t in seq)
        or set(stops) & set(seq[:-1])
        or (seq[-1] not in stops and len(seq) != infer.LIMIT)
    ):
        raise ValueError("Invalid stopping record")


def submit(folder, ident, case, stamp, run, stops):
    if infer.key(case) != ident:
        raise ValueError("Input changed")
    ticket = folder / (ident + ".start")
    path = folder / (ident + ".json")
    if not ticket.exists():
        if run is None or path.exists():
            raise ValueError("Unreserved generation")
        with ticket.open("x") as f:
            f.write(stamp)
            f.flush()
            os.fsync(f.fileno())
        result = run(case)
        validate(result, stops)
        record = {"stamp": stamp, "id": ident, "result": result}
        data.ps.write_json(path, record | {"digest": infer.key(record)})
    if ticket.read_text() != stamp:
        raise ValueError("Reservation mismatch")
    if not path.exists():
        return {"failure": "interrupted"}
    record = json.loads(path.read_text())
    if (
        record.pop("digest") != infer.key(record)
        or record["id"] != ident
        or record["stamp"] != stamp
    ):
        raise ValueError("Invalid reply archive")
    validate(record["result"], stops)
    return record["result"]


def latency(cases, outputs):
    rates = {}
    for mode in ["text", "direct", "steered"]:
        subset = [
            outputs[key]
            for key, case in cases.items()
            if case["mode"] == mode and "failure" not in outputs[key]
        ]
        rates[mode] = {"completed": len(subset)}
        if subset:
            for metric in ["first", "elapsed"]:
                rates[mode][metric] = np.percentile([r[metric] for r in subset], [50, 95]).tolist()
    return rates


def ledger(stage, seconds=None):
    if (
        stage not in ("preview", "capture", "freeze", "verify")
        or stage == "capture"
        and (seconds is None or not math.isfinite(seconds) or seconds <= 0)
    ):
        raise ValueError("Invalid duration or stage")
    stamp, table, cases, rows = prepare()
    print("panel", stamp["rows"], stamp["physical"], flush=True)
    if stage == "preview":
        return stamp
    path = ROOT / "plan.json"
    run = None
    if stage == "capture":
        if data.receipt(LOCK).exists():
            raise ValueError("Predictions are sealed")
        ROOT.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            data.ps.write_json(path, stamp)
    if not path.is_file() or json.loads(path.read_text()) != stamp:
        raise ValueError("Schedule changed")
    if stage == "capture" and any(not (ROOT / (key + ".start")).exists() for key in cases):
        run = partial(generate, infer.reply.load_decoder("mlx"), table, stamp["stops"])
    fingerprint = infer.key(stamp)
    start = time.monotonic()
    results = {}
    for key, case in cases.items():
        if (
            stage == "capture"
            and not (ROOT / (key + ".start")).exists()
            and time.monotonic() - start >= seconds
        ):
            print("partial", len(results), len(cases), flush=True)
            return None
        results[key] = submit(ROOT, key, case, fingerprint, run, stamp["stops"])
        if stage == "capture" and len(results) % 50 == 0:
            print(len(results), len(cases), round(time.monotonic() - start, 1), flush=True)
    if {f.stem for ext in ("*.start", "*.json") for f in ROOT.glob(ext) if f != path} != set(cases):
        raise ValueError("Extraneous generations")
    record = {
        "inputs": stamp,
        "failures": sum("failure" in x for x in results.values()),
        "timing_p50_p95": latency(cases, results),
        "digest": infer.key(results),
    }
    if stage == "verify":
        if data.read(LOCK) != record | {"design": data.ps.committed(data.DESIGN)}:
            raise ValueError("Changed guidance outputs")
        return rows, results
    if stage == "freeze":
        data.seal(LOCK, record)
    print(record["digest"], record["failures"], record["timing_p50_p95"], flush=True)
    return None


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("preview", "capture", "freeze", "verify"))
    cli.add_argument("--seconds", type=float, default=330)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.stage == "capture":
        with acquire_gpu("v6 guided delivery"):
            ledger(args.stage, args.seconds)
    else:
        ledger(args.stage)
