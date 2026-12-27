import argparse
import hashlib
import json
import math
import os
import time
from functools import partial

import numpy as np
import torch

from inkling_duplex.apple_scoring import score_answers
from scripts import v6_delivery_data as data
from scripts import v6_delivery_features as feats
from scripts import v6_delivery_probe as probe
from scripts import v6_delivery_report as report
from scripts import v6_delivery_source as src
from scripts import v6_reply as reply
from scripts import v6_turn_reply as call
from scripts.local_gpu import acquire_gpu

PLAN = data.PLAN
MODELS = probe.MODELS
ARMS = PLAN["secondary"]["arm"]
LIMIT = PLAN["decoding"]["max_new_tokens"]
PAD = data.FROZEN["pad"]
K = len(probe.NAMES)
WIDE = "wide.all.32677"
ROOT = data.ROOT / "predicted"
SOURCES = (
    "scripts/v6_delivery_infer.py",
    "scripts/v6_reply.py",
    "scripts/v6_turn_reply.py",
    "scripts/v6_delivery_features.py",
    "scripts/v6_delivery_probe.py",
    "scripts/v6_delivery_report.py",
    "src/inkling_duplex/apple_generation.py",
    "src/inkling_duplex/apple_scoring.py",
    "src/inkling_duplex/delivery_tokens.py",
    "src/inkling_duplex/qwen_audio_bridge.py",
    "src/inkling_duplex/qwen_audio_runtime.py",
)


def key(record):
    raw = json.dumps(
        record, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    return hashlib.sha256(raw.encode()).hexdigest()


def options(pair, render, encode, stops):
    a, b = pair
    if (
        a["split"] != "test"
        or b["split"] != "test"
        or a["text"] != b["text"]
        or a["utterance_id"] != b["utterance_id"]
    ):
        raise ValueError("Expected a held same-wording pair")
    prompt = data.token_prompt(render, a["text"], data.TABLE["tokens"])
    text = data.token_prompt(render, a["text"], 0)
    choices = sorted((a["teacher_response"], b["teacher_response"]), key=str.encode)
    answers = [data.target_tokens(encode, x, stops) for x in choices]
    if (
        max(len(prompt), len(text)) > data.TRAINING["max_prompt"]
        or max(map(len, answers)) > data.TRAINING["max_reply"]
        or 2 * len(prompt) + sum(map(len, answers)) > data.TRAINING["max_training_pair_tokens"]
    ):
        raise ValueError("Oversized scoring pair")
    return {"audio": prompt, "text": text, "answers": answers}


def assignments(probabilities, index):
    if set(probabilities) != set(MODELS) or index < 0:
        raise ValueError("Incomplete delivery controls")
    cfg = {}
    for name in MODELS:
        q = probabilities[name][index]
        if q.shape != (K,) or np.any(q < 0) or not np.isfinite(q).all() or abs(q.sum() - 1) > 1e-8:
            raise ValueError("Expected a normalized distribution")
        cfg[name] = ("requested", q.tolist())
    q = cfg[WIDE][1]
    cfg["hard_wide"] = ("requested", np.eye(K)[np.argmax(q)].tolist())
    cfg["randomized_wide"] = ("randomized", q)
    cfg["text"] = (None, None)
    cfg["uniform"] = ("requested", [1 / K] * K)
    if set(cfg) != set(ARMS) - {"oracle"}:
        raise ValueError("Unexpected generation conditions")
    return cfg


def request(pair, setting):
    study, q = setting
    return {
        "ids": pair["text" if study is None else "audio"],
        "answers": pair["answers"],
        "study": study,
        "weights": np.asarray(q, np.float32).tolist() if q is not None else None,
    }


def validate(row, stops):
    if set(row) != {"tokens", "scores"}:
        raise ValueError("Unexpected response fields")
    scores = row["scores"]
    seq = row["tokens"]
    if (
        len(scores) != 2
        or any(not math.isfinite(v) or v > 0 for v in scores)
        or not 0 < len(seq) <= LIMIT
        or any(type(x) is not int or x < 0 for x in seq)
        or set(seq[:-1]) & set(stops)
        or (seq[-1] not in stops and len(seq) != LIMIT)
    ):
        raise ValueError("Invalid scores or unaccounted decoding stop")


@torch.inference_mode()
def generate(model, tables, case, stops):
    prompt = torch.tensor([case["ids"]])
    answers = torch.from_numpy(data.right_pad(case["answers"], data.TRAINING["max_reply"])).long()
    features = {}
    if case["study"] is not None:
        features = {
            "bridge": tables[case["study"]],
            "slots": torch.tensor([case["weights"]], dtype=torch.float32),
        }
    sequence, _, _ = model.generate(prompt, PAD, stops, LIMIT, **features)
    scores = score_answers(model, prompt, answers, PAD, **features)
    return {"tokens": list(sequence), "scores": scores.tolist()}


def submit(folder, case, stamp, run, stops):
    ident = key(case)
    ticket = folder / (ident + ".start")
    path = folder / (ident + ".json")
    if not ticket.exists():
        if run is None or path.exists():
            raise ValueError("Missing generation reservation")
        with ticket.open("x") as f:
            f.write(stamp)
            f.flush()
            os.fsync(f.fileno())
        result = run(case)
        validate(result, stops)
        entry = {"stamp": stamp, "id": ident, "payload": result}
        data.ps.write_json(path, entry | {"digest": key(entry)})
    if ticket.read_text() != stamp:
        raise ValueError("Generation plan changed during capture")
    if not path.exists():
        return {"failure": "interrupted"}
    item = json.loads(path.read_bytes())
    digest = item.pop("digest")
    if item["id"] != ident or item["stamp"] != stamp or digest != key(item):
        raise ValueError("Generated response failed verification")
    result = item["payload"]
    validate(result, stops)
    return result


def requests(panel, probabilities, oracle, render, encode, stops):
    schedule = []
    for i, pair in enumerate(panel):
        prompt = options(pair, render, encode, stops)
        for j, member in enumerate(pair):
            if oracle:
                target = probe.NAMES.index(member["delivery"])
                config = {"oracle": ("requested", np.eye(K)[target].tolist())}
            else:
                config = assignments(probabilities, 2 * i + j)
            schedule.append({name: request(prompt, setting) for name, setting in config.items()})
    return schedule


def stage(oracle):
    return "requested" if oracle else "predictions"


def roster():
    groups = src.pairs(src.read_index(), src.DATA["totals"])
    panel = groups["test"]
    meta = feats.panel("test")
    if (
        len(panel) != PLAN["primary"]["denominator"]
        or len(panel) != meta["pairs"]
        or feats.order(panel) != meta["order"]
        or len({x["family_id"] for x, _ in panel}) != PLAN["primary"]["expected_clusters"]
    ):
        raise ValueError("Acoustic and reference orders disagree")
    return panel


def plan(oracle):
    locks = ["posteriors", "tables", "language"]
    if oracle:
        data.read("predictions")
        locks.append("predictions")
    stamp = {
        "locks": {k: data.ps.committed(data.receipt(k)) for k in locks},
        "code": data.pins(SOURCES),
        "weights": call.WEIGHTS,
        "phase": stage(oracle),
        "design_hash": data.ps.committed(data.DESIGN),
    }
    render, encode, stops = data.reply.tokenizer()
    if data.read("language")["stops"] != stops:
        raise ValueError("Unexpected stop markers")
    banks = report.tables()
    estimated = probe.posteriors() if not oracle else None
    schedule = requests(roster(), estimated, oracle, render, encode, stops)
    unique = {}
    ids = []
    for row in schedule:
        keys = {}
        for name, case in row.items():
            ident = key(case)
            unique.setdefault(ident, case)
            keys[name] = ident
        ids.append(keys)
    stamp.update(
        schedule=key(ids),
        stops=stops,
        physical=len(unique),
        logical=sum(len(row) for row in ids),
        rows=len(ids),
    )
    return banks, unique, ids, stamp


def record(rows, outputs, stamp):
    if {k for row in rows for k in row.values()} != set(outputs):
        raise ValueError("Incomplete response ledger")
    return stamp | {
        "failures": sum("failure" in x for x in outputs.values()),
        "digest": key(outputs),
    }


def ledger(oracle, seconds=None, freeze=False):
    banks, jobs, rows, stamp = plan(oracle)
    folder = ROOT / stage(oracle)
    folder.mkdir(exist_ok=True, parents=True)
    source = key(stamp)
    result = {}
    run = None
    if seconds is not None:
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("Expected finite capture budget")
        data.ps.write_json(folder / "plan.json", stamp)
        if any(not (folder / (i + ".start")).exists() for i in jobs):
            model = reply.load_decoder("mlx")
            run = partial(generate, model, banks, stops=stamp["stops"])
    if json.loads((folder / "plan.json").read_bytes()) != stamp:
        raise ValueError("Prediction identity changed")
    begin = time.monotonic()
    dispatched = 0
    for ident, case in jobs.items():
        fresh = not (folder / (ident + ".start")).exists()
        if seconds is not None and fresh and time.monotonic() - begin >= seconds:
            print("partial", len(result), len(jobs), flush=True)
            return None
        result[ident] = submit(folder, case, source, run, stamp["stops"])
        if seconds is not None and fresh:
            dispatched += 1
            if dispatched % 50 == 0:
                print(
                    "capture",
                    len(result),
                    len(jobs),
                    round(time.monotonic() - begin, 2),
                    flush=True,
                )
    summary = record(rows, result, stamp)
    name = stage(oracle)
    if seconds is not None or freeze:
        print(
            name,
            stamp["rows"],
            stamp["logical"],
            stamp["physical"],
            summary["failures"],
            summary["digest"],
        )
        if freeze:
            data.seal(name, summary)
        return None
    if data.read(name) != summary | {"design": stamp["design_hash"]}:
        raise ValueError("Changed responses after sealing")
    return [{arm: result[identity] for arm, identity in row.items()} for row in rows]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["capture", "freeze"])
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--seconds", type=float, default=3600)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "capture":
        with acquire_gpu("v6 delivery table"):
            ledger(args.oracle, seconds=args.seconds)
    else:
        ledger(args.oracle, freeze=True)
