import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from inkling_duplex import bounded_reply as br
from inkling_duplex.timed_bridge import validate_mask
from scripts import v6_reply_stream_benchmark as bench

stream = bench.stream
corpus = stream.corpus
ps = stream.ps
DESIGN = corpus.DESIGN.with_name("reply_bound_plan.json")
LOCK = DESIGN.with_name("reply_bound_predictions.json")
PLAN = json.loads(DESIGN.read_bytes())
ARMS = tuple(PLAN["arms"])
RULES = PLAN["schedule"]
ROOT = corpus.ROOT / "bound"
PAD = corpus.PLAN["frozen"]["pad"]
FILES = (
    DESIGN,
    Path("scripts/v6_reply_bound.py"),
    Path("scripts/v6_reply_bound_seal.py"),
    Path("src/inkling_duplex/bounded_reply.py"),
    Path("experiments/policy/reply_bound/protocol.json"),
    Path("experiments/policy/reply_small/protocol.json"),
    Path("scripts/v6_reply_data.py"),
    Path("scripts/v6_reply_corpus.py"),
)


def donors(count, pairs):
    groups = defaultdict(list)
    used = set()
    for i, j in pairs:
        if i == j or min(i, j) < 0 or max(i, j) >= count or j in used:
            raise ValueError("Non-unique contrast endpoints")
        used.add(j)
        groups[i].append(j)
    if groups.keys() & used or groups.keys() | used != set(range(count)) or count < 2:
        raise ValueError("Expected disjoint comparison stars covering every recording")
    result = [-1] * count
    for k, other in groups.items():
        order = sorted([k, *other], key=lambda i: hashlib.sha256(f"p24:{i}".encode()).digest())
        for i, j in zip(order, order[1:] + order[:1], strict=True):
            result[i] = j
    if sorted(result) != list(range(count)) or any(i == v for i, v in enumerate(result)):
        raise ValueError("Not a derangement")
    return result


def donor_digest(order):
    return hashlib.sha256(json.dumps(order, separators=(",", ":")).encode()).hexdigest()


def schedule(size):
    return [(i, ARMS[(i + j) % len(ARMS)]) for i in range(size) for j in range(len(ARMS))]


def unpadded(array, count):
    if array.ndim != 2 or array.shape[1] != 324 or array.dtype != np.float32:
        raise ValueError("Expected small streaming slots")
    value = torch.from_numpy(array).unsqueeze(0)
    if count < 1 or int(validate_mask(value).sum()) != count:
        raise ValueError("Mismatched prompt count")
    return value[:, :count].contiguous()


def provenance():
    if (
        {k: tuple(v) for k, v in PLAN["arms"].items()} != br.PATHS
        or PLAN["cap_nats"] != br.LIMIT
        or RULES["limit"] != corpus.PLAN["decoding"]["max_new_tokens"]
        or PLAN["weights"] != stream.PLAN["models"]["small"]
    ):
        raise ValueError("Different thresholds, decoder or model")
    return bench.reference("small") | {str(p): ps.committed(p) for p in FILES}


def examples(part, stamp, render):
    spec = stamp["inputs"][part]
    meta = corpus.panels()[part]
    clips = meta["clips"]
    if corpus.fingerprint(meta) != spec["order"]:
        raise ValueError("Order differs from original study")

    def field(key, names):
        r = spec["data"][key]
        path = corpus.ROOT / "inputs" / r["file"]
        if path.is_symlink() or ps.digest(path) != r["sha"]:
            raise ValueError("Unverified input")
        with np.load(path, allow_pickle=False) as data:
            return {k: data[k] for k in names}

    prompts = field("language", ("audio", "text"))
    slots = field("small", ("small",))["small"]
    if len(clips) != RULES["clips" if part == "test" else "dev"] or any(
        len(v) != len(clips) for v in [slots, *prompts.values()]
    ):
        raise ValueError("Missing data")
    if part == "test" and (
        len(meta["pairs"]) != RULES["main"] or len(meta["expressive_pairs"]) != RULES["other"]
    ):
        raise ValueError("Different delivery comparisons")
    order = donors(len(clips), meta["pairs"])
    output = []
    for i, row in enumerate(clips):
        if any(
            row[k] != clips[order[i]][k]
            for k in ("speaker", "script_id", "script_text", "system_prompt", "history")
        ):
            raise ValueError("Mismatched donor words, speaker or history")
        count = int((slots[i, :, -3] > 0).sum())
        values = unpadded(slots[i], count)
        ids = {}
        for mode, n in (("text", 0), ("audio", count)):
            tokens = render(
                system_prompt=row["system_prompt"],
                history=row["history"],
                user_text=row["script_text"],
                num_audio_tokens=n,
            )
            ids[mode] = stream.prompt_ids(tokens, prompts[mode][i])
        output.append((ids, values))
    return output, order


def paths(rows, order, index, bridge):
    prompt, slots = rows[index]
    donor = rows[order[index]][1]
    fields = {"T": (prompt["text"], {})}
    for name, values in (
        ("A", slots),
        ("C", br.replace_content(slots, bridge.center)),
        ("S", br.replace_content(slots, bridge.center, donor)),
    ):
        fields[name] = (prompt["audio"], {"bridge": bridge, "slots": values, "zero": False})
    return fields


def validate(model, weights, stamp, render, stops):
    rows, order = examples("val", stamp, render)
    reference = []
    for i in RULES["dev_check"]:
        inputs = paths(rows, order, i, weights.bridge)
        for mode in ARMS:
            item = br.generate(model, mode, inputs, PAD, stops, RULES["limit"])
            if mode in ("text", "audio"):
                name = br.PATHS[mode][0]
                prompt, kwargs = inputs[name]
                expected = bench.sequence(model, "mlx", prompt, kwargs, stops, RULES["limit"])
                if item["tokens"] != expected:
                    raise ValueError("Changed native greedy path")
            reference.append(item["tokens"])
    return donor_digest(reference)


@torch.inference_mode()
def capture(trial, seconds):
    start = perf_counter()
    torch.set_num_threads(1)
    if (
        trial not in RULES["trials"]
        or LOCK.exists()
        or (trial == "repeat" and not (ROOT / "primary.json").is_file())
    ):
        raise ValueError("Invalid repeat order")
    pins = provenance()
    stamp = stream.verified()
    render, _, stops = stream.language(stamp)
    weights = stream.checkpoint("small")
    model = stream.reply.load_decoder("mlx")
    host = bench.runtime()
    cap = RULES["limit"]
    with weights.connect(model, "mlx"):
        validation = validate(model, weights, stamp, render, stops)
        print(trial, "validation", validation, round(perf_counter() - start, 2), flush=True)
        rows, order = examples("test", stamp, render)
        meta = {
            "inputs": pins,
            "runtime": host,
            "model": weights.digest,
            "validation": validation,
            "donors": donor_digest(order),
            "stops": stops,
            "vocab": model.vocab,
            "trial": trial,
        }
        directory = ROOT / trial
        ps.write_json(directory / "metadata.json", meta)
        record = []
        for i, mode in schedule(len(rows)):
            p = directory / f"{i:03d}_{mode}.json"
            if p.is_file():
                item = json.loads(p.read_bytes())
            else:
                if seconds and perf_counter() - start >= seconds:
                    print(trial, "paused", len(record), flush=True)
                    return
                args = paths(rows, order, i, weights.bridge)
                generation = br.generate(model, mode, args, PAD, stops, cap)
                item = {"index": i, "mode": mode, **generation}
                ps.write_json(p, item)
            record.append(item)
            if len(record) % 60 == 0:
                print(trial, len(record), round(perf_counter() - start, 2), flush=True)
    if pins != provenance():
        raise ValueError("Code changed mid-capture")
    ps.write_json(ROOT / (trial + ".json"), {**meta, "generations": record})
    print(trial, "sealed", len(record), round(perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("trial", choices=RULES["trials"])
    cli.add_argument("--seconds", type=int)
    args = cli.parse_args()
    if args.seconds is not None and args.seconds < 1:
        raise ValueError("Invalid budget")
    with stream.lease("mlx"):
        capture(args.trial, args.seconds)
