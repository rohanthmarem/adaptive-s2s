import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np

from scripts import v6_prosem as ps
from scripts import v6_prosem_audio as audio
from scripts import v6_reply_corpus as corpus

ROOT = corpus.ROOT / "anchored"
DESIGN = ps.RESULTS / "anchored_plan.json"
PREDICTIONS = ps.RESULTS / "anchored_predictions.json"
RESULT = ps.RESULTS / "anchored_dev.json"
PLAN = json.loads(DESIGN.read_bytes())
MARKERS = corpus.PLAN["frozen"]["audio_start_pad_end"]
PAD = corpus.PLAN["frozen"]["pad"]
SOURCES = (
    "scripts/v6_anchored.py",
    "scripts/v6_anchored_score.py",
    "scripts/v6_reply.py",
    "scripts/v6_reply_corpus.py",
    "scripts/v6_reply_data.py",
    "scripts/v6_reply_report.py",
    "scripts/v6_translate_metrics.py",
    "src/inkling_duplex/anchored_generation.py",
    "src/inkling_duplex/apple_generation.py",
    "src/inkling_duplex/timed_bridge.py",
)
ROLES = {
    "text": ("text", None, False),
    "audio": ("audio", "paired", False),
    "anchored": ("blend", "paired", False),
    "anchored_zero": ("blend", "paired", True),
    "anchored_shuffled": ("blend", "shuffled", False),
    "continued": ("audio", "continued", False),
    "continued_anchored": ("blend", "continued", False),
    "wide": ("audio", "wide", False),
    "wide_anchored": ("blend", "wide", False),
    "wide_anchored_shuffled": ("blend", "wide_shuffled", False),
}


def role(name):
    if name not in ROLES:
        raise ValueError("Unknown anchored decoding condition")
    return ROLES[name]


def schedule():
    branches = PLAN["branches"]
    if list(ROLES) != branches:
        raise ValueError("Anchored conditions changed")
    rng = random.Random(PLAN["order_seed"])
    result = []
    for item in rng.sample(range(PLAN["recordings"]), PLAN["recordings"]):
        for name in rng.sample(branches, len(branches)):
            result.append({"ordinal": len(result), "name": name, "item": item})
    return result


def unpad(row):
    count = int(np.count_nonzero(row != PAD))
    if (
        count == 0
        or np.any(row[:count] < 0)
        or np.any(row[:count] == PAD)
        or np.any(row[count:] != PAD)
    ):
        raise ValueError("Invalid reply prompt padding")
    return row[:count].tolist()


def check_prompts(text, audio_prompt, counts):
    start, slot, end = MARKERS
    if any(x.ndim != 2 or x.dtype.kind != "i" for x in (text, audio_prompt)):
        raise ValueError("Expected a batch of integer prompt IDs")
    for t, a, n in zip(text, audio_prompt, counts, strict=True):
        plain, acoustic = unpad(t), unpad(a)
        if set(plain).intersection(MARKERS) or n < 1 or acoustic.count(start) != 1:
            raise ValueError("Unexpected acoustic prefix")
        first = acoustic.index(start)
        target = [start] + [slot] * int(n) + [end]
        if acoustic[first : first + len(target)] != target:
            raise ValueError("Token span does not match the active chunks")
        if acoustic[:first] + acoustic[first + len(target) :] != plain:
            raise ValueError("The two branches must use identical text tokens")


def verified():
    from scripts import v6_reply_data as inputs
    from scripts import v6_reply_report as report

    manifest, locks = report.verified_locks()
    panel = corpus.panels()["val"]
    split = manifest["inputs"]["val"]
    if split["order"] != corpus.fingerprint(panel) or manifest["folds"] != ps.digest(corpus.META):
        raise ValueError("Changed reply development data")
    actor_scripts = {(r["speaker"], r["script_id"]) for r in panel["clips"]}
    if (
        corpus.describe(panel) != corpus.PLAN["cohort"]["val"]
        or len(actor_scripts) != PLAN["actors_scripts"]
        or len(panel["clips"]) != PLAN["recordings"]
        or len(panel["pairs"]) != PLAN["pairs"]
        or set(panel["choices"]) != set(PLAN["topic_terms"])
    ):
        raise ValueError("Unexpected development panel")

    def load(key):
        item = split["data"][key]
        return audio.load(corpus.ROOT / "inputs" / item["file"], item["sha"])

    slots = {k: load(k)[k] for k in ("small", "continued", "wide")}
    counts = np.count_nonzero(slots["small"][:, :, -3] > 0, axis=1)
    for values in slots.values():
        if not np.array_equal(values[:, :, -4:], slots["small"][:, :, -4:]):
            raise ValueError("Mismatched chunk statistics")
    table = load("language")
    render, encode, stops = inputs.tokenizer()
    expected = inputs.language(panel, counts, render, encode, stops[0], False)
    if (
        stops != manifest["stops"]
        or table.keys() != expected.keys()
        or any(not np.array_equal(table[k], v) for k, v in expected.items())
    ):
        raise ValueError("Development prompts differ from the inputs used in training")
    check_prompts(table["text"], table["audio"], counts)
    return panel, stops, table, slots, locks


def provenance(stops):
    return {
        "plan": ps.committed(DESIGN),
        "dependencies": {name: ps.committed(Path(name)) for name in SOURCES},
        "locks": {
            k: ps.committed(corpus.receipt(k))
            for k in ("inputs", "mechanism_predictions", "capacity_predictions")
        },
        "stops": stops,
        "order": corpus.fingerprint(schedule()),
    }


def validate(answer, blend, stops):
    if set(answer) != {"tokens", "first", "elapsed", "changes"}:
        raise ValueError("Unexpected anchored output fields")
    ids = answer["tokens"]
    changes = answer["changes"]
    if (
        not isinstance(ids, list)
        or not 0 < len(ids) <= PLAN["limit"]
        or any(
            type(i) is not int or not 0 <= i < 248320 or (i == PAD and i not in stops) for i in ids
        )
        or set(ids[:-1]).intersection(stops)
        or (len(ids) < PLAN["limit"] and ids[-1] not in stops)
        or not 0 < answer["first"] <= answer["elapsed"]
        or not math.isfinite(answer["elapsed"])
    ):
        raise ValueError("Bad generation termination or timing")
    if blend:
        if (
            not isinstance(changes, list)
            or len(changes) != 2
            or any(type(x) is not int or not 0 <= x <= len(ids) for x in changes)
        ):
            raise ValueError("Invalid conditional choice counts")
    elif changes is not None:
        raise ValueError("Single-path decoding cannot report mixture choices")


def result_path(folder, step, stage):
    return folder / f"{step['ordinal']:04d}.{stage}.json"


def read_records(folder, origin, order, *, partial=False):
    rows = []
    token = corpus.fingerprint(origin)
    permitted = set()
    for position, step in enumerate(order):
        if step["ordinal"] != position:
            raise ValueError("Changed execution order")
        request = result_path(folder, step, "request")
        answer = result_path(folder, step, "answer")
        if partial and not request.exists():
            break
        if not request.exists() or json.loads(request.read_bytes()) != {"plan": token, **step}:
            raise ValueError("Missing or changed request")
        permitted.add(request)
        if not answer.exists():
            rows.append({**step, "failed": True})
            continue
        permitted.add(answer)
        result = json.loads(answer.read_bytes())
        if result.pop("request") != ps.digest(request):
            raise ValueError("Wrong anchored response for request")
        validate(result, role(step["name"])[0] == "blend", origin["stops"])
        rows.append({**step, "failed": False, **result})
    if set(folder.glob("*.json")) != permitted:
        raise ValueError("Unexpected or out-of-sequence artifact")
    return rows


def run_pending(folder, origin, order, generate, seconds=math.inf):
    end = time.monotonic() + seconds
    if not seconds >= 0:
        raise ValueError("Invalid capture duration")
    done = read_records(folder, origin, order, partial=True)
    token = corpus.fingerprint(origin)
    for step in order[len(done) :]:
        if time.monotonic() >= end:
            break
        request = result_path(folder, step, "request")
        ps.write_json(request, {"plan": token, **step})
        response = generate(step)
        validate(response, role(step["name"])[0] == "blend", origin["stops"])
        ps.write_json(
            result_path(folder, step, "answer"), {"request": ps.digest(request), **response}
        )
        if (step["ordinal"] + 1) % len(ROLES) == 0:
            print(step["ordinal"] + 1, "of", len(order), flush=True)


def capture(seconds):
    import torch

    from inkling_duplex.anchored_generation import generate
    from inkling_duplex.timed_bridge import TimedBridge, validate_mask
    from scripts import v6_reply as reply
    from scripts.local_gpu import acquire_gpu

    torch.set_num_threads(1)
    if PREDICTIONS.exists():
        raise ValueError("The development generation is sealed")
    _, stops, table, arrays, locks = verified()
    origin = provenance(stops)
    order = schedule()
    if len(read_records(ROOT, origin, order, partial=True)) == len(order):
        print("No unreserved calls")
        return
    x = {name: torch.from_numpy(a) for name, a in arrays.items()}
    masks = {key: validate_mask(v) for key, v in x.items()}
    bridges = {}
    for study, record in locks.items():
        for key in corpus.PLAN["studies"][study]:
            if key in {v[1] for v in ROLES.values()}:
                file = reply.bridge_path(study, key, record)
                bridges[key] = TimedBridge.restore(
                    torch.load(file, map_location="cpu", weights_only=True)
                ).eval()

    def prompt(which, i):
        return torch.tensor([unpad(table[which][i])], dtype=torch.long)

    with torch.inference_mode(), acquire_gpu("v6 anchored development"):
        decoder = reply.load_decoder("mlx")

        def infer(step):
            mode, key, zero = role(step["name"])
            j = step["item"]
            changes = None
            if mode == "text":
                ids, first, elapsed = decoder.generate(prompt("text", j), PAD, stops, PLAN["limit"])
            else:
                width = corpus.PLAN["arms"][key][0]
                features = {
                    "bridge": bridges[key],
                    "slots": x[width][j : j + 1, masks[width][j]],
                    "zero": zero,
                }
                utterance = prompt("audio", j)
                if mode == "audio":
                    ids, first, elapsed = decoder.generate(
                        utterance, PAD, stops, PLAN["limit"], **features
                    )
                else:
                    reply_row = generate(
                        decoder,
                        prompt("text", j),
                        utterance,
                        features,
                        PAD,
                        stops,
                        PLAN["limit"],
                        weight=PLAN["weight"],
                        floor=PLAN["floor"],
                    )
                    ids, first, elapsed = reply_row.tokens, reply_row.first, reply_row.elapsed
                    changes = [reply_row.changed_from_text, reply_row.changed_from_audio]
            return {"tokens": ids, "first": first, "elapsed": elapsed, "changes": changes}

        run_pending(ROOT, origin, order, infer, seconds)


def verify_output(folder=ROOT):
    panel, stops, _, _, _ = verified()
    origin = provenance(stops)
    rows = read_records(folder, origin, schedule())
    info = {
        "inputs": origin,
        "rows": corpus.fingerprint(rows),
        "n": len(rows),
        "failed": sum(row["failed"] for row in rows),
    }
    return info, panel, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("validate", "capture", "freeze"))
    parser.add_argument("--seconds", type=float, default=600)
    args = parser.parse_args()
    if args.action == "validate":
        panel, stops, _, _, _ = verified()
        print(corpus.describe(panel), len(schedule()), provenance(stops)["order"])
    elif args.action == "capture":
        capture(args.seconds)
    else:
        receipt, _, _ = verify_output()
        ps.write_json(PREDICTIONS, receipt)
        print(receipt["n"], receipt["failed"], receipt["rows"])


if __name__ == "__main__":
    main()
