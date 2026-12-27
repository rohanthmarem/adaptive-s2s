import argparse
import gc
import json
from pathlib import Path

import numpy as np

from scripts import v6_prosem as ps
from scripts import v6_reply_corpus as corpus
from scripts import v6_reply_data as data
from scripts import v6_voice_wiring as wiring
from scripts.v6_reply import SYSTEM, bridge_path

DESIGN = ps.RESULTS / "local_reply_plan.json"
PLAN = json.loads(DESIGN.read_bytes())
SOURCE = Path("out/phase6/wiring_32.jsonl")
ROOT = Path("out/encoder_v6/local_replies")
EPS = PLAN["comparisons"]["margin"]


def panel(rows):
    pairs = wiring.design(rows)
    replies = {}
    for row in rows:
        key = row["script_id"]
        if (
            row["recording_setup"] != rows[0]["recording_setup"]
            or row["system_prompt"] != SYSTEM
            or row["needs_audio"] is not True
            or len(row["history"]) != 1
            or row["history"][0]["role"] != "assistant"
            or not row["target_reply"].strip()
        ):
            raise ValueError("Unexpected recording or control")
        options = replies.setdefault(key, {})
        if row["target_reply"] != options.setdefault(row["delivery"], row["target_reply"]):
            raise ValueError("Inconsistent author target within script")
    choices = {key: sorted(set(options.values())) for key, options in replies.items()}
    if any(len(x) != 2 for x in choices.values()):
        raise ValueError("Expected contrasting reference replies")
    return {"clips": rows, "pairs": pairs, "choices": choices}


def summarize(parts, scores, text, counts):
    rows = parts["clips"]
    if (
        scores.shape != (len(rows), 2)
        or text.shape != scores.shape
        or not np.isfinite([scores, text]).all()
        or counts.shape != (len(rows),)
        or not np.issubdtype(counts.dtype, np.integer)
        or min(counts) < 1
    ):
        raise ValueError("Invalid local reply evidence")
    stats = []
    for i, j in parts["pairs"]:
        first = rows[i]
        options = parts["choices"][first["script_id"]]
        a = options.index(first["target_reply"])
        b = 1 - a
        if not np.array_equal(text[i], text[j]):
            raise ValueError("Shared language yielded different text scores")
        m = float(scores[i, a]) - float(scores[i, b])
        n = float(scores[j, b]) - float(scores[j, a])
        delta = float(text[i, a]) - float(text[i, b])
        stats.append(
            {
                "slot": first["speaker"],
                "script": first["script_id"],
                "both": m > EPS and n > EPS,
                "both_wrong": m < -EPS and n < -EPS,
                "individual": int(m > EPS) + int(n > EPS),
                "assignment": m + n > EPS,
                "assignment_ties": abs(m + n) <= EPS,
                "residual": m - delta > EPS and n + delta > EPS,
                "duration_assignment": int(counts[i] > counts[j]),
                "equal": counts[i] == counts[j],
                "margin": (m + n) / 2,
            }
        )

    def total(items):
        return {
            "pairs": len(items),
            "margin": sum(v["margin"] for v in items) / len(items) if items else None,
            **{
                k: sum(int(x[k]) for x in items)
                for k in (
                    "both",
                    "both_wrong",
                    "individual",
                    "assignment",
                    "assignment_ties",
                    "residual",
                    "duration_assignment",
                )
            },
        }

    def grouped(k):
        return [
            total([v for v in stats if v[k] == level]) for level in sorted({v[k] for v in stats})
        ]

    return total(stats) | {
        "equal_count": total([v for v in stats if v["equal"]]),
        "by_slot": grouped("slot"),
        "by_script": grouped("script"),
    }


def recordings():
    rows = list(map(json.loads, SOURCE.read_text().splitlines()))
    parts = panel(rows)
    check = PLAN["inputs"]
    if (
        len(parts["pairs"]) != check["groups"]
        or len(parts["choices"]) != check["scripts"]
        or len({x["speaker"] for x in rows}) != check["recording_slots"]
    ):
        raise ValueError("Previous recordings changed")
    signals = wiring.read(rows)
    if any(x.ndim != 1 or not np.isfinite(x).all() for x in signals):
        raise ValueError("Invalid local recording")
    return parts, [wiring.windows(x) for x in signals]


def inputs(parts, waves, stamp):
    import torch

    from scripts.v6_detroit_cache import restore

    render, encode, stops = data.tokenizer()
    if (
        stamp["tokenizer"] != data.qd.vocabulary_pins()
        or stamp["dependencies"] != data.dependencies()
        or stops != stamp["stops"]
    ):
        raise ValueError("Changed training settings")
    collections = {}
    for view in PLAN["views"]:
        features = data.frames.acoustics([v[view] for v in waves])
        counts = (features["length"] + 3) // 4
        lang = data.language(parts, counts, render, encode, stops[0], True)
        for a, b in parts["pairs"]:
            if not np.array_equal(lang["text"][a], lang["text"][b]):
                raise ValueError("Unmatched language inputs")
        collections[view] = (
            features,
            {k: torch.as_tensor(v, dtype=torch.long) for k, v in lang.items()},
            counts,
        )
    for key, width in data.ENCODERS.items():
        model, sha = restore(key)
        if sha != stamp["encoders"][key]:
            raise ValueError("Unexpected encoder weights")
        for features, fields, _ in collections.values():
            hidden = data.frames.encode(model, features, width)
            fields[key] = torch.from_numpy(data.pack(hidden, features))
            if key == "small":
                fields["fixed"] = torch.from_numpy(data.equal_time(hidden, features["length"]))
        del model
    return {view: (fields, counts) for view, (_, fields, counts) in collections.items()}


def load_bridge(name, records):
    import torch

    from inkling_duplex.timed_bridge import TimedBridge

    if name == "text":
        return None
    arm = "paired" if name == "constant" else name
    study = next(s for s, values in corpus.PLAN["studies"].items() if arm in values)
    path = bridge_path(study, arm, records[study])
    return TimedBridge.restore(torch.load(path, map_location="cpu", weights_only=True)).eval()


def evaluate(lm, bridge, fields, name):
    import torch

    from inkling_duplex.acoustic_generation import sequence_log_probabilities
    from scripts import v6_reply_gpu as gpu

    zero = name == "constant"
    prompt = fields[{"text": "text", "fixed": "fixed_audio"}.get(name, "audio")]
    options = fields["candidates"]
    length = options.shape[0]
    if options.ndim != 3 or options.shape[1] != 2 or length != len(prompt):
        raise ValueError("Expected two candidates per recording")
    if name == "text" or zero:
        keys = torch.cat((prompt, options.flatten(1)), dim=1)
        _, chosen, inverse = np.unique(keys.numpy(), axis=0, return_index=True, return_inverse=True)
        order = torch.from_numpy(chosen)
    else:
        order = torch.arange(length)
        inverse = np.arange(length)
    slots = None if name == "text" else gpu.features(fields, "paired" if zero else name)
    pad = corpus.PLAN["frozen"]["pad"]
    predictions = []
    for batch in order.split(2):
        x = batch.repeat_interleave(2)
        scores = sequence_log_probabilities(
            lm,
            prompt[x],
            options[batch].flatten(0, 1),
            pad,
            bridge,
            slots[x] if slots is not None else None,
            zero,
            chunk=corpus.PLAN["training"]["vocab_chunk"],
        )
        predictions.append(scores.detach().cpu().reshape(-1, 2))
    return torch.cat(predictions).numpy()[inverse.reshape(-1)]


def source_hashes():
    files = (
        DESIGN,
        Path("scripts/v6_local_reply.py"),
        Path("scripts/v6_voice_wiring.py"),
        Path("scripts/v6_reply.py"),
        Path("scripts/v6_reply_gpu.py"),
        Path("src/inkling_duplex/acoustic_generation.py"),
        Path("src/inkling_duplex/timed_bridge.py"),
        *(corpus.receipt(s + "_predictions") for s in corpus.PLAN["studies"]),
    )
    return {p.name: ps.committed(p) for p in files}


def checked(archive, identity):
    item = json.loads(archive.read_bytes())
    if item["identity"] != identity:
        raise ValueError("Changed recording or adapter")
    values = np.asarray(item["scores"])
    if values.shape != (2 * PLAN["inputs"]["groups"], 2) or not np.isfinite(values).all():
        raise ValueError("Incomplete local replay")
    return values


def run(seconds):
    import time

    import torch

    from scripts import v6_turn_reply as call
    from scripts.v6_reply_report import verified_locks

    start = time.monotonic()
    torch.set_num_threads(1)
    versions = source_hashes()
    stamp, records = verified_locks()
    parts, waves = recordings()
    local = corpus.fingerprint(
        [ps.digest(SOURCE), *[ps.digest(Path(row["audio_path"])) for row in parts["clips"]]]
    )
    with torch.inference_mode():
        batches = inputs(parts, waves, stamp)
        gc.collect()
        lm = call.language(call.snapshot())
        results = {}
        for view, (fields, counts) in batches.items():
            by_arm = {}
            for name in PLAN["comparisons"]["models"]:
                key = "shared" if name == "text" else view
                archive = ROOT / (key + "_" + name + ".json")
                identity = {
                    "versions": versions,
                    "weights": call.WEIGHTS,
                    "local": local,
                    "view": key,
                    "arm": name,
                }
                if not archive.exists():
                    if time.monotonic() - start > seconds:
                        print("Paused at", view, name, flush=True)
                        return
                    bridge = load_bridge(name, records)
                    values = evaluate(lm, bridge, fields, name)
                    ps.write_json(archive, {"scores": values.tolist(), "identity": identity})
                    print("stored", key, name, round(time.monotonic() - start, 1), flush=True)
                by_arm[name] = checked(archive, identity)
            results[view] = {
                k: summarize(parts, v, by_arm["text"], counts) for k, v in by_arm.items()
            }
        ps.write_json(
            ROOT / "summary.json",
            {"versions": versions, "weights": call.WEIGHTS, "results": results},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, default=1800)
    run(parser.parse_args().seconds)
