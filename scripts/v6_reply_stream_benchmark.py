import argparse
import hashlib
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch

from scripts import v6_reply_stream as stream

PLAN = stream.PLAN
reply = stream.reply
ps = stream.ps
FILES = (
    "scripts/v6_reply_stream_benchmark.py",
    "scripts/v6_reply_stream.py",
    "scripts/v6_reply_stream_score.py",
    "scripts/v6_reply.py",
    "src/inkling_duplex/reply_lora.py",
    "src/inkling_duplex/apple_reply_adapter.py",
    "src/inkling_duplex/apple_generation.py",
    "src/inkling_duplex/acoustic_generation.py",
    "src/inkling_duplex/timed_bridge.py",
    "src/inkling_duplex/utterance_bridge.py",
    "src/adaptive_s2s/affect_runtime.py",
)


def output(name, backend):
    if name not in PLAN["models"] or backend not in PLAN["generation"]["modes"]:
        raise ValueError("Unregistered validation run")
    return stream.ROOT / name / (backend + ".json")


def reference(name):
    lock = stream.DESIGN.with_name(PLAN["models"][name]["source"])
    files = [stream.DESIGN, stream.corpus.receipt("inputs"), lock, *map(Path, FILES)]
    return {str(path): ps.committed(path) for path in files}


def runtime():
    return {
        "host": [platform.machine(), platform.mac_ver()[0]],
        "packages": {k: version(k) for k in ("torch", "transformers", "mlx", "mlx-lm")},
    }


def sequence(model, backend, prompt, features, stops, limit):
    from inkling_duplex.acoustic_generation import greedy_tokens

    pad = reply.PLAN["frozen"]["pad"]
    if backend == "torch":
        ids, lengths = greedy_tokens(model, prompt, pad, stops, limit, **features)
        return ids[0, : lengths.item()].tolist()
    return model.generate(prompt, pad, stops, limit, **features)[0]


def signature(values):
    return hashlib.sha256(values.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def capture(model, backend, case, rows, weights, vocab, stops):
    index, mode = case
    prompts, values, error = rows[index]
    prompt = prompts[mode]
    features = {"bridge": weights.bridge, "slots": values, "zero": False} if mode == "audio" else {}
    limit = reply.PLAN["decoding"]["max_new_tokens"]
    start = perf_counter()
    first = sequence(model, backend, prompt, features, stops, 1)
    first_s = perf_counter() - start
    cpu = process_time()
    start = perf_counter()
    ids = sequence(model, backend, prompt, features, stops, limit)
    full_s = perf_counter() - start
    cpu_s = process_time() - cpu
    decoded = reply.decode(vocab, ids, stops)
    if not ids or first != ids[:1]:
        raise ValueError("Unstable greedy generation")
    return {
        "index": index,
        "mode": mode,
        "tokens": ids,
        "first_s": first_s,
        "full_s": full_s,
        "cpu_s": cpu_s,
        "speakable": decoded["speakable"],
        "limited": decoded["limited"],
        "prompt_sha": signature(prompt),
        "features_sha": signature(values) if features else None,
        "prompt_length": prompt.shape[1],
        "slots": values.shape[1] if features else 0,
        "slot_error": error if features else 0,
    }


def schedule():
    return [(i, "audio") for i in range(50)] + [(i, "text") for i in range(0, 50, 5)]


@torch.inference_mode()
def run(name, backend):
    target = output(name, backend)
    if target.exists():
        raise FileExistsError(target)
    pins = reference(name)
    host = runtime()
    torch.set_num_threads(1)
    stamp = stream.verified()
    render, vocab, stops = stream.language(stamp)
    start = perf_counter()
    runtime_model = stream.encoder(name, stamp)
    rows = stream.validation(name, runtime_model, render, stamp)
    extraction_s = perf_counter() - start
    del runtime_model
    print(name, backend, "validated", len(rows), max(x[-1] for x in rows), flush=True)
    started = perf_counter()
    weights = stream.checkpoint(name)
    model = reply.load_decoder(stream.engine(backend))
    load_s = perf_counter() - started

    def measure(case):
        return capture(model, backend, case, rows, weights, vocab, stops)

    cases = schedule()
    original = [measure(case)["tokens"] for case in cases[:2]]
    started = perf_counter()
    with weights.connect(model, backend):
        attach_s = perf_counter() - started
        warm = measure(cases[0])
        results = []
        for item in cases:
            results.append(measure(item))
            if len(results) % 10 == 0:
                print(name, backend, len(results), round(perf_counter() - started, 2), flush=True)
    restored = [measure(case)["tokens"] for case in cases[:2]]
    if original != restored or warm["tokens"] != results[0]["tokens"] or reference(name) != pins:
        raise ValueError("Changed disabled path, warmup replay or source")
    record = {
        "encoder": name,
        "backend": backend,
        "weights": weights.digest,
        "pins": pins,
        "runtime": host,
        "stops": stops,
        "load_s": load_s,
        "attach_s": attach_s,
        "validation_s": extraction_s,
        "disabled": original,
        "restored": restored,
        "warm": warm,
        "rows": results,
    }
    ps.write_json(target, record)
    print(
        name, backend, "sealed", ps.digest(target), np.median([r["full_s"] for r in results[:50]])
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("encoder", choices=PLAN["models"])
    parser.add_argument("backend", choices=PLAN["generation"]["modes"])
    args = parser.parse_args()
    with stream.lease(args.backend):
        run(args.encoder, args.backend)
