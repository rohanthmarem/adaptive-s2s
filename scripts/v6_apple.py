import argparse
import platform
import time
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path

import torch

from inkling_duplex.acoustic_generation import greedy_tokens
from inkling_duplex.apple_generation import AppleDecoder
from scripts import v6_apple_report as report
from scripts import v6_prosem as ps
from scripts import v6_recorded_eval as recorded
from scripts import v6_turn_reply as call
from scripts.local_gpu import acquire_gpu

PLAN = report.PLAN
FILES = (
    "scripts/v6_apple.py",
    "scripts/v6_apple_report.py",
    "src/inkling_duplex/apple_generation.py",
    *recorded.LANGUAGE,
)


def prompts():
    from transformers import AutoTokenizer

    cohort = recorded.panel.roster("dev")
    (source, waves), (answer, decisions) = recorded.history("dev", cohort, ["source", "decisions"])
    sources = {s: call.projector("translate", s) for s in ps.SPEAKERS}
    vocab = AutoTokenizer.from_pretrained(call.qd.TOKENIZER, local_files_only=True)
    stops = [vocab.convert_tokens_to_ids(k) for k in call.cut.PLAN["decoding"]["stopping"]]
    if (
        len(stops) != len(set(stops))
        or not set(stops).issubset(vocab.all_special_ids)
        or list(recorded.ARMS) != PLAN["cohort"]["controls"]
        or len(waves) != PLAN["cohort"]["recordings"]
        or call.qd.CFG["model"] != PLAN["weights"]["checkpoint"]
        or call.qd.CFG["revision"] != PLAN["weights"]["revision"]
    ):
        raise ValueError("Unregistered decoder or dev cohort")
    items = []
    for key, (speaker, row) in sorted(recorded.keys(cohort).items()):
        bridge = sources[ps.other(speaker)]
        for arm in recorded.ARMS:
            packet = bytes.fromhex(waves[row["donor"] if arm == "swapped" else key]["packet"])
            mode = "audio" if arm == "swapped" else arm
            ids, features = call.prepare(
                vocab, bridge, packet, waves[key]["transcript"], "translate", mode
            )
            items.append((key, arm, ids, features, decisions[key][arm]))
    pins = {
        "plan": ps.committed(report.DESIGN),
        "code": {name: ps.committed(Path(name)) for name in FILES},
        "source": source["sha256"],
        "dev": answer["sha256"],
        "bridge": ps.committed(call.cut.receipt("bytes_predictions")),
        "weights": call.WEIGHTS,
        "stops": stops,
        "limit": call.cut.PLAN["decoding"]["max_new_tokens"],
        "versions": {k: version(k) for k in ("torch", "transformers", "mlx", "mlx-lm")},
        "host": [platform.machine(), platform.mac_ver()[0]],
    }
    if (
        pins["versions"]["mlx"] != PLAN["weights"]["mlx"]
        or pins["versions"]["mlx-lm"] != PLAN["weights"]["mlx_lm"]
    ):
        raise ValueError("Unregistered Apple runtime")
    return items, vocab, pins


def decoder(backend, folder, stops):
    pad = call.qd.CFG["pad"]
    if backend == "mlx":
        model = AppleDecoder.load(folder, [k for k in call.WEIGHTS if k.endswith(".safetensors")])
        return lambda ids, features, limit: model.generate(ids, pad, stops, limit, **features)[0]
    model = call.language(folder)

    def run(ids, features, limit):
        result, n = greedy_tokens(model, ids, pad, stops, limit, **features)
        return result[0, : n.item()].tolist()

    return run


def measure(generate, item, vocab, pins):
    key, arm, ids, features, expected = item
    start = time.perf_counter()
    first = generate(ids, features, 1)
    first_s = time.perf_counter() - start
    cpu = time.process_time()
    start = time.perf_counter()
    tokens = generate(ids, features, pins["limit"])
    full_s = time.perf_counter() - start
    cpu_s = time.process_time() - cpu
    limited = tokens[-1] not in pins["stops"]
    text = vocab.decode(
        tokens if limited else tokens[:-1],
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    return {
        "key": key,
        "arm": arm,
        "tokens": tokens,
        "limited": limited,
        "one": first[0],
        "first_s": first_s,
        "full_s": full_s,
        "cpu_s": cpu_s,
        "text_sha": recorded.panel.key(text),
        "reference": expected["text"] == text
        and expected["generated_count"] == len(tokens)
        and expected["limited"] == limited,
    }


@torch.inference_mode()
def main(index, smoke):
    backend = report.BLOCKS[index]
    path = report.block_path(index)
    if not smoke and any(
        report.block_path(i).exists() != (i < index) for i in range(len(report.BLOCKS))
    ):
        raise ValueError("Replay must be in registered order and cannot be repeated")
    torch.set_num_threads(PLAN["weights"]["torch_threads"])
    items, vocab, pins = prompts()
    folder = call.snapshot()
    start = time.perf_counter()
    generate = decoder(backend, folder, pins["stops"])
    load = time.perf_counter() - start
    warm = measure(generate, items[0], vocab, pins)
    print(backend, "warm", load, warm["reference"], warm["first_s"], warm["full_s"], flush=True)
    if smoke:
        print([measure(generate, item, vocab, pins)["reference"] for item in items[:4]])
        return
    if report.PLAN["protocol"]["reverse"][index]:
        items.reverse()
    results = [measure(generate, item, vocab, pins) for item in items]
    ps.write_json(
        path, {"index": index, "backend": backend, "stamp": pins, "load_s": load, "rows": results}
    )
    print(index, len(results), sum(row["reference"] for row in results), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=int, choices=range(len(report.BLOCKS)))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    with (
        acquire_gpu("v6 Apple reply replay")
        if report.BLOCKS[args.index] == "mlx"
        else nullcontext()
    ):
        main(args.index, args.smoke)
