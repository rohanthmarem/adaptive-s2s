import argparse
import json
import math
import os
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import monotonic

from build_decode_native import build, file_sha256
from inkling_decode import (
    ADAPTER,
    ARTIFACTS,
    Q2,
    Q2_SHA256,
    RELEASE,
    ROOT,
    check_sample,
    memory_sample,
    monitor_memory,
)
from local_gpu import local_server
from pilot_dataset import _to_tml_messages, make_inkling2_renderer
from probe_decode_effort import template
from reasoning_challenge import CONTRAST, contrast_cases, model_inputs

from inkling_duplex.llm import END, TEXT, USER, TinkerInkling, render_header

EXPERIMENT = ROOT / "experiments/decode"
NATIVE_RUN = ARTIFACTS / "native-speech"
CAP = 192
ARMS = {"direct": 0.0, "native_none": 0.0, "native_low": 0.2}
ORDERS = tuple(cycle[i:] + cycle[:i] for cycle in (tuple(ARMS), tuple(reversed(ARMS))) for i in range(len(ARMS)))
INPUT_SHA = "c3b32f1fb0a001be3782293daa29ea3727e3c42f3b7432ef9d466ffb05aa1149"
PROTOCOL_SHA = "3a5773d66f4e49915b21271e029ae84348c1ac847ad0050c36deb425cecbfa49"
TOKEN_SHA = {
    0.0: "23eba9f8534adcab2b3b0b8403a775b85bb75cb472bf7e269d3ba0f613b36b5f",
    0.2: "b0eb296b03cb8e4e56b7601980959402937c55215c61959ea9a8c92d04e8799b",
}
COUNTS = ("index", "generated", "private_count", "private_blocks", "speech_count")
TIMES = ("prime_s", "prefill_s", "total_s")


def encode(data):
    return json.dumps(data, indent=2, allow_nan=False) + "\n"


def digest(value):
    return sha256(value.encode()).hexdigest()


def frozen_protocol():
    text = (EXPERIMENT / "native/protocol.json").read_text()
    if digest(text) != PROTOCOL_SHA:
        raise ValueError("The preregistered native protocol changed")
    protocol = json.loads(text)
    if (
        protocol["max_generated_including_markers"] != CAP
        or protocol["export_sha256"] != INPUT_SHA
        or protocol["model_sha256"] != Q2_SHA256
        or protocol["release"] != RELEASE
        or protocol["contrast_sha256"] != file_sha256(CONTRAST)
    ):
        raise ValueError("The runtime and frozen inputs disagree")
    return protocol


def render_protocol():
    examples = model_inputs(contrast_cases())
    if len(examples) != 100 or digest(encode([asdict(c) for c in examples])) != INPUT_SHA:
        raise ValueError("Published reasoning questions or prompt format changed")
    reference = json.loads((EXPERIMENT / "effort.json").read_text())
    renderer_version = version("tml-renderers")
    if renderer_version != reference["tml_renderers"]:
        raise ValueError("Use the pinned tml-renderers version")
    prefixes = {}
    questions = {}
    for effort in sorted(set(ARMS.values())):
        renderer = make_inkling2_renderer(effort)
        local = TinkerInkling(tokenizer=renderer.tokenizer)
        special = renderer.tokenizer.special_tokens
        names = special() if callable(special) else special
        if sorted(map(renderer.tokenizer.encode_special, names)) != list(range(199998, 200058)):
            raise ValueError("Special-token range changed")
        markers = reference["special_tokens"]
        if any(renderer.tokenizer.encode_special(name) != token for name, token in markers.items()):
            raise ValueError("Expected Inkling 2 control tokens")
        if renderer.stop() != [200006]:
            raise ValueError("Sampling stop changed")
        header = render_header(examples[0].system, effort) + USER + TEXT
        prefix = local.tokenize(header)
        prefixes[str(effort)] = {"text": header, "ids": prefix}
        inputs = []
        for example in examples:
            messages = _to_tml_messages(example, text_only=True, include_target=False)
            spans, _ = renderer.render_for_completion(messages)
            ids = [token for span in spans for token in span.span.tokens]
            if ids[: len(prefix)] != prefix or ids != local.tokenize(header + example.user_text + END):
                raise ValueError(f"Prompt or prefill split changed for {example.example_id}")
            direct = example.render_inkling()[0]
            if effort == 0.0 and ids + [200001, 200004] != local.tokenize(direct):
                raise ValueError(f"Direct control drift for {example.example_id}")
            item = {"suffix_ids": ids[len(prefix) :], "direct_prompt_sha256": digest(direct)}
            if questions.setdefault(example.example_id, item) != item:
                raise ValueError("Effort changed the user suffix")
            inputs.append(ids)
        if local._client is not None or digest(json.dumps(inputs)) != TOKEN_SHA[effort]:
            raise ValueError("Offline native input IDs changed")
    lora = json.loads((EXPERIMENT / "m5.json").read_text())["lora"]
    return {
        "release": RELEASE,
        "model": Q2.name,
        "model_sha256": Q2_SHA256,
        "adapter": lora,
        "renderer": renderer_version,
        "gguf_template_sha256": reference["gguf_template_sha256"],
        "contrast_sha256": file_sha256(CONTRAST),
        "export_sha256": INPUT_SHA,
        "context": 1024,
        "batch": 256,
        "threads": 4,
        "host_expert_layers": [0, 1, 2, 3, 4, 21, 22, 23],
        "cache_mib": 349,
        "temperature": 0,
        "max_generated_including_markers": CAP,
        "stop_id": 200006,
        "arms": {
            name: {
                "effort": effort,
                "opener_ids": [200001, 200004] if name == "direct" else [],
                "ban_ids": [200008] if name == "direct" else [],
            }
            for name, effort in ARMS.items()
        },
        "prefixes": prefixes,
        "questions": questions,
        "order_cycle": [list(order) for order in ORDERS],
    }


def requests(protocol):
    records = []
    orders = protocol["order_cycle"]
    for i, (key, question) in enumerate(protocol["questions"].items()):
        for arm in orders[i % len(orders)]:
            spec = protocol["arms"][arm]
            prefix = protocol["prefixes"][str(spec["effort"])]["ids"]
            ids = prefix + question["suffix_ids"] + spec["opener_ids"]
            if len(ids) > protocol["batch"] or len(ids) + CAP > protocol["context"]:
                raise ValueError(f"Input exceeds the specified limits for {key}")
            records.append((key, arm, len(prefix), ids))
    return records


def validate(row, index, arm):
    if set(row) != {*COUNTS, *TIMES, "status", "text"} or row["index"] != index:
        raise ValueError("Unexpected output schema or order")
    if any(type(row[k]) is not int or row[k] < 0 for k in COUNTS):
        raise ValueError("Invalid counts")
    if (
        any(not math.isfinite(row[k]) or row[k] <= 0 for k in TIMES)
        or row["prime_s"] + row["prefill_s"] >= row["total_s"]
    ):
        raise ValueError("Invalid timings")
    status, n, blocks = row["status"], row["generated"], row["private_blocks"]
    if (
        status not in {"ok", "capped", "malformed", "invalid_text"}
        or not 1 <= n <= CAP
        or (status == "capped" and n != CAP)
    ):
        raise ValueError("Invalid generation status or budget")
    if arm == "direct" and (blocks or row["private_count"]):
        raise ValueError("Unexpected private block in direct mode")
    if (not blocks and row["private_count"]) or row["speech_count"] + row["private_count"] + 2 * blocks > n:
        raise ValueError("Invalid token accounting")
    text = row["text"]
    if not isinstance(text, str) or "<|" in text or "|>" in text:
        raise ValueError("Invalid speech")
    if status == "ok":
        overhead = 1 if arm == "direct" else 3 + 3 * blocks
        if not text.strip() or not row["speech_count"] or n != row["private_count"] + row["speech_count"] + overhead:
            raise ValueError("Invalid complete response")
    elif text:
        raise ValueError("Incomplete response exposed to output")


def read_rows(directory, records):
    rows = []
    for path in sorted(directory.glob("segment-*/rows.jsonl")):
        for line in path.read_text().split("\n"):
            if not line:
                continue
            index = len(rows)
            key, arm, _, _ = records[index]
            row = json.loads(line)
            validate(row, index, arm)
            rows.append({"id": key, "arm": arm, **row})
    return rows


def isolated_command(binary, model, adapter, plan, output):
    return [
        "/usr/bin/env",
        "-i",
        "PATH=/usr/bin:/bin",
        "OMP_NUM_THREADS=1",
        "VECLIB_MAXIMUM_THREADS=1",
        "GGML_NO_BACKTRACE=1",
        *(f"{k}={os.environ[k]}" for k in ("HOME", "TMPDIR", "USER") if k in os.environ),
        binary,
        model,
        adapter,
        plan,
        output,
    ]


def execute(directory, protocol, records, start, stop):
    if not start < stop <= len(records):
        raise ValueError("No remaining requests in this range")
    initial = memory_sample()
    check_sample(initial)
    if initial["free_pct"] < 58:
        raise RuntimeError("Insufficient headroom for the streamed Q2 configuration")
    if sha256(template(Q2)).hexdigest() != protocol["gguf_template_sha256"]:
        raise ValueError("Unexpected GGUF template")
    if file_sha256(ADAPTER) != protocol["adapter"]["sha256"] or file_sha256(Q2) != Q2_SHA256:
        raise ValueError("Unexpected model or LoRA")
    binary = build()
    first = memory_sample()
    check_sample(first, initial["swap_mib"], initial["free_pct"])
    if first["free_pct"] < 58:
        raise RuntimeError("Insufficient headroom for the streamed Q2 configuration")
    folder = directory / f"segment-{len(list(directory.glob('segment-*'))):04d}"
    folder.mkdir()
    plan = folder / "input.txt"
    with plan.open("x") as stream:
        for i in range(start, stop):
            _, arm, prefix, ids = records[i]
            print(i, int(arm == "direct"), prefix, len(ids), *ids, file=stream)
    samples = [initial, first]
    started = monotonic()
    command = isolated_command(binary, Q2, ADAPTER, plan, folder / "rows.jsonl")
    status = None
    try:
        with local_server(command, Path(os.devnull)) as proc:
            monitor_memory(proc, initial, samples.append)
            status = proc.returncode
        if status != 0:
            raise RuntimeError(f"Native decoder exited with code {status}")
    finally:
        run = {
            "start": start,
            "stop": stop,
            "elapsed_s": monotonic() - started,
            "exit": status,
            "binary_sha256": file_sha256(binary),
            "source_sha256": {
                name: file_sha256(ROOT / "scripts" / name)
                for name in (
                    "decode_native.cpp",
                    "decode_native_gate.hpp",
                    "build_decode_native.py",
                    "benchmark_decode_native.py",
                )
            },
            "input_sha256": file_sha256(plan),
            "memory": samples,
        }
        (folder / "run.json").write_text(encode(run))
    if len(read_rows(directory, records)) != stop:
        raise ValueError("Incomplete run")


def main():
    parser = argparse.ArgumentParser(
        description="Prepare the three fixed Inkling arms offline. Only --run loads weights."
    )
    parser.add_argument("--out", type=Path, default=NATIVE_RUN)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--through", type=int, default=100, metavar="N")
    args = parser.parse_args()
    if not 1 <= args.through <= 100 or (args.resume and not args.run):
        parser.error("Expected --through 1..100 and --resume only with --run")
    protocol = frozen_protocol() if args.run else render_protocol()
    records = requests(protocol)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "protocol.json"
    if not path.exists():
        path.write_text(encode(protocol))
    if path.read_text() != encode(protocol):
        raise ValueError("Frozen protocol changed")
    rows = read_rows(args.out, records)
    stop = args.through * len(ARMS)
    print(
        json.dumps({"requests": len(records), "complete": len(rows), "cap": CAP, "protocol_sha256": file_sha256(path)})
    )
    if args.run:
        if rows and not args.resume:
            parser.error("Specify --resume to finish only incomplete requests")
        execute(args.out, protocol, records, len(rows), stop)
        print(json.dumps({"complete": stop}))


if __name__ == "__main__":
    main()
