import argparse
import hashlib
import math
import os
import sys
import time
from importlib.metadata import version
from pathlib import Path

from scripts.policy_ground_inputs import (
    JOURNAL,
    PREDICTIONS,
    RUNTIME,
    canonical,
    clean_text,
    digest,
    parse,
    prompts,
    registration,
    require,
    sha,
    write_once,
)


def check_files(folder, pins):
    for name, expected in pins.items():
        with (folder / name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        require(actual == expected, "Pinned local asset changed")


def prepare():
    from huggingface_hub.constants import HF_HUB_CACHE
    from transformers import AutoTokenizer

    revision = RUNTIME["revision"]
    repo = "models--" + RUNTIME["model"].replace("/", "--")
    snapshot = Path(HF_HUB_CACHE) / repo / "snapshots" / revision
    vocab_path = Path(RUNTIME["tokenizer_root"]) / revision
    check_files(snapshot, RUNTIME["weights"])
    check_files(vocab_path, RUNTIME["tokenizer"])
    tokenizer = AutoTokenizer.from_pretrained(vocab_path, local_files_only=True, token=False)
    stops = [tokenizer.convert_tokens_to_ids(token) for token in RUNTIME["stops"]]
    require(
        tokenizer.pad_token_id == RUNTIME["pad"]
        and len(set(stops)) == 2
        and all(
            tokenizer.encode(token, add_special_tokens=False) == [number]
            for token, number in zip(RUNTIME["stops"], stops, strict=True)
        ),
        "Changed tokenizer controls",
    )
    encoded = []
    for dialogue in prompts():
        rendered = tokenizer.apply_chat_template(
            dialogue,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = tokenizer.encode(rendered, add_special_tokens=False)
        require(
            0 < len(ids) <= RUNTIME["max_input_tokens"]
            and all(0 <= i < RUNTIME["vocab"] for i in ids)
            and not set(ids).intersection((RUNTIME["pad"], 248070, 248076, 248071)),
            "Invalid text prompt, audio marker or overflow",
        )
        encoded.append(ids)
    require(len(set(map(tuple, encoded))) == len(encoded), "Duplicate tokenized prompts")
    runtime = {
        "versions": {lib: version(lib) for lib in ("mlx", "mlx-lm", "torch", "transformers")},
        "stops": stops,
        "rendered": digest(encoded),
        "prompt_lengths": list(map(len, encoded)),
    }
    return snapshot, tokenizer, encoded, runtime


def inference(snapshot, tokenizer, encoded, runtime):
    import torch

    from inkling_duplex.apple_generation import AppleDecoder

    torch.set_num_threads(1)
    weights = [name for name in RUNTIME["weights"] if name.endswith(".safetensors")]
    model = AppleDecoder.load(snapshot, weights)
    require(model.vocab == RUNTIME["vocab"], "Unexpected model vocabulary")
    special = set(tokenizer.all_special_ids)
    stops = runtime["stops"]

    @torch.inference_mode()
    def generate(i):
        inputs = torch.tensor([encoded[i]], dtype=torch.long)
        tokens, first, elapsed = model.generate(
            inputs, RUNTIME["pad"], stops, RUNTIME["greedy_limit"]
        )
        body = tokens[:-1] if tokens[-1] in stops else tokens
        text = tokenizer.decode(
            body, skip_special_tokens=False, clean_up_tokenization_spaces=False
        ).strip()
        return {
            "tokens": tokens,
            "text": text,
            "special": bool(special.intersection(body)),
            "first": first,
            "elapsed": elapsed,
        }

    return generate


def validate(result, stops):
    require(set(result) == {"text", "tokens", "special", "first", "elapsed"}, "Wrong answer")
    tokens = result["tokens"]
    require(
        isinstance(tokens, list)
        and 1 <= len(tokens) <= RUNTIME["greedy_limit"]
        and all(type(i) is int and 0 <= i < RUNTIME["vocab"] for i in tokens)
        and not set(stops).intersection(tokens[:-1])
        and (len(tokens) == RUNTIME["greedy_limit"] or tokens[-1] in stops)
        and isinstance(result["text"], str)
        and type(result["special"]) is bool
        and 0 < result["first"] <= result["elapsed"]
        and math.isfinite(result["elapsed"]),
        "Malformed, prematurely stopped or invalid decode",
    )


def technical(result, stops):
    if result is None:
        return "failed"
    if result["special"] or not clean_text(result["text"]) or not any(
        ch.isalpha() for ch in result["text"]
    ):
        return "invalid"
    if result["tokens"][-1] not in stops:
        return "limited"
    return "complete"


def append(path, row):
    with path.open("ab") as stream:
        stream.write(canonical(row).encode() + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def reservation(header, index):
    return {"reserve": index, "ticket": digest([header, index])}


def records(raw, header):
    require(raw.endswith(b"\n"), "Incomplete journal entry")
    lines = [parse(line) for line in raw.splitlines()]
    require(lines and lines[0] == header, "Changed runtime or input binding")
    limit = header["registration"]["count"]
    rows = []
    cursor = 1
    while cursor < len(lines):
        entry = reservation(header, len(rows))
        require(len(rows) < limit and lines[cursor] == entry, "Repeated or unordered request")
        cursor += 1
        result = None
        if cursor < len(lines) and "result" in lines[cursor]:
            answer = lines[cursor]
            require(
                set(answer) == {"ticket", "result"} and answer["ticket"] == entry["ticket"],
                "Answer does not bind to the preceding request",
            )
            result = answer["result"]
            validate(result, header["runtime"]["stops"])
            cursor += 1
        rows.append(result)
    return rows


def run_pending(path, header, generate, until):
    if not path.exists():
        append(path, header)
    done = len(records(path.read_bytes(), header))
    count = header["registration"]["count"]
    for i in range(done, count):
        if time.monotonic() >= until:
            break
        ticket = reservation(header, i)
        append(path, ticket)
        result = generate(i)
        validate(result, header["runtime"]["stops"])
        append(path, {"ticket": ticket["ticket"], "result": result})
        done += 1
        if done % 16 == 0:
            print(canonical({"reserved": done, "total": count}), flush=True)
    return done


def receipt(raw, binding):
    header = parse(raw.splitlines()[0])
    require(
        set(header) == {"registration", "runtime"} and header["registration"] == binding,
        "Prediction manifest mismatch",
    )
    runtime = header["runtime"]
    require(
        len(runtime["prompt_lengths"]) == binding["count"]
        and all(0 < v <= RUNTIME["max_input_tokens"] for v in runtime["prompt_lengths"])
        and len(set(runtime["stops"])) == 2,
        "Incomplete tokenization evidence",
    )
    rows = records(raw, header)
    require(len(rows) == binding["count"], "Pending unreserved prompts")
    return {
        "header": header,
        "journal_sha256": sha(raw),
        "reserved": len(rows),
        "unanswered": rows.count(None),
    }, rows


def freeze(binding):
    locked, _ = receipt(JOURNAL.read_bytes(), binding)
    write_once(PREDICTIONS, locked)


def capture(binding, seconds):
    from scripts.local_gpu import acquire_gpu

    require(math.isfinite(seconds) and seconds > 0, "Expected a positive time budget")
    require(not PREDICTIONS.exists(), "Pilot already sealed")
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false"
    )
    end = time.monotonic() + seconds - 5
    with acquire_gpu("public grounding pilot MLX 0.8B"):
        if JOURNAL.exists():
            raw = JOURNAL.read_bytes()
            previous = parse(raw.splitlines()[0])
            require(previous["registration"] == binding, "Prior reservations have different inputs")
            if len(records(raw, previous)) == binding["count"]:
                freeze(binding)
                return
        snapshot, tokenizer, encoded, runtime = prepare()
        header = {"registration": binding, "runtime": runtime}
        if JOURNAL.exists():
            require(previous == header, "Runtime mismatch on resume")
        if time.monotonic() >= end:
            print("Insufficient remaining time for model loading")
            return
        generate = inference(snapshot, tokenizer, encoded, runtime)
        done = run_pending(JOURNAL, header, generate, end)
        if done == binding["count"]:
            freeze(binding)
        else:
            print(canonical({"pending": binding["count"] - done}))


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("manifest")
    commands.add_parser("capture").add_argument("--seconds", required=True, type=float)
    commands.add_parser("freeze")
    args = parser.parse_args()
    binding = registration()
    if args.action == "manifest":
        print(canonical(binding))
    elif args.action == "freeze":
        freeze(binding)
    else:
        capture(binding, args.seconds)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(str(error))
