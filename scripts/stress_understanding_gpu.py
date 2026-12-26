import argparse
import hashlib
import json
import math
import os
import signal
import time
from pathlib import Path

MODEL = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
VERSION = "4.57.3"
PAYLOAD = "e2aa44c9cfb0f3e1cf4960b3876b4ddcb79450a5ebeced1e4b47c6c916465510"
ENDS = (5864, 7204, 13162)
LIMIT = 2820
OPTIONS = ("A", "B")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_requests(raw):
    if digest(raw) != PAYLOAD:
        raise ValueError("Unexpected request bundle")
    requests = {}
    for line in raw.splitlines():
        row = json.loads(line)
        key = row["digest"]
        if row.keys() != {"digest", "prompt"} or key in requests or digest(row["prompt"].encode()) != key:
            raise ValueError("Invalid or repeated prompt")
        requests[key] = row["prompt"]
    if len(requests) != ENDS[-1]:
        raise ValueError("Incomplete bundle")
    return requests


def tokenize(tokenizer, prompt):
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    base = tokenizer.encode(text, add_special_tokens=False)
    if not base or len(base) > 1024 or text.count(prompt) != 1:
        raise ValueError("Prompt was changed or exceeds the budget")
    ids = []
    for answer in OPTIONS:
        full = tokenizer.encode(text + answer, add_special_tokens=False)
        if full[:-1] != base or tokenizer.decode([full[-1]]) != answer:
            raise ValueError("Invalid single-token continuation")
        ids.append(full[-1])
    if len(set(ids)) != 2:
        raise ValueError("Ambiguous answer tokenization")
    return base, tuple(ids)


def schedule(entries, stop_points=ENDS, budget=6144, max_batch=32):
    start = 0
    for tier, end in enumerate(stop_points):
        data = entries[start:end]
        start = end
        if tier == 0:
            for entry in data[:25]:
                yield tier, [entry]
            data = data[25:]
        data.sort(key=lambda item: len(item[1]))
        batch = []
        for entry in data:
            if batch and (len(batch) == max_batch or (len(batch) + 1) * len(entry[1]) > budget):
                yield tier, batch
                batch = []
            batch.append(entry)
        if batch:
            yield tier, batch


def padded(batch, pad):
    width = max(len(x) for _, x in batch)
    ids, masks, positions = [], [], []
    for _, words in batch:
        gap = width - len(words)
        ids.append([pad] * gap + words)
        masks.append([0] * gap + [1] * len(words))
        positions.append([0] * gap + list(range(len(words))))
    return ids, masks, positions


def parse_log(raw, requests):
    scores = {}
    batches = []
    header = None
    final = None
    for line in raw.splitlines():
        row = json.loads(line)
        if final:
            raise ValueError("Trailing results after completion")
        if row["kind"] == "header":
            if header or (row["payload"], row["model"], row["revision"], row["transformers"]) != (
                PAYLOAD,
                MODEL,
                REVISION,
                VERSION,
            ):
                raise ValueError("Unmatched scoring protocol")
            header = row
        elif row["kind"] == "batch" and header:
            for key, a, b, allowed in row["scores"]:
                if key in scores or key not in requests or type(allowed) is not bool:
                    raise ValueError("Unmatched score")
                if not math.isfinite(a + b) or math.exp(a) + math.exp(b) > 1.00001:
                    raise ValueError("Invalid log probabilities")
                scores[key] = (a, b, allowed)
            batches.append(row)
        elif row["kind"] == "complete" and header:
            if len(scores) != len(requests) or row["count"] != len(scores):
                raise ValueError("Incomplete results")
            final = row
        else:
            raise ValueError("Invalid log record")
    if not header:
        raise ValueError("Missing run metadata")
    return header, batches, scores, final


def emit(stream, row):
    stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    stream.flush()


def infer(model, torch, pad, choice_ids, batch):
    ids, masks, positions = padded(batch, pad)
    tensors = [torch.tensor(data, dtype=torch.long, device="cuda") for data in (ids, masks, positions)]
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        logits = (
            model(
                input_ids=tensors[0],
                attention_mask=tensors[1],
                position_ids=tensors[2],
                use_cache=False,
                logits_to_keep=1,
            )
            .logits[:, -1, :]
            .float()
        )
        probs = logits.log_softmax(-1).index_select(-1, choice_ids)
        free = logits.argmax(-1, keepdim=True).eq(choice_ids).any(-1, keepdim=True)
        result = torch.cat((probs, free.float()), dim=1).cpu().tolist()
    ms = (time.perf_counter() - start) * 1000
    if not all(math.isfinite(a + b) for a, b, _ in result):
        raise FloatingPointError("Non-finite LM scores")
    return {
        "kind": "batch",
        "ms": ms,
        "tokens": sum(len(x) for _, x in batch),
        "padded_tokens": len(ids) * len(ids[0]),
        "scores": [
            [key, a, b, bool(allowed)] for (key, _), (a, b, allowed) in zip(batch, result, strict=True)
        ],
    }


def run(requests, stream, resume):
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
    )
    started = time.perf_counter()
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if (
        transformers.__version__ != VERSION
        or not torch.cuda.is_available()
        or "T4" not in torch.cuda.get_device_name()
    ):
        raise RuntimeError("Expected the registered Transformers release and a T4")
    print("device", torch.cuda.get_device_name(), torch.__version__, transformers.__version__, flush=True)
    old_batches = []
    known = {}
    if resume:
        _, old_batches, known, done = parse_log(resume.read_bytes(), requests)
        if done:
            raise ValueError("Already complete")
    emit(
        stream,
        {
            "kind": "header",
            "model": MODEL,
            "payload": PAYLOAD,
            "revision": REVISION,
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(),
            "transformers": VERSION,
            "dtype": "float16",
            "resumed": len(known),
        },
    )
    for batch in old_batches:
        emit(stream, batch)
    config = {"revision": REVISION, "trust_remote_code": False, "token": False}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, **config)
    entries = []
    option_ids = None
    for key, prompt in requests.items():
        ids, answer = tokenize(tokenizer, prompt)
        if option_ids is not None and answer != option_ids:
            raise ValueError("Inconsistent answer tokens")
        option_ids = answer
        entries.append((key, ids))
    print(
        "validated",
        len(entries),
        "input_tokens",
        sum(len(x) for _, x in entries),
        "max_context",
        max(len(x) for _, x in entries),
        flush=True,
    )
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        **config,
        dtype=torch.float16,
        use_safetensors=True,
        attn_implementation="sdpa",
        device_map={"": "cuda:0"},
    ).eval()
    if model.config._commit_hash != REVISION:
        raise ValueError("Unexpected model revision")
    choices = torch.tensor(option_ids, dtype=torch.long, device="cuda")
    loaded = time.perf_counter()
    print("loaded_s", round(loaded - started, 2), flush=True)
    count = len(known)
    for index, (tier, scheduled) in enumerate(schedule(entries)):
        batch = [item for item in scheduled if item[0] not in known]
        if not batch:
            continue
        result = infer(model, torch, tokenizer.pad_token_id, choices, batch)
        emit(stream, {**result, "tier": tier})
        count += len(batch)
        if index % 40 == 0 or count in ENDS:
            print(
                "progress",
                count,
                len(requests),
                "elapsed_s",
                round(time.perf_counter() - started, 1),
                flush=True,
            )
    if count != len(requests):
        raise ValueError("Lost prompts")
    final = {
        "kind": "complete",
        "count": count,
        "setup_s": loaded - started,
        "wall_s": time.perf_counter() - started,
        "peak_allocated": torch.cuda.max_memory_allocated(),
        "peak_reserved": torch.cuda.max_memory_reserved(),
    }
    emit(stream, final)
    print(final, flush=True)


def expire(*_):
    raise TimeoutError("GPU window elapsed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=Path, default=Path("/content/requests.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("/content/scores.jsonl"))
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    requests = load_requests(args.requests.read_bytes())
    signal.signal(signal.SIGALRM, expire)
    signal.setitimer(signal.ITIMER_REAL, LIMIT)
    try:
        with args.out.open("x") as stream:
            run(requests, stream, args.resume)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == "__main__":
    main()
