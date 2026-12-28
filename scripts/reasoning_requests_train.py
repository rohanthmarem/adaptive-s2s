import argparse
import base64
import hashlib
import itertools
import json
import math
import os
import random
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


def check(condition, name):
    if not condition:
        raise ValueError(name)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def encrypt(data, certificate):
    return subprocess.run(
        ["openssl", "smime", "-encrypt", "-binary", "-outform", "DER", "-aes-256-cbc", str(certificate)],
        check=True, input=data, capture_output=True, timeout=10,
    ).stdout


@dataclass(frozen=True)
class Sequence:
    ident: str
    tokens: tuple[int, ...]
    slot: int
    cue: int | str | None
    target: tuple[int, ...]

    def length(self, slots):
        return len(self.tokens) + (slots if self.cue is not None else 0)


def render(tokenizer, system, row, training):
    cue = row["cue"]
    text = row["user"] + "\n" + row["facts"]
    if isinstance(cue, str) and cue != "mean":
        text += "\n" + cue
        cue = None
    check(cue in (None, 0, 1, "mean"), "conditioning")
    messages = [{"role": "system", "content": system}, {"role": "user", "content": text}]
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False,
                                           enable_thinking=False)
    tokens = tuple(tokenizer.encode(prompt, add_special_tokens=False))
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    check(tokens.count(end) == 2, "chat_template")
    slot = len(tokens) - 1 - tokens[::-1].index(end)
    target = ()
    if training:
        answer = {k: row["example"][k] for k in ("reply", "option", "move")}
        raw = encode(answer).decode()
        target = tuple(tokenizer.encode(raw, add_special_tokens=False)) + (end,)
        check(cue in (0, 1) and not row.get("id"), "supervised_examples_only")
    else:
        check(set(row) == {"user", "facts", "cue", "id"}, "unexpected_stress_fields")
    return Sequence(row.get("id", ""), tokens, slot, cue, target)


def batches(records, slots, size):
    def length(row):
        return row.length(slots)

    def request(row):
        return row.tokens, str(row.cue)

    ordered = sorted(records, key=lambda row: (length(row), request(row)))
    for _, group in itertools.groupby(ordered, length):
        batch = []
        for _, same in itertools.groupby(group, request):
            block = list(same)
            check(len(block) <= size, "identical_inputs_must_fit")
            if len(batch) + len(block) > size:
                yield batch
                batch = []
            batch.extend(block)
        yield batch


def embed(lm, codes, row):
    import torch

    ids = torch.tensor(row.tokens + row.target[:-1], device=codes.device)
    words = lm.get_input_embeddings()(ids)
    if row.cue is None:
        return words
    code = codes.mean(dim=0) if row.cue == "mean" else codes[row.cue]
    return torch.cat((words[:row.slot], code.to(words.dtype), words[row.slot:]))


def loss(lm, codes, batch):
    import torch
    from torch.nn.functional import cross_entropy

    inputs = [embed(lm, codes, row) for row in batch]
    x = torch.nn.utils.rnn.pad_sequence(inputs, batch_first=True)
    hidden = lm.model(inputs_embeds=x, use_cache=False).last_hidden_state
    sizes = [len(row.target) for row in batch]
    predictors = torch.cat([h[len(seq) - n:len(seq)] for h, seq, n in zip(hidden, inputs, sizes, strict=True)])
    labels = torch.tensor([t for row in batch for t in row.target], device=hidden.device)
    parts = [
        cross_entropy(lm.get_output_embeddings()(h).float(), y, reduction="none")
        for h, y in zip(predictors.split(32), labels.split(32), strict=True)
    ]
    return torch.stack([part.mean() for part in torch.cat(parts).split(sizes)]).mean()


def generate(lm, codes, batch, stops, limit, guard, *, probe=False):
    import torch

    with torch.inference_mode():
        x = torch.stack([embed(lm, codes, row) for row in batch])
        cache, sequences = None, [[] for _ in batch]
        first = time.monotonic()
        for step in range(limit):
            guard()
            result = lm.model(inputs_embeds=x, use_cache=True, cache=cache)
            cache = result.cache
            check(cache is not None, "missing_cache")
            logits = lm.get_output_embeddings()(result.last_hidden_state[:, -1])
            check(bool(torch.isfinite(logits).all()), "nonfinite_logits")
            next_ids = logits.argmax(dim=-1)
            for seq, token in zip(sequences, next_ids.tolist(), strict=True):
                if not seq or seq[-1] not in stops:
                    seq.append(token)
            if step == 0:
                first = time.monotonic()
            if not probe and all(seq[-1] in stops for seq in sequences):
                break
            x = lm.get_input_embeddings()(next_ids[:, None])
    return sequences, first


def public_model(spec):
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM

    check(transformers.__version__ == spec["transformers"], "transformers")
    folder = Path(snapshot_download(
        spec["model"], revision=spec["revision"], token=False, max_workers=2,
        allow_patterns=[*spec["tokenizer"], *spec["weights"], "generation_config.json"],
    ))
    check(folder.name == spec["revision"], "revision")
    for name, expected in (spec["tokenizer"] | spec["weights"]).items():
        with (folder / name).open("rb") as stream:
            check(hashlib.file_digest(stream, "sha256").hexdigest() == expected, "snapshot_hash")
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    lm, info = Qwen3_5ForCausalLM.from_pretrained(
        folder, local_files_only=True, dtype=torch.float16, attn_implementation="sdpa",
        output_loading_info=True,
    )
    check(not info["missing_keys"] and not info["mismatched_keys"], "incomplete_model")
    lm.eval().requires_grad_(False).cuda()
    ids = lm.generation_config.eos_token_id
    stops = set(ids if isinstance(ids, list) else [ids]) | {tokenizer.convert_tokens_to_ids("<|im_end|>")}
    check(all(isinstance(v, int) and v >= 0 for v in stops), "stop_tokens")
    return lm, tokenizer, stops


def estimate_seconds(train_seconds, prefill_seconds, token_seconds, steps, groups, limit):
    check(all(math.isfinite(t) and t > 0 for t in (train_seconds, prefill_seconds, token_seconds)),
          "timings")
    return 1.15 * (steps * train_seconds + groups * (prefill_seconds + (limit - 1) * token_seconds))


def batch_timings(seconds):
    ordered = sorted(seconds)
    check(ordered and all(math.isfinite(t) and t >= 0 for t in ordered), "batch_timing")
    return {name: ordered[math.ceil(q * len(ordered)) - 1] * 1000
            for name, q in (("p50_ms", .5), ("p95_ms", .95), ("max_ms", 1))}


def run(packet, deadline, report):
    import torch

    spec, data = packet["spec"], packet["data"]
    fit, test, cap = spec["train"], spec["stress"], spec["runtime"]
    device = torch.cuda.get_device_name()
    free, total = torch.cuda.mem_get_info()
    check("T4" in device and cap["gpu"] == "T4" and free >= cap["launch_free_gib"] * 2**30, "gpu")
    budget = cap["reserved_gib"] * 2**30
    torch.cuda.set_per_process_memory_fraction(budget / total)
    torch.manual_seed(fit["seed"])
    torch.set_num_threads(1)
    report.update(device=device, torch=str(torch.__version__), revision=spec["revision"],
                  free_bytes=free, steps=0, generations=0)

    def guard():
        report["peak_bytes"] = torch.cuda.max_memory_reserved()
        check(report["peak_bytes"] <= budget, "memory")
        check(time.time() < deadline - cap["time_margin_seconds"], "deadline")

    guard()
    lm, tokenizer, stops = public_model(spec)
    report["stops"] = sorted(stops)
    slots = fit["slots"]
    train = [render(tokenizer, data["system"], row, True) for row in data["train"]]
    prompts = [render(tokenizer, data["system"], row, False) for row in data["prompts"]]
    check(len(train) == 96 and len(prompts) == len({r.ident for r in prompts}) == 480, "coverage")
    report["stress_token_pin"] = digest(encode([(r.ident, r.tokens, r.slot, r.cue) for r in prompts]))
    check(report["stress_token_pin"] == packet["stress_token_pin"], "stress_token_drift")
    report["train_token_pin"] = digest(encode([(r.tokens, r.slot, r.cue, r.target) for r in train]))
    check(report["train_token_pin"] == packet["train_token_pin"], "training_token_drift")
    checks = [r.length(slots) + len(r.target) for r in train]
    groups = list(batches(prompts, slots, test["batch"]))
    report.update(train_max=max(checks), input_max=max(r.length(slots) for r in prompts),
                  train_tokens=sum(checks) * fit["epochs"], groups=len(groups))
    check(report["train_max"] <= fit["token_cap_including_target"] and
          report["input_max"] <= test["input_cap"], "token_budget")
    neutral = tokenizer.encode("Consider the following details and reply clearly.", add_special_tokens=False)
    base = lm.get_input_embeddings()(torch.tensor(neutral[:slots], device="cuda")).detach().float()
    codes = torch.nn.Parameter(base.repeat(2, 1, 1))
    check(codes.shape == (2, 4, 1024) and not any(p.requires_grad for p in lm.parameters()), "parameters")
    report["parameters"] = codes.numel()
    fixture = {"user": "I need a place to rest.", "facts": "Action: find. A bench open. B stool closed.",
               "cue": 0, "example": {"reply": "The bench is available.", "option": "A", "move": "answer"}}
    pilot = render(tokenizer, data["system"], fixture, True)
    probe = Sequence("", pilot.tokens, pilot.slot, pilot.cue, ())
    for _ in range(2):
        guard()
        start = time.monotonic()
        loss(lm, codes, [pilot] * fit["batch"]).backward()
        torch.cuda.synchronize()
        train_seconds = time.monotonic() - start
        codes.grad = None
        start = time.monotonic()
        _, first = generate(lm, codes, [probe] * test["batch"], stops, 9, guard, probe=True)
        token_seconds = (time.monotonic() - first) / 8
        prefill = first - start
    prediction = estimate_seconds(train_seconds, prefill, token_seconds, fit["steps"], len(groups),
                                  test["output_cap_including_stop"])
    report.update(forecast_seconds=prediction, train_step_seconds=train_seconds,
                  prefill_seconds=prefill, batch_token_seconds=token_seconds)
    print("pilot", report["groups"], round(prediction, 2), report["peak_bytes"], flush=True)
    check(time.time() + prediction < deadline - cap["time_margin_seconds"], "forecast")
    optim = torch.optim.AdamW([codes], lr=fit["lr"], weight_decay=fit["weight_decay"])
    rng = random.Random(fit["seed"])
    start = time.monotonic()
    for epoch in range(fit["epochs"]):
        pairs = list(range(0, len(train), 2))
        rng.shuffle(pairs)
        examples = [train[j] for i in pairs for j in (i, i + 1)]
        for pos in range(0, len(train), fit["batch"]):
            guard()
            optim.zero_grad(set_to_none=True)
            cost = loss(lm, codes, examples[pos:pos + fit["batch"]])
            check(bool(torch.isfinite(cost)), "nonfinite_loss")
            cost.backward()
            torch.nn.utils.clip_grad_norm_([codes], fit["clip_norm"], error_if_nonfinite=True)
            optim.step()
            report["steps"] += 1
        print("epoch", epoch + 1, report["steps"], flush=True)
    check(report["steps"] == fit["steps"] and bool(torch.isfinite(codes).all()), "fit")
    report["fit_seconds"] = time.monotonic() - start
    prompt_bytes = codes.detach().cpu().numpy().astype("<f4").tobytes()
    report["prefix_sha256"] = digest(prompt_bytes)
    print("prefix", report["prefix_sha256"], flush=True)
    outputs, first_times, wall_times = [], [], []
    start = time.monotonic()
    for n, batch in enumerate(groups, start=1):
        begin = time.monotonic()
        generated, first = generate(lm, codes, batch, stops, test["output_cap_including_stop"], guard)
        first_times.append(first - begin)
        wall_times.append(time.monotonic() - begin)
        for row, tokens in zip(batch, generated, strict=True):
            ended = tokens[-1] in stops
            text = tokenizer.decode(tokens[:-1] if ended else tokens, skip_special_tokens=False,
                                    clean_up_tokenization_spaces=False)
            outputs.append(dict(id=row.ident, text=text, n=len(tokens),
                                tokens_sha256=digest(encode(tokens)), stop="eos" if ended else "limit"))
        report["generations"] = len(outputs)
        if n % 10 == 0:
            print("generated", len(outputs), flush=True)
    report.update(generation_seconds=time.monotonic() - start, new_tokens=sum(r["n"] for r in outputs),
                  first_token_batches=batch_timings(first_times), full_batches=batch_timings(wall_times))
    guard()
    return encode(dict(job=packet["job"], outputs=outputs, codes=base64.b64encode(prompt_bytes).decode()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("digest")
    parser.add_argument("deadline", type=int)
    args = parser.parse_args()
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
                      TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_PROGRESS_BARS="1",
                      HF_HUB_DOWNLOAD_TIMEOUT="60")
    start = time.time()
    receipt = dict(ok=False, packet=args.digest, start_epoch=start)
    try:
        check(start < args.deadline <= start + 1500, "deadline")
        raw = Path("public.json").read_bytes()
        check(digest(raw) == args.digest, "input_pin")
        packet = json.loads(raw)
        cert = Path("recipient.pem")
        check(digest(cert.read_bytes()) == packet["recipient"], "recipient")
        receipt.update(job=packet["job"], lock=packet["lock"])
        clear = run(packet, args.deadline, receipt)
        sealed = encrypt(clear, cert)
        receipt.update(ok=True, plaintext_sha256=digest(clear), ciphertext_sha256=digest(sealed),
                       ciphertext=base64.b64encode(sealed).decode())
    except Exception as exc:
        receipt["error"] = type(exc).__name__
        if type(exc) is ValueError and str(exc).isidentifier():
            receipt["reason"] = str(exc)[:48]
    finally:
        receipt["finish_epoch"] = time.time()
        with open("return.json", "xb") as out:
            out.write(encode(receipt))
    if not receipt["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
