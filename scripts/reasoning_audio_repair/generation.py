from __future__ import annotations

import argparse
import time
from importlib.metadata import version
from pathlib import Path

from .archive import PREPARED
from .common import (
    PLAN, ROOT, WORK, check_id, checkpoint, load, offline, ordered, pin, require, seal, show, verify_files,
)
from .recognition import keys_for, read_asr, snapshot


DECODER = PLAN["decoder"]


def messages(users, prior, use_history, absent_prior=None):
    require(len(users) == len(prior) + 1 and all(isinstance(s, str) for s in users), "unaligned_history")
    if absent_prior is not None:
        require(type(absent_prior) is int and absent_prior == len(prior) >= 2 and prior[-1] is None,
                "invalid_absent_slot")
    released = prior if absent_prior is None else prior[:-1]
    require(all(isinstance(s, str) and s.strip() for s in released), "unconfirmed_history")
    result = [{"role": "system", "content": DECODER["system"]}]
    if use_history:
        for number, (question, answer) in enumerate(zip(users[:-1], prior, strict=True), start=1):
            result.append({"role": "user", "content": question})
            if number == absent_prior:
                continue
            result.append({"role": "assistant", "content": answer})
    result.append({"role": "user", "content": users[-1]})
    return result


def arms(task, transcripts):
    views = {
        "asr": [transcripts[clip["sha256"]]["text"] for clip in task["audio"]],
        "reference": task["reference"],
    }
    result = {}
    for name, users in views.items():
        for mode in ("current", "history"):
            result[f"{name}_{mode}"] = messages(users, task["prior"], mode == "history", task.get("absent_prior"))
        require(result[name + "_current"][-1] == result[name + "_history"][-1], "changed_current")
    require(set(result) == set(PLAN["arms"]), "missing_arm")
    return result


def safe_ids(vocab, prompt):
    special = set(vocab.all_special_ids)
    for message in prompt:
        text = message["content"]
        require(not special.intersection(vocab.encode(text, add_special_tokens=False))
                and not any(marker in text for marker in ("<think>", "</think>", "<tool_call>", "</tool_call>")),
                "embedded_control")
    rendered = vocab.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=DECODER["enable_thinking"])
    blocks = rendered.split("<|im_start|>")
    require(len(blocks) == len(prompt) + 2 and blocks[-1].startswith("assistant\n"), "role_count")
    for message, block in zip(prompt, blocks[1:-1], strict=True):
        role, sep, content = block.partition("\n")
        body, end, _ = content.partition("<|im_end|>")
        require(sep and end and role == message["role"] and body.endswith(message["content"]), "lost_message")
        if role == "user":
            require(body == message["content"], "changed_user")
    return vocab.encode(rendered, add_special_tokens=False)


def tokenizer():
    from transformers import AutoTokenizer

    vocab_path = ROOT / "out/encoder_v6/qwen/0.8B" / DECODER["revision"]
    verify_files(vocab_path, DECODER["tokenizer"])
    require({p.name for p in vocab_path.iterdir() if p.is_file()} == set(DECODER["tokenizer"]), "tokenizer_files")
    return AutoTokenizer.from_pretrained(vocab_path, local_files_only=True, trust_remote_code=False, token=False)


def load_decoder():
    import torch

    from inkling_duplex.apple_generation import AppleDecoder

    torch.set_num_threads(1)
    folder = snapshot(DECODER)
    verify_files(folder, {**DECODER["weights"], "config.json": DECODER["tokenizer"]["config.json"]})
    vocab = tokenizer()
    stops = {vocab.convert_tokens_to_ids(token) for token in DECODER["stops"]}
    require(len(stops) == len(DECODER["stops"]) and stops.issubset(vocab.all_special_ids), "wrong_stops")
    model = AppleDecoder.load(folder, list(DECODER["weights"]))

    def generate(prompt):
        ids = safe_ids(vocab, prompt)
        info = {"prompt_ids": pin(ids), "prompt_tokens": len(ids)}
        if len(ids) > DECODER["max_prompt_tokens"]:
            return {**info, "text": "", "tokens": [], "reason": "overflow", "first_s": None, "elapsed_s": 0.}
        tokens, first, elapsed = model.generate(torch.tensor([ids], dtype=torch.int32), vocab.pad_token_id,
                                                stops, DECODER["new_tokens"])
        stopped = tokens[-1] in stops
        visible = tokens[:-1] if stopped else tokens
        text = vocab.decode(visible, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        return {**info, "text": text, "tokens": tokens, "reason": "stop" if stopped else "limit",
                "first_s": first, "elapsed_s": elapsed}

    return generate


def decode_cached(path, engine, prompt, generate):
    digest = pin(prompt)
    if not path.exists():
        record = {"engine": engine, "prompt": digest, "output": generate(prompt)}
        seal(path, "answer", record)
    result = load(path, "answer")
    require(result["prompt"] == digest and result["engine"] == engine, "answer_cache_identity")
    output = result["output"]
    require(isinstance(output["text"], str) and output["reason"] in ("stop", "limit", "overflow")
            and len(output["tokens"]) <= DECODER["new_tokens"], "invalid_answer")
    return result


def response_path(pilot):
    return WORK / ("generation_pilot.json" if pilot else "generation.json")


def check_answers(tasks, entries, records, engine, pilot):
    keys = keys_for(tasks, pilot)
    require(set(records) == set(keys), "incomplete_generation")
    for key in keys:
        prompts = arms(tasks[key], entries)
        require(set(records[key]) == set(prompts), "incomplete_comparison")
        for arm, prompt in prompts.items():
            record = records[key][arm]
            require(record["engine"] == engine and record["prompt"] == pin(prompt), "answer_context_changed")


def frozen(key, index_pin, pilot=False):
    answers = load(response_path(pilot), "generation", check_id(key))
    prepared = load(PREPARED, "prepared", answers["prepared"])
    require(answers["pilot"] is pilot and prepared["index"] == index_pin, "wrong_generation")
    entries = read_asr(prepared["tasks"], answers["prepared"], answers["asr"], pilot)["entries"]
    check_answers(prepared["tasks"], entries, answers["tasks"], pin(answers["engine"]), pilot)
    return answers, prepared["tasks"]


def run(prepared_pin, asr_pin, pilot, pilot_pin):
    from scripts.local_gpu import acquire_gpu

    prepared = load(PREPARED, "prepared", check_id(prepared_pin))
    tasks = prepared["tasks"]
    asr = read_asr(tasks, prepared_pin, asr_pin, pilot)
    engine = {"settings": DECODER, "source": checkpoint(Path(__file__)),
              "runtime": checkpoint(ROOT / "src/inkling_duplex/apple_generation.py"),
              "software": {p: version(p) for p in ("mlx", "mlx-lm", "transformers", "torch", "tokenizers")}}
    digest = pin(engine)
    if not pilot:
        previous, _ = frozen(pilot_pin, prepared["index"], True)
        require(previous["engine"] == engine and previous["prepared"] == prepared_pin, "changed_pilot_engine")
    records, generate = {}, None
    start = time.perf_counter_ns()
    with acquire_gpu("P30 fixed context response generation"):
        for key in keys_for(tasks, pilot):
            prompts = arms(tasks[key], asr["entries"])
            records[key] = {}
            for arm in ordered(prompts, "arms_" + key):
                path = WORK / "answers" / digest / key / (arm + ".json")
                if not path.exists() and generate is None:
                    generate = load_decoder()
                records[key][arm] = decode_cached(path, digest, prompts[arm], generate)
    check_answers(tasks, asr["entries"], records, digest, pilot)
    if not pilot:
        require(all(records[k] == v for k, v in previous["tasks"].items()), "pilot_answers_changed")
    body = {"pilot": pilot, "prepared": prepared_pin, "asr": asr_pin, "engine": engine, "tasks": records}
    key = seal(response_path(pilot), "generation", body)
    outputs = [record["output"] for batch in records.values() for record in batch.values()]
    return {"pin": key, "tasks": len(records), "requests": len(outputs),
            "prompt_tokens": sum(r["prompt_tokens"] for r in outputs),
            "output_tokens": sum(len(r["tokens"]) for r in outputs),
            "decoder_seconds": sum(r["elapsed_s"] for r in outputs), "stage_ns": time.perf_counter_ns() - start}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared-pin", required=True)
    parser.add_argument("--asr-pin", required=True)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--pilot", action="store_true")
    stage.add_argument("--pilot-pin")
    args = parser.parse_args()
    offline()
    show(run(args.prepared_pin, args.asr_pin, args.pilot, args.pilot_pin))


if __name__ == "__main__":
    main()
