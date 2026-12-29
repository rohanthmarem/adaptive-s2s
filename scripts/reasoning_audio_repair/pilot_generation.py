from __future__ import annotations

import gc
import json
import time
from importlib.metadata import version
from pathlib import Path

from . import generation, pilot_inputs, recognition
from .common import CONFIG, ROOT, check_id, checkpoint, encoded, pin, require, seal
from .cost import generation_cost, times
from .measure_asr import exact_bytes
from .prefix import envelope


def engine():
    return {"settings": generation.DECODER, "source": checkpoint(Path(generation.__file__)),
            "runtime": checkpoint(ROOT / "src/inkling_duplex/apple_generation.py"),
            "software": {p: version(p) for p in ("mlx", "mlx-lm", "transformers", "torch", "tokenizers")}}


def bound_prompts(prepared, pilot, full, prompt_pin):
    raw, _ = envelope(pilot_inputs.prompt_path(), "prompt_gate", checkpoint(CONFIG), check_id(prompt_pin))
    record = json.loads(raw)
    require(encoded(record) == raw and record["prepared"] == prepared and record["pilot_asr"] == pilot
            and record["full_asr"] == full and record["environment"] == pilot_inputs.environment(), "prompt_sources")
    vocab = generation.tokenizer()
    require(all(record[k] == v for k, v in pilot_inputs.identities(vocab).items()), "tokenizer_identity")
    tasks, entries, items = pilot_inputs.requests(prepared, pilot)
    require(len(items) == len(record["rows"]) and len(entries) == record["clips"], "prompt_count")
    for row, (key, arm, prompt) in zip(record["rows"], items, strict=True):
        expected = {"key": key, "arm": arm, **pilot_inputs.prompt_record(vocab, prompt)}
        require(expected == row, "prompt_changed")
    return tasks, entries, items, record


def validate_output(output, row, stops):
    limit = generation.DECODER["new_tokens"]
    require(set(output) == {"prompt_ids", "prompt_tokens", "text", "tokens", "reason", "first_s", "elapsed_s"}
            and output["prompt_ids"] == row["ids"] and output["prompt_tokens"] == row["length"], "input_drift")
    tokens = output["tokens"]
    require(isinstance(tokens, list) and all(type(i) is int and i >= 0 for i in tokens)
            and isinstance(output["text"], str), "answer_shape")
    if row["length"] > generation.DECODER["max_prompt_tokens"]:
        require(output["reason"] == "overflow" and output["text"] == "" and not tokens
                and output["first_s"] is None and output["elapsed_s"] == 0, "overflow_policy")
        return
    require(0 < len(tokens) <= limit and not set(stops).intersection(tokens[:-1]), "bad_stop")
    reason = "stop" if tokens[-1] in stops else "limit"
    require(output["reason"] == reason and (reason == "stop" or len(tokens) == limit), "wrong_end")
    require(all(type(output[field]) in (int, float) for field in ("first_s", "elapsed_s"))
            and 0 < output["first_s"] <= output["elapsed_s"] < float("inf"), "clock_order")


def fresh_destination(digest):
    root = recognition.WORK
    folder = root / "answers" / digest
    ledger = root / "pilot_tickets"
    destination = generation.response_path(True)
    for path in (folder, ledger, destination, generation.response_path(False)):
        require(path.resolve() == root.resolve() / path.relative_to(root)
                and not path.exists() and not path.is_symlink(), "existing_generation")
    return folder, ledger, destination


def capture(inputs, spec, generate):
    tasks, entries, items, gate = inputs
    digest = pin(spec)
    folder, ledger, destination = fresh_destination(digest)
    answers, wall, paths = {}, [], []
    for index, (item, row) in enumerate(zip(items, gate["rows"], strict=True)):
        key, arm, prompt = item
        require((key, arm, pin(prompt)) == (row["key"], row["arm"], row["messages"]), "schedule_drift")
        ticket = {"index": index, "engine": digest, "input": pin(row)}
        reservation = seal(ledger / f"{index:02d}.start", "start", ticket)
        path = folder / key / (arm + ".json")
        require(not path.exists() and not path.is_symlink(), "existing_answer")
        before = time.perf_counter_ns()
        output = generate(prompt)
        elapsed = time.perf_counter_ns() - before
        validate_output(output, row, gate["stops"])
        require(elapsed > 0 and elapsed / 1e9 >= output["elapsed_s"], "invalid_timer")
        answer = {"engine": digest, "prompt": row["messages"], "output": output}
        receipt = seal(path, "answer", answer)
        seal(ledger / f"{index:02d}.end", "end", {"start": reservation, "answer": receipt, "request_ns": elapsed})
        answers.setdefault(key, {})[arm] = answer
        paths.append((path, answer))
        if output["reason"] != "overflow":
            wall.append(elapsed / 1e6)
    generation.check_answers(tasks, entries, answers, digest, True)
    protocol = checkpoint(CONFIG)
    require({path for path in folder.glob("*/*")} == {p for p, _ in paths}, "answer_inventory")
    for path, answer in paths:
        exact_bytes(path, "answer", answer, protocol)
    record = {"prepared": gate["prepared"], "asr": gate["pilot_asr"], "pilot": True,
              "engine": spec, "tasks": answers}
    costs = generation_cost(record)
    result = seal(destination, "generation", record)
    exact_bytes(destination, "generation", record, protocol)
    return {"pin": result, "requests": len(items), "cost": costs["all"], "request_ms": times(wall),
            "tokens": sum(len(answer["output"]["tokens"]) for _, answer in paths)}


def run(prepared, pilot, full, prompt_pin):
    from scripts.local_gpu import acquire_gpu

    start = time.perf_counter_ns()
    with acquire_gpu("P30 paired resource pilot"):
        inputs = bound_prompts(prepared, pilot, full, prompt_pin)
        gc.collect()
        ready = time.perf_counter_ns()
        import mlx.core as mx

        require(mx.metal.is_available() and mx.default_device().type == mx.gpu, "metal_required")
        mx.set_cache_limit(64 * 1024**2)
        spec = engine()
        fresh_destination(pin(spec))
        generate = generation.load_decoder()
        mx.synchronize()
        loaded = time.perf_counter_ns()
        result = capture(inputs, spec, generate)
        mx.synchronize()
        peak = int(mx.get_peak_memory())
    return {**result, "prompt_receipt": prompt_pin, "metal_peak_bytes": peak,
            "input_ns": ready - start, "load_ns": loaded - ready,
            "total_ns": time.perf_counter_ns() - start}
