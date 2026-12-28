from __future__ import annotations

import json
import math
import os
import sys
import traceback
from pathlib import Path
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from . import guard as primary
from .capture_data import prepare
from .capture_guard import END, LABEL, START
from .capture_io import (
    ARCHIVE, COUNT, HERE, INDEX, JOURNAL, REGISTRATION, REQUESTS, SUMMARY,
    accounting, digest, log, registration, require, write_once,
)


def authorized():
    protected = primary.protected
    parent = os.getppid()
    token = primary.read(HERE / "authorized.json")
    lock = Path.home() / ".cache/adaptive-s2s/local-llm-gpu.lock"
    require(
        START <= protected.utc() < END and not (HERE / "result.json").exists()
        and os.environ.get("SYNTHESIS_CAPTURE_PARENT") == str(parent) and token["parent"] == parent
        and token["registration"] == os.environ["SYNTHESIS_V11_CAPTURE"]
        and token["account_check"]["status_exit"] == 0
        and lock.read_text().strip() == f"{LABEL} (launcher PID {parent})"
        and os.getpriority(os.PRIO_PROCESS, 0) == 19 and os.getpid() == os.getpgrp()
        and all(os.environ.get(k) == "1" for k in protected.THREAD_LIMITS)
        and os.environ.get("HF_HUB_OFFLINE") == os.environ.get("TRANSFORMERS_OFFLINE") == "1"
        and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
        "Missing V11 worker authority",
    )


class TimedGeneration:
    def __init__(self, model, table, request, source):
        self.model = model
        self.table = table
        self.request = request
        self.source = source
        self.started = None
        self.ready = []
        self.tokens = []
        self.generated = False

    def generate(self, prompt, pad, stops, limit, *, bridge, slots):
        from inkling_duplex import apple_generation as apple

        require(
            not self.generated and prompt.tolist() == [list(self.request.prompt)]
            and pad == 248044 and list(stops) == self.source["stops"]
            and limit == self.source["decoder"]["max_new_tokens"] and bridge is self.table
            and slots.tolist() == [[float(i == self.request.code) for i in range(5)]],
            "Production request drift",
        )
        self.generated = True
        original = apple.greedy_ids

        def timed_greedy(step, stop_ids, budget):
            def timed_step(last):
                token = step(last)
                self.ready.append(perf_counter_ns() - self.started)
                self.tokens.append(token)
                return token

            return original(timed_step, stop_ids, budget)

        with patch.object(apple, "greedy_ids", timed_greedy):
            self.forward_start = perf_counter_ns() - self.started
            result = self.model.generate(prompt, pad, stops, limit, bridge=bridge, slots=slots)
            self.forward_end = perf_counter_ns() - self.started
        require(result[0] == self.tokens, "Greedy token trace mismatch")
        return result


def capture_one(model, table, request, vocab, source):
    from scripts import v6_dialogue_call as dialogue

    config = source["decoder"]
    generation = TimedGeneration(model, table, request, source)
    resources = dialogue.call.Resources(
        model=generation, render=None, vocab=vocab, stops=source["stops"], banks={"requested": table},
        source=None, estimate=None, fingerprint=config["table_sha256"],
    )
    generation.started = perf_counter_ns()
    try:
        result = dialogue.respond(request.text, request.code, (), config["mode"], resources)
    except (FloatingPointError, dialogue.call.reply.InvalidTurn) as error:
        return {"status": "failure"}, {
            "error": type(error).__name__, "respond_start_ns": generation.started,
            "step_return_ns": generation.ready,
            "return_ns": perf_counter_ns() - generation.started,
        }
    returned = perf_counter_ns() - generation.started
    ids = generation.tokens
    ticks = generation.ready
    stops = source["stops"]
    first, elapsed = result["first_token_seconds"], result["forward_seconds"]
    require(
        len(ticks) == len(ids) == result["generated_count"] and 0 < len(ids) <= config["max_new_tokens"]
        and all(type(t) is int and 0 <= t < model.vocab for t in ids)
        and not set(stops).intersection(ids[:-1])
        and (ids[-1] in stops or len(ids) == config["max_new_tokens"])
        and result["limited"] == (ids[-1] not in stops)
        and generation.forward_start <= ticks[0] <= ticks[-1] <= generation.forward_end <= returned
        and ticks == sorted(ticks) and math.isfinite(elapsed) and 0 < first <= elapsed
        and result["prompt_tokens"] == len(request.prompt) and result["history_exchanges"] == 0
        and result["audio_tokens"] == 8 and result["bridge_sha"] == config["table_sha256"]
        and result["control"] == "hard" and result["backend"] == "mlx",
        "Unexpected production trace",
    )
    body = ids if result["limited"] else ids[:-1]
    prefixes = [
        vocab.decode(body[:pos], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        for pos in range(1, len(body) + 1)
    ]
    require((prefixes[-1] if prefixes else "").strip() == result["text"], "Cumulative decode drift")
    payload = {
        "status": "generated", "tokens": ids, "prefixes": prefixes,
        "result": {k: result[k] for k in ("text", "generated_count", "limited", "speakable")},
    }
    clocks = {
        "respond_start_ns": generation.started, "step_return_ns": ticks,
        "return_ns": returned, "forward_start_ns": generation.forward_start,
        "forward_end_ns": generation.forward_end, "native_first_s": first, "native_forward_s": elapsed,
        "prefixes_done_ns": perf_counter_ns() - generation.started,
    }
    return payload, clocks


def generate_all(source, model, table, vocab, requests):
    results = {}
    with JOURNAL.open("xb") as journal:
        for index, (uid, request) in enumerate(requests.items()):
            authorized()
            require((END - primary.protected.utc()).total_seconds() > 6, "Insufficient capture time")
            ticket = {"key": uid, "index": index}
            log(journal, ticket | {"stage": "start"})
            result, clocks = capture_one(model, table, request, vocab, source)
            receipt = write_once(
                REQUESTS / f"{index:04d}.json", ticket | {"reply": result, "clocks": clocks},
            )
            log(journal, ticket | {"stage": result["status"], "sha256": receipt})
            results[uid] = result
            if (index + 1) % 60 == 0:
                print(f"V11 captured {index + 1} of {len(requests)} unique requests", flush=True)
    JOURNAL.chmod(0o400)
    return results


def run():
    os.umask(0o077)
    authorized()
    plan = registration()
    source = plan["input"]
    require(not any(p.exists() for p in (INDEX, JOURNAL, SUMMARY, ARCHIVE)), "Repeated capture")
    started = perf_counter_ns()
    cpu = process_time_ns()
    requests, turns, index, vocab, snapshot, table = prepare(source)
    write_once(INDEX, index)
    print(f"V11 bound {len(turns)} validation turns to {len(requests)} requests", flush=True)
    import mlx.core as mx
    from inkling_duplex.spoken_history import DialogueDecoder

    require(mx.metal.is_available() and mx.default_device().type == mx.gpu, "Metal unavailable")
    authorized()
    weights = [name for name in source["weights"] if name.endswith(".safetensors")]
    model = DialogueDecoder.load(snapshot, weights)
    require(model.width == 1024, "Unexpected decoder width")
    results = generate_all(source, model, table, vocab, requests)
    mx.synchronize()
    counts = accounting(check_files=True)
    require(counts["resolved"] == COUNT and counts["complete_lines"], "Missing request receipts")
    archive = {
        "split": "validation", "decoder": source["decoder"], "special_ids": sorted(set(vocab.all_special_ids)),
        "rows": [row | results[uid] for uid, row in turns],
    }
    authorized()
    write_once(ARCHIVE, archive)
    summary = {
        "registration": digest(REGISTRATION), "counts": counts,
        "digests": {p.name: digest(p) for p in (INDEX, JOURNAL, ARCHIVE)},
        "runtime": source["runtime"], "mlx_peak_bytes": int(mx.get_peak_memory()),
        "capture_wall_s": (perf_counter_ns() - started) / 1e9,
        "worker_cpu_s": (process_time_ns() - cpu) / 1e9, "coverage": None,
    }
    write_once(SUMMARY, summary)


if __name__ == "__main__":
    try:
        run()
    except Exception as error:
        frames = traceback.extract_tb(error.__traceback__)
        location = [(Path(f.filename).name, f.lineno) for f in frames]
        print(json.dumps({"error": type(error).__name__, "location": location}), file=sys.stderr)
        raise SystemExit(1) from None
