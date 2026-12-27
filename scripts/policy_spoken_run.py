import argparse
import itertools
import json
import subprocess
import time
from pathlib import Path

import httpx

from inkling_duplex.llm import Inkling, StreamStats, ThinkingStripper
from inkling_duplex.phrases import PhraseSplitter
from policy_spoken_capture import BINDING, CHOICE, FREEZE, preflight, verify_inputs
from policy_spoken_data import PANEL, REGIONS, RUNS, SPLITS, digest, file_hash, read

URL = "http://127.0.0.1:18094"


def arms_for(split, spec):
    dev = spec["design"]["development"]
    if split == "dev":
        return dev
    selected = read(CHOICE)
    if (
        selected["capture"] != file_hash(BINDING)
        or selected["dev_outputs"] != file_hash(RUNS / "dev.jsonl")
        or selected["winner"] not in dev[2:]
    ):
        raise ValueError("Missing development decision or mismatched evidence")
    return [*dev[:2], selected["winner"]]


def requests(panel, inputs, arms):
    if len(arms) == 4:
        orders = [[arms[(i + j) % 4] for j in (0, 1, 3, 2)] for i in range(4)]
    else:
        orders = list(itertools.permutations(arms))
    for i, question in enumerate(sorted(panel, key=lambda r: r["question"])):
        for j in range(len(REGIONS)):
            key = f"{question['row']}/{REGIONS[(i + j) % len(REGIONS)]}"
            order = orders[(i * len(REGIONS) + j) % len(orders)]
            for arm in order:
                job = inputs[key]["requests"][arm]
                yield {
                    "key": key, "arm": arm, "source": job["source"],
                    "pcm": inputs[key]["pcm_sha256"],
                    "request": digest(json.dumps(job, sort_keys=True)),
                }, job


def validated_rows(path, jobs, partial=False):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) > len(jobs) or (len(rows) != len(jobs) and not partial):
        raise ValueError("Incomplete or repeated output")
    for row, (meta, _) in zip(rows, jobs):
        if any(row.get(k) != value for k, value in meta.items()):
            raise ValueError("Output does not match the scheduled request")
        if row["cached"] or not isinstance(row["reply"], str):
            raise ValueError("Changed cold generation constraints")
    return rows


def validate_launcher(decoder):
    from inkling_decode import loop_placement

    port = URL.rsplit(":", 1)[-1]
    pid = subprocess.check_output(
        ["lsof", "-nP", "-a", "-t", f"-iTCP:{port}", "-sTCP:LISTEN"], text=True, timeout=5
    ).strip()
    if not pid.isdigit():
        raise ValueError("Expected one local decoder process")
    command = subprocess.check_output(["ps", "-ww", "-p", pid, "-o", "command="], text=True, timeout=5).split()
    expected = {
        "--host": "127.0.0.1", "--port": port, "-c": str(decoder["n_ctx"]),
        "-ot": loop_placement(decoder["loop_layers"], None), "--moe-cache-mib": str(decoder["cache_mib"]),
        "--ctx-checkpoints": "0", "-np": str(decoder["total_slots"]),
    }
    if not all(command.count(k) == 1 and command[command.index(k) + 1] == v for k, v in expected.items()):
        raise ValueError("Expected loop8 c512 with append prefill on the local evaluation port")


def validate_server(client, decoder):
    def get(route):
        response = client.get(URL + route, timeout=5)
        response.raise_for_status()
        return response.json()

    props, adapters = get("/props"), get("/lora-adapters")
    model = Path(get("/v1/models")["data"][0]["id"]).name
    if (
        get("/health").get("status") != "ok"
        or props["build_info"] != decoder["build"]
        or Path(props["model_path"]).name != decoder["gguf"]
        or model != decoder["gguf"]
        or props["total_slots"] != decoder["total_slots"]
        or props["default_generation_settings"]["n_ctx"] != decoder["n_ctx"]
        or len(adapters) != 1
        or adapters[0]["id"] != 0
        or adapters[0]["scale"] != decoder["adapter"]["scale"]
        or Path(adapters[0]["path"]).name != Path(decoder["adapter"]["file"]).name
    ):
        raise ValueError("Unexpected model, context or adapter")


def spoken_reply(llm, job, token_limit):
    if not job["prompt"]:
        return {"reply": job["direct"], "tokens": 0, "cached": 0, "capped": False}
    stats = StreamStats()
    cleaner, splitter = ThinkingStripper(), PhraseSplitter()
    phrases = []
    for piece in llm.stream(job["prompt"], stats, cache_prompt=False):
        text = cleaner.feed(piece)
        if text:
            phrases.extend(splitter.feed(text))
    tail = cleaner.flush()
    if tail:
        phrases.extend(splitter.feed(tail))
    phrases.extend(splitter.flush())
    timing = stats.server_timings
    if timing.get("cache_n") != 0 or timing.get("predicted_n", 0) < 1:
        raise RuntimeError("Incomplete or non-cold server record")
    tokens = timing["predicted_n"]
    return {
        "reply": " ".join(phrases), "tokens": tokens, "cached": timing["cache_n"],
        "prompt_tokens": timing["prompt_n"], "capped": tokens >= token_limit,
    }


def schedule(spec, split):
    inputs = verify_inputs()
    panel = [r for r in read(PANEL)["questions"] if r["split"] == split]
    arms = arms_for(split, spec)
    return list(requests(panel, inputs, arms))


def run(spec, split, resume):
    jobs = schedule(spec, split)
    path = RUNS / f"{split}.jsonl"
    prior = validated_rows(path, jobs, partial=True) if resume else []
    if len(prior) == len(jobs):
        raise ValueError("No missing requests")
    if split == "dev" and CHOICE.exists():
        raise ValueError("Development decision already exists")
    decoder = spec["runtime"]["decoder"]
    validate_launcher(decoder)
    llm = Inkling(
        URL, append_prefill=spec["runtime"]["append_prefill"],
        **{k: decoder[k] for k in ("max_tokens", "temperature", "slot", "lora")},
    )
    llm.client.close()
    llm.client = httpx.Client(timeout=60, trust_env=False)
    try:
        validate_server(llm.client, decoder)
        started = time.perf_counter()
        print("cold requests", len(jobs), "resume", len(prior), "lock", file_hash(FREEZE), flush=True)
        with path.open("a" if resume else "x") as out:
            for i, (meta, request) in enumerate(jobs[len(prior):], len(prior) + 1):
                before = time.perf_counter()
                result = spoken_reply(llm, request, decoder["max_tokens"])
                result["seconds"] = round(time.perf_counter() - before, 4)
                out.write(json.dumps(meta | result, allow_nan=False) + "\n")
                out.flush()
                if i % 12 == 0 or i == len(jobs):
                    elapsed = time.perf_counter() - started
                    print(split, i, len(jobs), "elapsed", round(elapsed, 1),
                          "estimated remaining", round(elapsed * (len(jobs) - i) / (i - len(prior)), 1),
                          flush=True)
    finally:
        llm.client.close()
    print(split, len(validated_rows(path, jobs)), file_hash(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=SPLITS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(preflight(), args.split, args.resume)
