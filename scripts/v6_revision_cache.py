import argparse
import hashlib
import json
import math
import re
import statistics
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit

from inkling_duplex.llm import TEXT, USER, Inkling, StreamStats, render_header
from scripts.v6_live_audit import BASE, read, signature

MANIFEST = Path("experiments/encoder_v6/live_wiring.json")
PLAN = Path("experiments/encoder_v6/revision_cache_plan.json")
ARMS = ("cold", "restore")


class PrefixState:
    def __init__(self, client, url, filename):
        parts = urlsplit(url)
        if (
            parts.scheme != "http"
            or parts.hostname != "127.0.0.1"
            or not parts.port
            or parts.username is not None
            or parts.path
            or parts.query
            or parts.fragment
        ):
            raise ValueError("Expected a local, isolated llama-server")
        if not re.fullmatch(r"[a-z0-9_-]+\.bin", filename):
            raise ValueError("Invalid slot name")
        self.client = client
        self.url = url + "/slots/0?action="
        self.filename = filename
        self.prefix = None
        self.size = None
        self.tokens = None

    def _operation(self, action):
        response = self.client.post(self.url + action, json={"filename": self.filename})
        response.raise_for_status()
        result = response.json()
        if result["id_slot"] != 0 or result["filename"] != self.filename:
            raise ValueError("Wrong server slot")
        return result

    def save(self, prefix, tokens):
        if self.prefix is not None or not prefix or tokens < 1:
            raise ValueError("Expected a new primed slot")
        result = self._operation("save")
        if result["n_saved"] != tokens or result["n_written"] <= 0:
            raise ValueError("Incomplete prefix")
        self.prefix, self.tokens, self.size = prefix, tokens, result["n_written"]

    def restore(self, prompt):
        if (
            self.prefix is None
            or not prompt.startswith(self.prefix)
            or prompt == self.prefix
        ):
            raise ValueError("Missing or different committed prefix")
        result = self._operation("restore")
        if (result["n_restored"], result["n_read"]) != (self.tokens, self.size):
            raise ValueError("Mismatched restore")


def paired(rows, n, prefix_tokens):
    if len(rows) != n * 2 or not n or not prefix_tokens:
        raise ValueError("Incomplete prefix comparison")
    arms = {name: {r["index"]: r for r in rows if r["arm"] == name} for name in ARMS}
    if any(set(arm) != set(range(n)) for arm in arms.values()):
        raise ValueError("Mismatched order or repeated prompts")
    matched = [(arms["cold"][i], arms["restore"][i]) for i in range(n)]
    for a, b in matched:
        if (
            a["prompt"] != b["prompt"]
            or a["cache_n"] != 0
            or b["cache_n"] != prefix_tokens
            or a["prompt_n"] != b["cache_n"] + b["prompt_n"]
        ):
            raise ValueError("Prompt or token count drift")
    delta = [
        a["ttft_ms"] - b["ttft_ms"] for a, b in matched if a["tokens"] and b["tokens"]
    ]
    for r in rows:
        if (
            (r["tokens"] and not 0 < r["ttft_ms"] <= r["total_ms"])
            or r["total_ms"] <= 0
            or not math.isfinite(r["total_ms"])
        ):
            raise ValueError("Broken stream clock")
    if not delta:
        raise ValueError("No non-empty comparisons")
    return {
        "n": n,
        "nonempty_pairs": len(delta),
        "output_identical": sum(
            a["output"] == b["output"] and a["tokens"] == b["tokens"]
            for a, b in matched
        ),
        "wins": sum(x > 0 for x in delta),
        "median_saved_ms": statistics.median(delta),
        "total_median_saved_ms": statistics.median(
            a["total_ms"] - b["total_ms"] for a, b in matched
        ),
        "arms": {
            name: {
                "empty": sum(not r["tokens"] for r in arm.values()),
                "median_ttft_ms": statistics.median(
                    r["ttft_ms"] for r in arm.values() if r["tokens"]
                ),
                "median_total_ms": statistics.median(
                    r["total_ms"] for r in arm.values()
                ),
            }
            for name, arm in arms.items()
        },
    }


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def prompts():
    source = read(MANIFEST)["pauses"]
    prefixes = set()
    entries = {}
    for filename, sha in sorted(source["files"].items()):
        if not filename.endswith(".trace.json"):
            continue
        path = BASE / "pause_wall" / filename
        if signature(path) != sha:
            raise ValueError("Trace changed")
        record = read(path)
        prefix = (
            render_header(record["settings"]["system"], record["settings"]["effort"])
            + USER
            + TEXT
        )
        prefixes.add(prefix)
        if record["model_id"] != source["model"]:
            raise ValueError("Inconsistent server")
        for stream in record["streams"][1:]:
            prompt = stream["prompt"]
            if not prompt.startswith(prefix):
                raise ValueError("Different initial user prefix")
            entries.setdefault(digest(prompt), prompt)
    if len(prefixes) != 1 or len(entries) != 32:
        raise ValueError("Missing revised prompts")
    return prefixes.pop(), entries


def lock():
    prefix, entries = prompts()
    plan = {
        "inputs": signature(MANIFEST),
        "scope": "same_prompt_after_one_or_more_streams",
        "prefix": digest(prefix),
        "requests": list(entries),
        "model": read(MANIFEST)["pauses"]["model"],
        "n_predict": 56,
        "temperature": 0.0,
        "slot": 0,
        "arms": ARMS,
        "alternating": True,
        "primary": "paired_nonempty_median_ttft_ms_includes_restore",
        "secondary": [
            "same_text_and_count",
            "empty",
            "total_latency_including_empty",
            "cold_setup_and_save_ms",
        ],
        "gate": {"median_saved_ms": 250, "text_and_count_changed": 0, "added_empty": 0},
        "references": [
            "https://github.com/ggml-org/llama.cpp/blob/b13718/tools/server/README.md",
            "https://arxiv.org/abs/2609.33443",
        ],
    }
    with PLAN.open("x") as fp:
        json.dump(plan, fp, indent=2)
        fp.write("\n")
    print(len(entries), plan["prefix"])


def measure(llm, store, arm, index, prompt):
    start = time.perf_counter()
    if arm == "restore":
        store.restore(prompt)
    loaded = time.perf_counter()
    stats = StreamStats()
    pieces = []
    first = None
    for part in llm.stream(prompt, stats, cache_prompt=arm == "restore"):
        if first is None:
            first = time.perf_counter()
        pieces.append(part)
    end = time.perf_counter()
    timings = stats.server_timings
    if timings.get("predicted_n", 0) < 1:
        raise ValueError("Missing generation receipt")
    return {
        "index": index,
        "prompt": digest(prompt),
        "arm": arm,
        "output": "".join(pieces),
        "tokens": stats.tokens,
        "ttft_ms": (first - start) * 1000 if first else None,
        "total_ms": (end - start) * 1000,
        "load_ms": (loaded - start) * 1000,
        "cache_n": timings["cache_n"],
        "prompt_n": timings["prompt_n"],
        "server": timings,
    }


def run(url, out, pilot=False):
    plan = read(PLAN)
    prefix, entries = prompts()
    if (
        signature(MANIFEST) != plan["inputs"]
        or digest(prefix) != plan["prefix"]
        or list(entries) != plan["requests"]
    ):
        raise ValueError("Frozen request mismatch")
    out.mkdir(exist_ok=False, parents=True)
    rows = []
    llm = Inkling(
        url,
        slot=0,
        max_tokens=plan["n_predict"],
        temperature=plan["temperature"],
        lora=[{"id": 0, "scale": 1.0}],
        append_prefill=True,
    )
    try:
        store = PrefixState(llm.client, url, "sys_" + uuid.uuid4().hex + ".bin")
        tokens = llm.tokenize(prefix)
        for prompt in entries.values():
            if llm.tokenize(prompt)[: len(tokens)] != tokens:
                raise ValueError("Prefix boundary retokenized")
        llm._thinking_id()
        llm._stop_token_ids()
        start = time.perf_counter()
        store.save(prefix, llm.prime_prefix(prefix))
        elapsed = (time.perf_counter() - start) * 1000
        print("Primed", store.tokens, store.size, elapsed, flush=True)
        with (out / "results.jsonl").open("x") as fp:
            for i, prompt in enumerate(entries.values()):
                for arm in ARMS if i % 2 == 0 else ARMS[::-1]:
                    record = measure(llm, store, arm, i, prompt)
                    rows.append(record)
                    fp.write(json.dumps(record, allow_nan=False) + "\n")
                    fp.flush()
                    print(
                        i,
                        arm,
                        record["cache_n"],
                        record["tokens"],
                        record["ttft_ms"],
                        flush=True,
                    )
                if pilot and i == 1:
                    break
        response = paired(rows, 2 if pilot else len(entries), store.tokens)
        response["median_restore_ms"] = statistics.median(
            r["load_ms"] for r in rows if r["arm"] == "restore"
        )
        report = {
            "protocol": signature(PLAN),
            "code": signature(Path(__file__)),
            "rows": signature(out / "results.jsonl"),
            "pilot": pilot,
            "metrics": response,
            "setup_ms": elapsed,
            "state_bytes": store.size,
            "prefix_tokens": store.tokens,
        }
        (out / "aggregate.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        print(response)
    finally:
        llm.client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("lock", "pilot", "run"))
    parser.add_argument("--url", default="http://127.0.0.1:18094")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.action == "lock":
        lock()
    else:
        run(
            args.url,
            args.out or BASE / ("revision_" + args.action),
            args.action == "pilot",
        )
