import argparse
import csv
import json
import shlex
import subprocess
from pathlib import Path

from benchmark_decode import LIVE, committed_prefix, engine_prompt, live_cases, stream_record
from benchmark_decode_placement import frozen_inputs
from inkling_decode import ADAPTER, ARTIFACTS, Q2, Q4_NAME, RELEASE, ROOT
from pilot_dataset import build_heldout_eval_rows, make_inkling2_renderer, render_inkling2_prompt_tokens
from report_decode_runs import PLANS, digest, read_json

from inkling_duplex.llm import Inkling, TinkerInkling

PRESETS = {
    "q4": ("q4_loop4", "checkpoint"),
    "q4-append": ("q4_loop4", "append"),
    "q2": ("q2_resident", "append"),
    "q2-streamed": ("q2_equal_budget_optimized", "append"),
}
PORT = 8091
URL = f"http://127.0.0.1:{PORT}"


def recipe(preset):
    plan, mode = PRESETS[preset]
    name = f"inkling-{preset}-live"
    args = ["--port", str(PORT)]
    if plan == "q4_loop4":
        model, layout = Q4_NAME, "loop4-c1024"
        args.extend(["--profile", "loop", "--loop-layers", "4", "--cache-mib", "1024"])
    else:
        model = Q2.name
        host = PLANS[plan]["host_expert_layers"]
        args.extend(["--profile", "loop" if host else "resident", "--base-gguf", str(Q2.relative_to(ROOT))])
        layout = "resident"
        if host:
            cache = str(PLANS[plan]["cache_mib"])
            layout = f"host0-4-21-23-c{cache}"
            args.extend(["--host-expert-layers", *map(str, host), "--cache-mib", cache])
    args.extend(["--ctx", "1024"])
    manifest = read_json(LIVE.with_name("m5.json"))
    gguf = manifest["gguf"]["sha256"][model][:12]
    lora = manifest["lora"]["sha256"][:12]
    model_id = f"inkling2-mini-{gguf}-lora{lora}-{RELEASE}-{layout}-ctx1024-{mode}"
    flags = ["--url", URL, "--model-id", model_id, "--max-tokens", "56"]
    if mode == "append":
        flags.append("--append-prefill")
        args.append("--append-prefill")
    launch = [
        "daemon-run",
        "--name",
        name,
        "--port",
        str(PORT),
        "--log",
        f"out/decode/live-{preset}.log",
        "--",
        "env",
        "HF_HUB_OFFLINE=1",
        "OMP_NUM_THREADS=1",
        "VECLIB_MAXIMUM_THREADS=1",
        "OPENBLAS_NUM_THREADS=1",
        "MKL_NUM_THREADS=1",
        "TOKENIZERS_PARALLELISM=false",
        ".venv/bin/python",
        "-u",
        "scripts/inkling_decode.py",
        "serve",
        *args,
    ]
    return {
        "launch": shlex.join(launch),
        "replay_flags": shlex.join(flags),
        "stop": shlex.join(["daemon-run", "stop", name]),
        "model": model,
        "plan": plan,
        "mode": mode,
    }


def verify_launcher(settings):
    command = shlex.split(settings["launch"])
    name = command[command.index("--name") + 1]
    entries = json.loads(subprocess.check_output(["daemon-run", "list"], timeout=5))
    expected = command[command.index("--") + 1 :]
    launchers = [
        entry
        for entry in entries
        if entry["name"] == name and entry["alive"] and entry["cmd"] == expected and Path(entry["cwd"]) == ROOT
    ]
    if len(launchers) != 1:
        raise ValueError("Start the matching local launcher before testing it")


def verify_server(llm, settings):
    def get(route):
        response = llm.client.get(URL + route, timeout=5)
        response.raise_for_status()
        return response.json()

    props, adapters = get("/props"), get("/lora-adapters")
    server_id = Path(get("/v1/models")["data"][0]["id"]).name
    if (
        get("/health")["status"] != "ok"
        or props["build_info"].split("-")[0] != RELEASE
        or server_id != settings["model"]
        or props["total_slots"] != 1
        or props["default_generation_settings"]["n_ctx"] != 1024
        or Path(props["model_path"]).name != settings["model"]
        or len(adapters) != 1
        or adapters[0]["id"] != 0
        or adapters[0]["scale"] != 1
        or Path(adapters[0]["path"]).name != ADAPTER.name
    ):
        raise ValueError("Unexpected live model or LoRA configuration")
    return {
        "build": props["build_info"],
        "server_model_id": server_id,
        "adapter": ADAPTER.name,
        "scale": adapters[0]["scale"],
    }


def token_cases():
    controls, _ = frozen_inputs(ARTIFACTS / "phase4-rows.json")
    cases = [*controls, *build_heldout_eval_rows()]
    prompts = {c.example_id: c.render_inkling()[0] for c in cases}
    prompts.update({r["id"]: r["prompt"] for r in live_cases(read_json(LIVE))})
    if len(prompts) != 118:
        raise ValueError("Expected 110 controls, four pilot prompts and four live prompts")
    return cases, prompts


def prepare_hashes(path):
    cases, prompts = token_cases()
    renderer = make_inkling2_renderer()
    local = TinkerInkling(tokenizer=renderer.tokenizer)
    hashes = {key: digest(json.dumps(local.tokenize(prompt))) for key, prompt in prompts.items()}
    for case in cases:
        if hashes[case.example_id] != digest(json.dumps(render_inkling2_prompt_tokens(renderer, case))):
            raise ValueError(f"Official renderer mismatch for {case.example_id}")
    if local._client is not None or (path.exists() and read_json(path) != hashes):
        raise ValueError("Offline renderer or original token hashes changed")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"token_hashes": len(hashes)}))


def check(args, settings):
    verify_launcher(settings)
    with args.rows.open() as source:
        rows = [
            r
            for r in csv.DictReader(source)
            if r["plan"] == settings["plan"]
            and r["mode"] == settings["mode"]
            and r["experiment"] != "prefill"
            and r["suite"] in {"live", "engine"}
        ]
    live = read_json(LIVE)
    prompts = {r["id"]: r["prompt"] for r in live_cases(live)}
    prompts["duplex_engine"] = engine_prompt(live)
    llm = Inkling(
        URL,
        slot=0,
        max_tokens=56,
        temperature=0,
        lora=[{"id": 0, "scale": 1.0}],
        append_prefill=settings["mode"] == "append",
    )
    with llm.client:
        report = verify_server(llm, settings)
        if args.token_hashes:
            _, test_prompts = token_cases()
            hashes = {key: digest(json.dumps(llm.tokenize(prompt))) for key, prompt in test_prompts.items()}
            if hashes != read_json(args.token_hashes):
                raise ValueError("Tokenizer drift from the offline renderer")
            report["matched_token_ids"] = len(hashes)
        report["replays"] = []
        for key, prompt in prompts.items():
            expected = [r for r in rows if r["id"] == key]
            if len(expected) < 2 or {r["prompt_sha256"] for r in expected} != {digest(prompt)}:
                raise ValueError(f"Missing matching benchmark prompts for {key}")
            count = llm.prime_prefix(committed_prefix(prompt))
            row = stream_record(llm, prompt, True)
            reply = digest(row["text"])
            if row["server"]["cache_n"] != count or {r["reply_sha256"] for r in expected} != {reply}:
                raise ValueError(f"Live reply or retained prefix changed for {key}")
            report["replays"].append({"id": key, "cache_n": count, "reply_sha256": reply})
    return report


def main():
    parser = argparse.ArgumentParser(
        description="Print a local launch recipe or check the running decoder against paired replies."
    )
    parser.add_argument("preset", choices=PRESETS)
    parser.add_argument("--rows", type=Path, default=LIVE.parent / "paired/rows.csv")
    parser.add_argument("--token-hashes", type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true")
    action.add_argument("--prepare-token-hashes", type=Path)
    args = parser.parse_args()
    if args.prepare_token_hashes:
        prepare_hashes(args.prepare_token_hashes)
        return
    result = recipe(args.preset)
    if args.check:
        result["verified"] = check(args, result)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
