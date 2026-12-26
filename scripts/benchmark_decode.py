import argparse
import json
import socket
import subprocess
import threading
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import monotonic

import httpx
from build_decode_reference import LIBRARY
from inkling_decode import add_server_options, check_sample, memory_sample, monitor_memory, server_command
from local_gpu import local_server
from pilot_dataset import PilotExample, build_heldout_eval_rows

from inkling_duplex.llm import (
    END,
    END_SAMPLING,
    MODEL,
    RANKING_GUIDANCE,
    TEXT,
    THINKING,
    USER,
    VOICE_PERSONA,
    Inkling,
    StreamStats,
    ThinkingStripper,
    Turn,
    render_header,
    render_prompt,
    stable_prefix,
)
from inkling_duplex.phrases import PhraseSplitter

LIVE = Path(__file__).resolve().parents[1] / "experiments/decode/live_prompts.json"
SYSTEM = VOICE_PERSONA + RANKING_GUIDANCE


@contextmanager
def guarded_server(command, directory, port):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
    started = monotonic()
    samples = [memory_sample()]
    check_sample(samples[0])
    errors = []
    url = f"http://127.0.0.1:{port}"
    with local_server(command, directory / "server.log") as proc:

        def monitor():
            try:
                monitor_memory(proc, samples[0], samples.append)
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                errors.append(exc)

        watcher = threading.Thread(target=monitor, daemon=True)
        watcher.start()
        try:
            with httpx.Client(base_url=url, timeout=2, trust_env=False) as health:
                while monotonic() - started < 120:
                    if proc.poll() is not None:
                        raise RuntimeError(f"llama-server exited with status {proc.returncode}")
                    try:
                        if health.get("/health").status_code == 200:
                            break
                    except httpx.HTTPError:
                        pass
                    try:
                        proc.wait(timeout=0.25)
                    except subprocess.TimeoutExpired:
                        pass
                else:
                    raise TimeoutError("llama-server did not become healthy")
            yield url, monotonic() - started
        finally:
            proc.terminate()
            watcher.join(timeout=3)
            (directory / "memory.json").write_text(json.dumps(samples, indent=2) + "\n")
            if errors:
                raise errors[0]


def live_cases(report):
    for row in report["live_e2e_audio_demos"]:
        user = Turn("user", row["asr_text"], row["cue_suffix"])
        yield {
            "id": f"{row['speaker']}_{row['sentence_code']}",
            "prompt": render_prompt(SYSTEM, [user]),
            "expected": row["reply_adapted_lora_on"],
            "previous_s": row["latency_ms"]["llm_total"] / 1000,
            "transcript": user.text,
        }


def engine_prompt(report):
    cue = report["duplex_engine"]["cue_suffix"]
    transcript, _ = json.JSONDecoder().raw_decode(cue)
    return render_prompt(SYSTEM, [Turn("user", transcript, cue)])


def committed_prefix(prompt):
    header, marker, _ = prompt.rpartition(USER + TEXT)
    if not marker:
        raise ValueError("Missing user boundary")
    return header + marker


def stream_record(llm, prompt, cache_prompt):
    stats = StreamStats()
    pieces = []
    stripper = ThinkingStripper()
    splitter = PhraseSplitter()
    first_token_wall_s = None
    first_phrase_s = None
    started = monotonic()
    for piece in llm.stream(prompt, stats, cache_prompt=cache_prompt):
        if first_token_wall_s is None:
            first_token_wall_s = monotonic() - started
        pieces.append(piece)
        if splitter.feed(stripper.feed(piece)) and first_phrase_s is None:
            first_phrase_s = monotonic() - started
    wall_s = monotonic() - started
    reply = "".join(pieces)
    if not reply.strip() or any(tag in reply for tag in (END_SAMPLING, THINKING, TEXT, END, USER, MODEL)):
        raise ValueError(f"Unexpected model output {reply!r}")
    if not {"cache_n", "prompt_n", "predicted_n"}.issubset(stats.server_timings):
        raise RuntimeError("Incomplete decoder stream, missing final server timings")
    return {
        "text": reply,
        "first_token_s": stats.first_token_s,
        "first_token_wall_s": first_token_wall_s,
        "first_phrase_s": first_phrase_s if first_phrase_s is not None else wall_s,
        "total_s": wall_s,
        "pieces": pieces,
        "token_times": stats.token_times,
        "server": stats.server_timings,
    }


def parity(llm):
    results = []
    for row in build_heldout_eval_rows()[:2]:
        prompt, _ = row.render_inkling()
        tokens = llm.tokenize(prompt)
        probabilities = []
        for scale in (0, 1, 0, 1):
            body = {
                "prompt": tokens,
                "id_slot": llm.slot,
                "n_predict": 1,
                "n_probs": 20,
                "cache_prompt": False,
                "temperature": 0,
                "lora": [{"id": 0, "scale": scale}],
            }
            response = llm.client.post(f"{llm.url}/completion", json=body)
            response.raise_for_status()
            top = response.json()["completion_probabilities"][0]["top_logprobs"]
            probabilities.append({p["token"]: p["logprob"] for p in top})
        off, on, off_again, on_again = probabilities
        delta = max(abs(on[key] - off[key]) for key in set(on) & set(off))
        stable = off == off_again and on == on_again
        if not stable or delta < 1e-4:
            raise RuntimeError(f"Adapter parity failure for {row.example_id}: stable={stable}, delta={delta}")
        results.append(
            {
                "id": row.example_id,
                "prompt_ids": tokens,
                "max_logprob_delta": delta,
                "repeat_exact": stable,
                "off": off,
                "on": on,
            }
        )
    return results


def benchmark_command(args, *, append_prefill=False):
    if args.staged_reference:
        if args.profile != "reference" or args.reference_cpu_layers != 20 or args.server_bin or args.base_gguf:
            raise ValueError("--staged-reference requires --profile reference with the original server, Q4 and layout")
        if not LIBRARY.is_file():
            raise FileNotFoundError("First run scripts/build_decode_reference.py to build the CPU reference library")
    command = [*server_command(args, append_prefill=append_prefill), "--lora-init-without-apply", "-lv", "4"]
    if args.staged_reference:
        return ["env", f"DYLD_LIBRARY_PATH={LIBRARY.parent}", *command]
    return command


def run_benchmark(args, *, scheduling=()):
    output = args.out
    report = json.loads(args.report.read_text()) if args.rounds else {}
    cases = list(live_cases(report)) if args.rounds else []
    controls = [] if args.controls is None else [PilotExample(**x) for x in json.loads(args.controls.read_text())]
    append = args.cache == "append"
    command = benchmark_command(args, append_prefill=append)
    output.mkdir(parents=True, exist_ok=False)
    summary = {
        "command": command,
        "report": str(args.report) if args.rounds else None,
        "controls": str(args.controls) if args.controls else None,
        "engine_prompt": args.engine_prompt,
        "temperature": 0,
        "rounds": args.rounds,
        "cache": args.cache,
        "max_tokens": args.max_tokens,
        "lora_scale": args.lora_scale,
    }
    (output / "settings.json").write_text(json.dumps(summary, indent=2) + "\n")
    measurements = []
    with guarded_server(command, output, args.port) as (url, startup), (output / "rows.jsonl").open("w") as trace:
        if args.staged_reference and "Staging CPU tensor 40 " not in (output / "server.log").read_text():
            raise RuntimeError("The staged CPU library did not load all original NVFP4 tensors")
        summary["startup_s"] = startup
        llm = Inkling(url, temperature=summary["temperature"], max_tokens=args.max_tokens, append_prefill=append)
        llm.set_lora([{"id": 0, "scale": args.lora_scale}])
        if args.rounds and args.cache in {"prime", "partial", "unquoted"}:
            started = monotonic()
            summary["prefix_tokens"] = llm.prime(SYSTEM)
            summary["prime_s"] = monotonic() - started

        def record(identifier, prompt, **fields):
            if args.cache in {"checkpoint", "append"}:
                started = monotonic()
                fields["prefix_tokens"] = llm.prime_prefix(committed_prefix(prompt))
                fields["prime_s"] = monotonic() - started
            entry = {
                "id": identifier,
                "prompt_sha256": sha256(prompt.encode()).hexdigest(),
                **fields,
                **stream_record(llm, prompt, args.cache != "off"),
            }
            trace.write(json.dumps(entry) + "\n")
            trace.flush()
            print(identifier, round(entry["total_s"], 3), entry["server"], flush=True)
            return entry

        for iteration in range(args.rounds):
            for case in cases:
                prefill = {}
                if args.cache in {"partial", "unquoted"}:
                    started = monotonic()
                    if args.cache == "partial":
                        count = llm.prime(SYSTEM, partial_user=case["transcript"])
                    else:
                        count = llm.prime_prefix(
                            render_header(SYSTEM) + USER + TEXT + stable_prefix(case["transcript"])
                        )
                    prefill = {"partial_tokens": count, "partial_s": monotonic() - started}
                row = record(case["id"], case["prompt"], suite="live", iteration=iteration, **prefill)
                measurements.append(
                    {
                        "id": case["id"],
                        "iteration": iteration,
                        "same_as_saved": row["text"].strip() == case["expected"],
                        "previous_s": case["previous_s"],
                        **{key: row[key] for key in ("first_token_s", "first_phrase_s", "total_s")},
                    }
                )
            if args.engine_prompt:
                row = record("duplex_engine", engine_prompt(report), suite="engine", iteration=iteration)
                summary.setdefault("engine", []).append(
                    {key: row[key] for key in ("first_token_s", "first_phrase_s", "total_s")}
                )

        if args.parity:
            summary["parity"] = parity(llm)

        for identifier, prompt in scheduling:
            record(identifier, prompt, suite="scheduling")

        active_system = None
        for sample in sorted(controls, key=lambda c: (c.system, c.group_id)):
            if args.cache == "prime" and sample.system != active_system:
                started = monotonic()
                count = llm.prime_prefix(render_header(sample.system))
                summary.setdefault("control_primes", []).append({"tokens": count, "seconds": monotonic() - started})
                active_system = sample.system
            prompt, _ = sample.render_inkling()
            record(sample.example_id, prompt, suite="control", condition=sample.condition)
        llm.client.close()
    summary["live"] = measurements
    if measurements:
        for key in ("first_token_s", "first_phrase_s", "total_s", "previous_s"):
            summary[f"median_{key}"] = median(r[key] for r in measurements)
        summary["same_as_saved"] = sum(r["same_as_saved"] for r in measurements)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Saved", output / "summary.json", flush=True)


def argument_parser():
    parser = argparse.ArgumentParser(description="Replay saved live prompts against a single local Inkling slot.")
    add_server_options(parser)
    parser.set_defaults(port=18827)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=LIVE)
    parser.add_argument(
        "--engine-prompt",
        action="store_true",
        help="Replay the separate engine endpoint transcript after each round. Measures text release only.",
    )
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=56)
    parser.add_argument(
        "--cache",
        choices=("off", "slot", "prime", "unquoted", "partial", "checkpoint", "append"),
        default="prime",
        help="Checkpoint and append prime committed history before every reply. Only checkpoint adds the four filler tokens.",
    )
    parser.add_argument("--controls", type=Path, help="Held-out prompts from decode_controls.py prepare.")
    parser.add_argument("--lora-scale", type=float, choices=(0.0, 1.0), default=1.0)
    parser.add_argument("--parity", action="store_true")
    parser.add_argument(
        "--staged-reference",
        action="store_true",
        help="Stage selected CPU experts for the old Q4 reference using the separate build_decode_reference.py library.",
    )
    return parser


def main():
    parser = argument_parser()
    args = parser.parse_args()
    if args.max_tokens <= 0:
        parser.error("--max-tokens must be positive")
    if args.rounds < 0 or (not args.rounds and not args.controls and not args.parity):
        parser.error("Provide a positive --rounds, --controls or --parity")
    run_benchmark(args)


if __name__ == "__main__":
    main()
