import argparse
import json
from hashlib import sha256
from pathlib import Path

from benchmark_decode import LIVE, committed_prefix, guarded_server, stream_record
from benchmark_decode_prefill import MODES, replay_cases
from inkling_decode import add_server_options, server_command
from profile_decode_prefill import matching_pass, prompt_passes

from inkling_duplex.llm import Inkling


def original_texts(folder):
    result = {}
    for mode in MODES:
        for path in sorted(folder.glob(f"*-{mode}/rows.jsonl")):
            for r in map(json.loads, path.read_text().splitlines()):
                key = r["suite"], r["id"], r["prompt_sha256"]
                result.setdefault(key, {}).setdefault(mode, []).append(r["text"])
    for key, modes in result.items():
        if set(modes) != set(MODES) or any(len(texts) != 2 or len(set(texts)) != 1 for texts in modes.values()):
            raise ValueError(f"Expected two identical greedy replays per mode for {key}")
    return {key: {mode: texts[0] for mode, texts in modes.items()} for key, modes in result.items()}


def manual_split(llm, tokens, prefix):
    body = {
        "id_slot": llm.slot,
        "prompt": tokens[:-4],
        "n_predict": 1,
        "temperature": 0,
        "cache_prompt": True,
        "lora": llm.lora,
    }
    response = llm.client.post(f"{llm.url}/completion", json=body)
    response.raise_for_status()
    stats = response.json()["timings"]
    if stats["cache_n"] != prefix or stats["prompt_n"] + prefix != len(tokens) - 4:
        raise ValueError("The manual split lost the committed prefix")
    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Isolate the final four-token split with rolling checkpoints disabled."
    )
    add_server_options(parser)
    parser.set_defaults(port=18827)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--plans", type=Path, required=True)
    args = parser.parse_args()
    originals = original_texts(args.source)
    cases = list(replay_cases(json.loads(LIVE.read_text()), map(json.loads, args.plans.read_text().splitlines())))
    command = [*server_command(args, append_prefill=True), "--lora-init-without-apply", "-lv", "4"]
    if command != json.loads((args.source / "0-append/settings.json").read_text())["command"]:
        raise ValueError("Probe must use the original append server settings")
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    with guarded_server(command, args.out, args.port) as (url, startup), (args.out / "rows.jsonl").open("x") as out:
        llm = Inkling(url, max_tokens=56, temperature=0, append_prefill=True)
        with llm.client:
            llm.set_lora([{"id": 0, "scale": 1.0}])
            for i, (suite, identifier, prompt, _) in enumerate(cases):
                digest = sha256(prompt.encode()).hexdigest()
                previous = originals[suite, identifier, digest]
                prefix = committed_prefix(prompt)
                tokens, head = llm.tokenize(prompt), llm.tokenize(prefix)
                if tokens[: len(head)] != head or len(tokens) <= len(head) + 4:
                    raise ValueError(f"Prompt is not an exact extension for {identifier}")
                for split in (False, True) if i % 2 == 0 else (True, False):
                    count = llm.prime_prefix(prefix)
                    intermediate = manual_split(llm, tokens, count) if split else None
                    reply = stream_record(llm, prompt, True)
                    stats = reply["server"]
                    expected = len(tokens) - 4 if split else count
                    if stats["cache_n"] != expected or stats["prompt_n"] + expected != len(tokens):
                        raise ValueError(f"Wrong token boundary for {identifier}")
                    row = {
                        "id": identifier,
                        "suite": suite,
                        "prompt_sha256": digest,
                        "token_ids_sha256": sha256(json.dumps(tokens).encode()).hexdigest(),
                        "split": split,
                        "intermediate": intermediate,
                        "expected_divergence": previous["checkpoint"] != previous["append"],
                        "matches": {mode: reply["text"] == text for mode, text in previous.items()},
                        **reply,
                    }
                    rows.append(row)
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                    print(identifier, split, row["matches"], flush=True)
    with (args.out / "server.log").open() as log:
        tasks = prompt_passes(log)
        for row in rows:
            if matching_pass(row, tasks)["passes"] != 1:
                raise ValueError("Unexpected automatic split")
    summary = {"command": command, "startup_s": startup, "rows": len(rows)}
    for split in (False, True):
        group = [r for r in rows if r["split"] == split]
        summary["split" if split else "unsplit"] = {mode: sum(r["matches"][mode] for r in group) for mode in MODES}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
