import argparse
import json
import os
import resource
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts import v6_audio_report as report
from scripts import v6_prosem as ps
from scripts import v6_reply_corpus as corpus

ROOT = corpus.ROOT / "playback"
ARMS = report.SPEC["projection"]["playback"]
DESIGN = report.SPEC["cohort"]
LOCK = ps.RESULTS / "audio_call_predictions.json"
RESULT = ps.RESULTS / "audio_call_dev.json"
SKIP = ("turns.json", "turns.wav", "model.json")
PROGRAMS = (
    "scripts/v6_audio_playback.py",
    "scripts/v6_audio_report.py",
    "scripts/v6_audio_call.py",
    "scripts/v6_call.py",
    "scripts/v6_reply.py",
    "scripts/v6_live.py",
    "scripts/decode_live_asr_gamma/pipeline.py",
    "src/inkling_duplex/endpoint_audio.py",
    "src/inkling_duplex/live.py",
    "src/inkling_duplex/streaming_asr.py",
    "src/inkling_duplex/shared_ticks.py",
    "src/inkling_duplex/apple_generation.py",
    "src/inkling_duplex/timed_bridge.py",
    "src/adaptive_s2s/affect_runtime.py",
    "src/adaptive_s2s/affect_onnx.py",
)


def schedule(clips):
    actors = sorted({x["speaker"] for x in clips}, key=ps.sha)
    if len(clips) != DESIGN["clips"] or len(actors) != DESIGN["speakers"]:
        raise ValueError("Expected complete development roster")
    for group, order in enumerate(report.SPEC["projection"]["blocks"]):
        ids = [
            i
            for i, x in enumerate(clips)
            if int(actors.index(x["speaker"]) >= len(actors) // 2) == group
        ]
        if not ids or sorted(order) != sorted(ARMS):
            raise ValueError("Incomplete group")
        for name in order:
            yield name, ids


def reserve(folder, identity):
    folder.mkdir(parents=True, exist_ok=False)
    ps.write_json(folder / "attempt.json", identity)


def inspect_attempt(folder, identity):
    if not folder.exists():
        return "unseen"
    if json.loads((folder / "attempt.json").read_bytes()) != identity:
        raise ValueError("Changed playback attempt")
    path = folder / "completed.json"
    if not path.exists():
        return "interrupted"
    files = json.loads(path.read_bytes())["files"]
    if files != {name: ps.digest(folder / name) for name in SKIP}:
        raise ValueError("Missing or changed playback output")
    return "complete"


def inputs():
    from scripts import v6_call as host
    from scripts import v6_reply as reply
    from scripts import v6_reply_data as data

    runtime = host.RUNTIME.relative_to(host.host.ROOT)
    config = ps.checked(runtime, ps.committed(runtime))
    stamp = corpus.read("inputs")
    if stamp["dependencies"] != data.dependencies():
        raise ValueError("English input code changed")
    paths = (
        *map(Path, PROGRAMS),
        runtime,
        report.PLAN,
        corpus.receipt("mechanism_predictions"),
        corpus.receipt("inputs"),
    )
    pins = {str(p): ps.committed(p) for p in paths}
    with corpus.SOURCE.open(encoding="utf-8") as stream:
        records = (json.loads(line) for line in stream)
        panel = corpus.form_panel([r for r in records if r.get("pair_id") and r["split"] == "val"])
    rows = panel["clips"]
    hashes = [report.fingerprint(data.load_clip(Path(row["audio_path"]))) for row in rows]
    original = stamp["inputs"]["val"]
    if (
        original["order"] != corpus.fingerprint(panel)
        or original["pcm_order"] != corpus.fingerprint(hashes)
        or any(r["system_prompt"] != reply.SYSTEM for r in rows)
        or any(len(r["history"]) != 1 or r["history"][0]["role"] != "assistant" for r in rows)
    ):
        raise ValueError("Changed recordings, order or context")
    pins["full_waveforms"] = corpus.fingerprint(
        [ps.digest(Path(row["audio_path"])) for row in rows]
    )
    return rows, config, pins


def attempts(clips, pins):
    key = corpus.fingerprint(pins)
    for block, (arm, indices) in enumerate(schedule(clips)):
        for index in indices:
            path = ROOT / f"block{block}" / str(index)
            identity = {"source": key, "block": block, "arm": arm, "index": index}
            yield path, identity


def capture(log, wave, prompt, slots, ids):
    log.append(
        {
            "n": len(wave),
            "samples": report.fingerprint(wave),
            "prompt": report.fingerprint(prompt.detach().cpu().numpy()),
            "slots": None if slots is None else report.fingerprint(slots.detach().cpu().numpy()),
            "tokens": report.fingerprint(np.asarray(ids, dtype="<i8")),
        }
    )


def arguments(arm):
    return SimpleNamespace(
        asr="stream",
        mic=False,
        arm="paired",
        backend="mlx",
        share_ticks=arm == "stream_int8",
        control=arm if arm in ("zero", "text") else "audio",
    )


def play_block(index, limit):
    import torch
    from guard_spoken_reasoning import environment, preflight

    from inkling_duplex.shared_ticks import SharedTicks
    from scripts import v6_audio_call as call

    if LOCK.exists():
        raise ValueError("Playback already sealed")
    preflight()
    os.environ.update(environment())
    torch.set_num_threads(1)
    clips, record, pins = inputs()
    pending = []
    for folder, item in attempts(clips, pins):
        if item["block"] > index:
            if folder.exists():
                raise ValueError("Later block already started")
            continue
        status = inspect_attempt(folder, item)
        if item["block"] < index and status == "unseen":
            raise ValueError("Prior block missing")
        if item["block"] == index and status == "unseen":
            pending.append((folder, item))
    if not pending:
        print("No remaining requests for block", index)
        return
    arm = pending[0][1]["arm"]
    args = arguments(arm)
    with call.calls.speech_environment():
        call.verify_assets(args, record)
    shared = (
        SharedTicks(reuse=arm == "stream_int8") if arm in ("stream_int8", "replay_int8") else None
    )
    log = []
    with (
        call.serving(
            args.arm, args.control, args.backend, shared=shared, capture=lambda *x: capture(log, *x)
        ) as agent,
        call.calls.speech_environment(),
    ):
        for position, (folder, item) in enumerate(pending[:limit]):
            row = clips[item["index"]]
            log.clear()
            agent.measurements.clear()
            agent.initial = call.reply.plain(row["history"][0]["text"])
            args.file = Path(row["audio_path"])
            reserve(folder, item)
            started = time.perf_counter()
            call.run_call(args, record, agent, folder / "turns.json", shared)
            ps.write_json(folder / "model.json", {"requests": agent.measurements, "trace": log})
            stamp = {
                "files": {k: ps.digest(folder / k) for k in SKIP},
                "wall_seconds": time.perf_counter() - started,
                "rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576,
                "first_in_process": position == 0,
            }
            ps.write_json(folder / "completed.json", stamp)
            print(
                index,
                arm,
                item["index"],
                round(stamp["wall_seconds"], 2),
                round(stamp["rss_mib"], 2),
                flush=True,
            )


def inventory(rows, pins):
    files = []
    for folder, item in attempts(rows, pins):
        status = inspect_attempt(folder, item)
        if status == "unseen":
            raise ValueError("Unfinished playback")
        files.append(
            item
            | {
                "status": status,
                "attempt": ps.digest(folder / "attempt.json"),
                "result": ps.digest(folder / "completed.json") if status == "complete" else None,
            }
        )
    return {
        "source": pins,
        "attempts": len(files),
        "complete": sum(s["status"] == "complete" for s in files),
        "fingerprint": corpus.fingerprint(files),
    }


def score(clips, pins):
    import soundfile as sf

    lock = ps.checked(LOCK, ps.committed(LOCK))
    if inventory(clips, pins) != lock:
        raise ValueError("Playback changed after the capture was closed")
    rows = {arm: [None] * len(clips) for arm in ARMS}
    for folder, item in attempts(clips, pins):
        index = item["index"]
        name = item["arm"]
        if inspect_attempt(folder, item) == "interrupted":
            measured = report.failed("interrupted")
        else:
            stamp = json.loads((folder / "completed.json").read_bytes())
            payload = json.loads((folder / "model.json").read_bytes())
            summary = json.loads((folder / "turns.json").read_bytes())
            player, rate = sf.read(folder / "turns.wav", dtype="float32")
            wave, source_rate = sf.read(clips[index]["audio_path"], dtype="float32")
            if rate != report.RATE or source_rate != report.FIXED["rate"]:
                raise ValueError("Invalid audio sample rates")
            if any(
                r.get("control", arguments(name).control) != arguments(name).control
                for r in payload["requests"]
            ):
                raise ValueError("Control changed")
            measured = report.measure(summary, payload["requests"], payload["trace"], wave, player)
            measured.update(
                wall=stamp["wall_seconds"], rss_mib=stamp["rss_mib"], cold=stamp["first_in_process"]
            )
        if rows[name][index] is not None:
            raise ValueError("Duplicate replay")
        rows[name][index] = measured
    summary = report.contrasts(rows, [c["speaker"] for c in clips])
    ps.write_json(ROOT / "measurements.json", rows)
    result = summary | {
        "sealed": ps.committed(LOCK),
        "measurements": ps.digest(ROOT / "measurements.json"),
    }
    ps.write_json(RESULT, result)
    print(
        json.dumps(
            {
                "checks": result["checks"],
                "effect": summary["contrasts"]["stream_int8-endpoint_float"],
            }
        )
    )


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["validate", "freeze", "score", "run"])
    parser.add_argument("--block", type=int, choices=range(10))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    if args.action == "run":
        if args.block is None or (args.limit is not None and args.limit < 1):
            parser.error("run requires a block and an optional positive limit")
        play_block(args.block, args.limit)
        return
    if args.block is not None or args.limit is not None:
        parser.error("Use --block and --limit only for run")
    clips, _, pins = inputs()
    if args.action == "validate":
        print(len(clips), corpus.fingerprint(pins), [len(ids) for _, ids in schedule(clips)])
    elif args.action == "freeze":
        record = inventory(clips, pins)
        ps.write_json(LOCK, record)
        print(record["complete"], record["attempts"], record["fingerprint"])
    else:
        score(clips, pins)


if __name__ == "__main__":
    main()
