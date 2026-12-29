from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path

from scripts import v6_native_code_live as native
from scripts import v6_reply_stream as stream
from scripts import v6_reply_stream_smoke as smoke
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

PAD = stream.reply.PLAN["frozen"]["audio_start_pad_end"][1]
CALL = Path("scripts/v6_reply_stream_call.py")
RECEIPT = smoke.BASE / "listener_reply_call.json"
CONTEXT = smoke.BASE / "context_reply_call.json"
HASHES = ("slots", "prompt", "answer")
COUNTS = ("n", "prefix", "outputs")
TIMES = ("first_token_seconds", "forward_seconds", "encoder_seconds", "total_seconds")


def capture_blob():
    stream.ps.committed(CALL)
    return subprocess.check_output(["git", "rev-parse", f"HEAD:{CALL}"], text=True).strip()


def checksums(slots, ids, tokens, *, encoder="listener"):
    import torch

    from inkling_duplex.timed_bridge import validate_mask

    if encoder in native.NATIVE:
        from inkling_duplex.affect_tokens import SLOTS, native_span

        native_span(ids)
        if (
            slots.shape != (1, SLOTS, native.Span.embedding)
            or not torch.isfinite(slots).all()
            or torch.any(slots.abs().amax(-1) == 0)
        ):
            raise ValueError("Invalid delivery vectors")
    elif (
        slots.ndim != 3
        or slots.shape[2] != {"listener": 12, "context": 1284, "direction": 329}.get(encoder)
        or not validate_mask(slots).all()
    ):
        raise ValueError("Invalid timed features")
    if (
        slots.dtype != torch.float32
        or slots.ndim != 3
        or slots.shape[0] != 1
        or ids.dtype != torch.long
        or ids.ndim != 2
        or ids.shape[0] != 1
        or torch.any(ids < 0)
        or (ids == PAD).sum().item() != slots.shape[1]
        or not tokens
        or any(type(t) is not int or t < 0 for t in tokens)
    ):
        raise ValueError("Invalid acoustic slots or token sequence")

    def fingerprint(tensor):
        return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

    return {
        "slots": fingerprint(slots),
        "prompt": fingerprint(ids),
        "answer": fingerprint(torch.tensor(tokens, dtype=torch.long)),
        "n": slots.shape[1],
        "prefix": ids.shape[1],
        "outputs": len(tokens),
    }


def validate(report):
    entries = report["slot_proof"]
    if len(report["requests"]) != 3 or len(entries) != 3:
        raise ValueError("Expected three complete recorded requests")
    for row, entry in zip(report["requests"], entries, strict=True):
        if (
            set(entry) != {*HASHES, *COUNTS}
            or any(
                not isinstance(entry[k], str) or not re.fullmatch("[0-9a-f]{64}", entry[k])
                for k in HASHES
            )
            or any(type(entry[k]) is not int or entry[k] <= 0 for k in COUNTS)
            or entry["n"] != row["audio_tokens"]
            or entry["prefix"] != row["prompt_tokens"]
            or entry["outputs"] != row["generated_count"]
            or entry["prefix"] <= entry["n"]
            or not all(math.isfinite(row[k]) and row[k] >= 0 for k in TIMES)
            or not 0 < row["first_token_seconds"] <= row["forward_seconds"] <= row["total_seconds"]
            or row["encoder_seconds"] + row["forward_seconds"] > row["total_seconds"] + 1e-6
        ):
            raise ValueError("Inconsistent listener call proof")
    return entries


def compare(live, replay):
    entries = validate(live)
    if entries != validate(replay):
        raise ValueError("Features, prompt or generated tokens changed between paths")
    return {
        "equal_slot_sequences": len(entries),
        "total_slots": sum(x["n"] for x in entries),
        "equal_prompt_tokens": sum(x["prefix"] for x in entries),
        "equal_generated_tokens": sum(x["outputs"] for x in entries),
        "checksums": entries,
        "timings": {
            name: [{k: r[k] for k in TIMES} for r in report["requests"]]
            for name, report in (("stream", live), ("replay", replay))
        },
    }


def check(encoder="listener"):
    if encoder in native.NATIVE:
        from scripts import run_v6_native_code as job
        from scripts import v6_native_code_live as listener

        reader, _ = native.frontend(encoder)
        package = [
            Path("scripts/v6_native_code_live.py"),
            Path("scripts/v6_native_code_map.py"),
            Path("src/inkling_duplex/affect_tokens.py"),
            Path("scripts/" + reader.__name__.split(".")[-1] + ".py"),
            job.data.DESIGN,
            reader.pool.FIT,
        ]
    elif encoder == "direction":
        from scripts import v6_direction_live as listener

        job = listener.job
        package = [
            Path("scripts/v6_direction_live.py"),
            Path("src/inkling_duplex/speech_direction.py"),
            Path("scripts/v6_direction_data.py"),
            Path("scripts/v6_gated_stream.py"),
            Path("src/adaptive_s2s/gated_stream.py"),
            job.base.receipt("small", "predictions"),
            listener.reader.pool.FIT,
            job.slots.DESIGN,
        ]
    elif encoder == "context":
        from scripts import v6_context_reply_live as listener

        listener.job.checkpoint()
        package = [
            Path("scripts/v6_context_reply_live.py"),
            Path("src/inkling_duplex/context_bridge.py"),
            Path("scripts/v6_context_reply_data.py"),
            listener.job.base.receipt("small", "predictions"),
        ]
    elif encoder == "listener":
        from scripts import v6_listener_reply_live as listener

        package = [
            Path("scripts/v6_listener_reply_live.py"),
            Path("src/inkling_duplex/listener_slots.py"),
        ]
    else:
        raise ValueError("Unknown recorded call encoder")

    if encoder in native.NATIVE:
        design, inputs = job.data.DESIGN, job.data.INPUTS
    elif encoder == "direction":
        design, inputs = job.slots.DESIGN, job.slots.INPUTS
    else:
        job = listener.job
        design, inputs = listener.slots.DESIGN, listener.slots.LOCK
    source = committed(job.PREDICTIONS)
    settings = (source, stream.ps.committed(design), stream.ps.committed(inputs))
    if encoder == "direction":
        listener.load(stream.verified(), False)
        checkpoint = listener.check(*settings)
    else:
        checkpoint = listener.check(job.folder(source["job"]) / (listener.ARM + ".pt"), *settings)
    blob = capture_blob()
    calls = {}
    observed = []
    scenario = smoke.audio.assemble(False)
    for mode in ("live", "replayed"):
        directory = smoke.CALLS / f"mr_{encoder}_{mode}"
        info = json.loads((directory / "model.json").read_bytes())
        if info["capture_blob"] != blob or info["source_audio_sha"] != scenario["sha"]:
            raise ValueError("Recorded listener input or generator changed")
        calls[mode] = smoke.capture(encoder, checkpoint, mode) | {"capture_blob": blob}
        observed.append(info)
    return {
        "scope": "recorded_three_turn_wiring_only",
        "model": checkpoint,
        "job": source["job"],
        "sources": {
            str(p): stream.ps.committed(p)
            for p in (
                CALL,
                *package,
                Path("scripts/v6_reply_stream_smoke.py"),
                Path("scripts/v6_listener_reply_proof.py"),
                job.PREDICTIONS,
                inputs,
            )
        },
        "input": scenario,
        "compared": smoke.parity(calls["live"], calls["replayed"]),
        **compare(*observed),
        **calls,
    }


def main(verify, encoder="listener"):
    receipt = CONTEXT if encoder == "context" else RECEIPT
    if encoder in (*native.NATIVE, "direction"):
        receipt = smoke.BASE / f"{encoder.replace('-', '_')}_reply_call.json"
    result = check(encoder)
    if verify:
        if committed(receipt) != result:
            raise ValueError("Recorded call proof changed")
    else:
        write_once(receipt, result)
    print(
        digest(receipt), result["compared"], result["total_slots"], result["equal_generated_tokens"]
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", action="store_true")
    cli.add_argument(
        "--encoder",
        choices=("context", "listener", "direction", *native.NATIVE),
        default="listener",
    )
    options = cli.parse_args()
    main(options.verify, options.encoder)
