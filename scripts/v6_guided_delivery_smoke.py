import argparse
import json
from pathlib import Path

from scripts import v6_delivery_pool_smoke as pool
from scripts import v6_delivery_smoke as prior
from scripts import v6_prosem as ps

ROOT = Path("out/encoder_v6/delivery/guidance/smoke")


def match(stream, replay):
    mode = stream["decoder"]
    slots = stream["tone_slots"]
    if (
        mode not in ("direct", "steered")
        or mode != replay["decoder"]
        or type(slots) is not int
        or slots not in (0, 8)
        or (mode == "direct" and slots == 0)
        or type(replay["tone_slots"]) is not int
        or slots != replay["tone_slots"]
    ):
        raise ValueError("Inconsistent learned slot path")
    return pool.pair(stream, replay)


def evidence(tone, kind, previous, mode):
    source = "stream" if kind == "live" else "replay"
    path = ROOT / f"{mode}_{tone}_{kind}"
    req = (path / "model.json").read_bytes()
    session = json.loads((path / "turns.json").read_bytes())
    report = json.loads(req)
    (row,) = report["requests"]
    (asr,) = session["streaming_turns"]
    user, assistant = session["history"]
    (event,) = session["events"]
    (seconds,) = session["endpoint_to_audio_s"]
    (last,) = session["last_voice_to_audio_s"]
    clip = Path(f"data/delivery/audio/1043_TSI_{tone}_XX.wav")
    data = prior.audio(path / "turns.wav")
    if not (
        ps.digest(clip) == previous["input_sha"]
        and report["current_turn_only"] is True
        and report["asr"] == "stream"
        and report["latency"] == session["latency"]
        and report["latency"]["streaming_asr"] == {"ok": 1}
        and row["tick_source"] == source
        and row["arm"] == pool.READOUT
        and row["bridge_sha"] == previous["bridge"]
        and row["backend"] == "mlx"
        and row["control"] == report["decoder"] == mode
        and row["status"] == "spoken_candidate"
        and row["limited"] is False
        and row["generated_count"] > 0
        and 0 < row["first_token_seconds"] <= row["total_seconds"]
        and 0 < row["forward_seconds"] <= row["total_seconds"]
        and row["input_samples"] == asr["received"] == asr["consumed"] == previous["received"] > 0
        and row["input_samples"] % 1280 == row["ignored_tail_samples"]
        and asr["status"] == "ok"
        and event["type"] == "endpoint"
        and user["role"] == "user"
        and assistant["role"] == "assistant"
        and assistant["text"].strip()
        and not user["cue_suffix"]
        and not assistant["cue_suffix"]
        and previous["heard"] == event["heard"] == user["text"]
        and 0 < seconds <= last
        and abs(data["leading"] / 24000 - event["t"] - seconds) <= 0.032
    ):
        raise ValueError("Unexpected spoken call or changed input")
    command = f".venv/bin/python -B -u -m scripts.v6_guided_delivery_call --file {clip} --out {path} --encoder {pool.ARM}"
    if kind == "replay":
        command += " --replay"
    if mode == "direct":
        command += " --direct"
    return data | {
        "command": command,
        "decoder": mode,
        "tone_slots": row["audio_tokens"],
        "origin": source,
        "heard": user["text"],
        "reply": assistant["text"],
        "readout": previous["readout"],
        "bridge": row["bridge_sha"],
        "generated": row["generated_count"],
        "received": asr["received"],
        "start_sample": asr["start_sample"],
        "ignored": row["ignored_tail_samples"],
        "encoder_s": row["encoder_seconds"],
        "model_s": row["total_seconds"],
        "token_s": row["first_token_seconds"],
        "endpoint_s": seconds,
        "last_voice_s": last,
        "input_sha": ps.digest(clip),
        "inputs": {
            name: ps.digest(path / name) for name in ("model.json", "turns.json", "turns.wav")
        },
    }


def audit(mode):
    old = ps.checked(pool.RECORD, ps.committed(pool.RECORD))
    for path, digest in old["provenance"].items():
        if ps.committed(Path(path)) != digest:
            raise ValueError("Inconsistent pooled configuration")
    paths = [
        pool.RECORD,
        Path("scripts/v6_guided_delivery_smoke.py"),
        Path("scripts/v6_guided_delivery_call.py"),
        ps.RESULTS / "delivery_guidance_dev.json",
        ps.RESULTS / "delivery_guidance_plan.json",
    ]
    cases = {
        tone: match(
            evidence(tone, "live", pair["stream"], mode),
            evidence(tone, "replay", pair["replay"], mode),
        )
        for tone, pair in old["cases"].items()
    }
    if set(cases) != set(prior.CASES):
        raise ValueError("Missing spoken examples")
    output = {
        "cases": cases,
        "decoder": mode,
        "encoder": pool.ARM,
        "pins": {str(p): ps.committed(p) for p in paths},
        "distinct_replies": len({p["stream"]["reply"] for p in cases.values()}),
        **{k: old[k] for k in ("backend", "output_rate", "pcm_compare", "demonstration")},
    }
    ps.write_json(ps.RESULTS / ("delivery_" + mode + "_smoke.json"), output)
    print("matches", len(cases), "distinct", output["distinct_replies"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("direct", "steered"))
    audit(parser.parse_args().mode)
