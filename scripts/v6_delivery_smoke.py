import array
import hashlib
import json
import math
import wave
from pathlib import Path

from scripts import v6_prosem as ps

CASES = ("HAP", "SAD", "NEU")
ROOT = Path("out/encoder_v6/delivery/smoke")
RECORD = ps.RESULTS / "delivery_smoke.json"
FILES = (
    "scripts/v6_delivery_smoke.py",
    "scripts/v6_audio_call.py",
    "scripts/v6_delivery_call.py",
    "scripts/v6_delivery_turn.py",
    "src/inkling_duplex/live.py",
    "src/inkling_duplex/turn_encoder.py",
    "experiments/encoder_v6/delivery_tables.json",
    "experiments/encoder_v6/delivery_probes.json",
)


def audio(path):
    with wave.open(str(path)) as f:
        if (f.getnchannels(), f.getframerate(), f.getsampwidth()) != (1, 24000, 2):
            raise ValueError("Unexpected playback format")
        x = array.array("h", f.readframes(f.getnframes()))
        if len(x) != f.getnframes() or not any(x):
            raise ValueError("Silent or incomplete output")
    i = next(i for i, v in enumerate(x) if v)
    j = next(j for j, v in enumerate(reversed(x)) if v)
    data = x[i : len(x) - j]
    return {
        "active_sha": hashlib.sha256(data).hexdigest(),
        "leading": i,
        "trailing": j,
        "samples": len(data),
        "peak": max(map(abs, data)),
    }


def parity(left, right):
    for field in (
        "input_sha",
        "samples",
        "ignored",
        "heard",
        "reply",
        "generated",
        "active_sha",
        "bridge",
    ):
        if left[field] != right[field]:
            raise ValueError(f"Changed {field} between replay and stream")


def evidence(tone, kind):
    clip = Path(f"data/delivery/audio/1043_TSI_{tone}_XX.wav")
    folder = ROOT / f"hard_{tone}_{kind}"
    files = {key: folder / key for key in ("turns.json", "model.json", "turns.wav")}
    source = "stream" if kind == "live" else "replay"
    session = json.loads(files["turns.json"].read_bytes())
    report = json.loads(files["model.json"].read_bytes())
    (row,) = report["requests"]
    (stream,) = session["streaming_turns"]
    human, bot = session["history"]
    (event,) = session["events"]
    (onset,) = session["endpoint_to_audio_s"]
    (last,) = session["last_voice_to_audio_s"]
    if not (
        report["asr"] == "stream"
        and report["current_turn_only"] is True
        and report["latency"] == session["latency"]
        and report["latency"]["streaming_asr"] == {"ok": 1}
        and stream["status"] == "ok"
        and stream["received"] == stream["consumed"] == row["input_samples"] > 0
        and row["input_samples"] % 1280 == row["ignored_tail_samples"]
        and row["status"] == "spoken_candidate"
        and row["arm"] == "wide.all.32677"
        and row["backend"] == "mlx"
        and row["control"] == "hard"
        and row["audio_tokens"] == 8
        and row["tick_source"] == source
        and row["limited"] is False
        and row["generated_count"] > 0
        and human["role"] == "user"
        and event["type"] == "endpoint"
        and event["heard"] == human["text"] == "The surface is slick."
        and not human["cue_suffix"]
        and not bot["cue_suffix"]
        and bot["role"] == "assistant"
        and bot["text"].strip()
        and 0 < onset <= last
        and math.isclose(onset, report["latency"]["endpoint_to_audio"]["p50_s"], abs_tol=0.001)
    ):
        raise ValueError("Unexpected voice session")
    data = audio(files["turns.wav"])
    if abs(data["leading"] / 24000 - event["t"] - onset) > 0.032:
        raise ValueError("Audio missing at logged onset")
    cmd = f".venv/bin/python -B -u -m scripts.v6_delivery_call --file {clip} --out {folder} --mode hard --encoder wide.all.32677"
    return data | {
        "input_sha": ps.digest(clip),
        "inputs": {key: ps.digest(file) for key, file in files.items()},
        "command": cmd + (" --replay" if kind == "replay" else ""),
        "start_sample": stream["start_sample"],
        "received": stream["received"],
        "ignored": row["ignored_tail_samples"],
        "heard": human["text"],
        "reply": bot["text"],
        "generated": row["generated_count"],
        "bridge": row["bridge_sha"],
        "encoder_s": row["encoder_seconds"],
        "token_s": row["first_token_seconds"],
        "model_s": row["total_seconds"],
        "endpoint_s": onset,
        "last_voice_s": last,
    }


def audit():
    pairs = {}
    for tone in CASES:
        a = evidence(tone, "live")
        b = evidence(tone, "replay")
        parity(a, b)
        pairs[tone] = {"stream": a, "replay": b}
    if (
        len({p["stream"]["input_sha"] for p in pairs.values()}) != len(pairs)
        or len({p["stream"]["bridge"] for p in pairs.values()}) != 1
    ):
        raise ValueError("Playback inputs or learned codebook drifted")
    record = {
        "provenance": {name: ps.committed(Path(name)) for name in FILES},
        "demonstration": "one_crema_d_actor_one_development_sentence_not_a_quality_or_latency_evaluation",
        "backend": "mlx",
        "encoder": "wide.all.32677",
        "control": "hard",
        "tokens": 8,
        "output_rate": 24000,
        "pcm_compare": "trim_exact_leading_and_trailing_zero_samples_only",
        "cases": pairs,
        "distinct_replies": len({p["stream"]["reply"] for p in pairs.values()}),
    }
    if not RECORD.exists():
        ps.write_json(RECORD, record)
    elif json.loads(RECORD.read_bytes()) != record:
        raise ValueError("Recorded evidence changed")
    print("matched", len(pairs), "distinct", record["distinct_replies"])


if __name__ == "__main__":
    audit()
