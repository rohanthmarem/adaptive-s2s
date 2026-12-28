import json
from pathlib import Path

from scripts import v6_delivery_smoke as prior
from scripts import v6_prosem as ps

ARM = "continued.all.32677"
READOUT = ARM + ".pooled"
ROOT = Path("out/encoder_v6/delivery/pool")
RECORD = ps.RESULTS / "delivery_pool_smoke.json"


def pair(stream, replay):
    if stream["origin"] != "stream" or replay["origin"] != "replay":
        raise ValueError("Expected one streaming and one replay call in order")
    prior.parity(stream, replay)
    for field in ("received", "start_sample", "readout"):
        if stream[field] != replay[field]:
            raise ValueError(f"Changed {field} between calls")
    return {"stream": stream, "replay": replay}


def evidence(tone, kind, previous, fingerprint):
    source = "stream" if kind == "live" else "replay"
    path = ROOT / "smoke" / f"{ARM}_{tone}_{kind}"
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
        and row["arm"] == READOUT
        and row["bridge_sha"] == previous["bridge"]
        and row["backend"] == "mlx"
        and row["control"] == "hard"
        and row["status"] == "spoken_candidate"
        and row["limited"] is False
        and row["generated_count"] > 0
        and row["audio_tokens"] == 8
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
    command = f".venv/bin/python -B -u -m scripts.v6_delivery_pool_call --file {clip} --out {path} --encoder {ARM}"
    return data | {
        "command": command + (" --replay" if kind == "replay" else ""),
        "origin": source,
        "heard": user["text"],
        "reply": assistant["text"],
        "readout": fingerprint,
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
            file: ps.digest(path / file) for file in ("model.json", "turns.json", "turns.wav")
        },
    }


def audit():
    paths = (
        *prior.FILES,
        "scripts/v6_delivery_pool_smoke.py",
        "scripts/v6_delivery_pool_call.py",
        "scripts/v6_delivery_pool.py",
        prior.RECORD,
        ps.RESULTS / "delivery_pool_dev.json",
    )
    pins = {str(p): ps.committed(Path(p)) for p in paths}
    previous = ps.checked(prior.RECORD, pins[str(prior.RECORD)])
    trained = ps.checked(paths[-1], pins[str(paths[-1])])
    sha = trained["runs"][READOUT]["sha256"]
    if sha != ps.digest(ROOT / "models" / (READOUT + ".npz")):
        raise ValueError("Changed classifier")
    cases = {}
    for tone in prior.CASES:
        old = previous["cases"][tone]
        cases[tone] = pair(
            evidence(tone, "live", old["stream"], sha), evidence(tone, "replay", old["replay"], sha)
        )
    record = {
        "encoder": ARM,
        "tokens": 8,
        "provenance": pins,
        "backend": "mlx",
        "output_rate": 24000,
        "pcm_compare": previous["pcm_compare"],
        "demonstration": previous["demonstration"],
        "cases": cases,
        "distinct_replies": len({p["stream"]["reply"] for p in cases.values()}),
    }
    if not RECORD.exists():
        ps.write_json(RECORD, record)
    elif json.loads(RECORD.read_bytes()) != record:
        raise ValueError("Changed playback archive")
    print("matches", len(cases), "distinct", record["distinct_replies"])


if __name__ == "__main__":
    audit()
