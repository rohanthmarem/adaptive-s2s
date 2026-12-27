import hashlib
import json
import wave
from pathlib import Path

ROOT = Path("experiments/decode/live_asr")
INDEX = Path("out/encoder_v6/extended/shards/ssl.json")
PRIOR = Path("out/encoder_v6/alignment/clips.json")
AUDIO = Path("data/conversation/ami_scenario/audio_samples")
TARGET = ROOT / "gamma/recordings.json"


def fingerprint(path):
    file = hashlib.sha256()
    pcm = hashlib.sha256()
    with path.open("rb") as data:
        with wave.open(data) as audio:
            if (audio.getsampwidth(), audio.getframerate()) != (2, 16000):
                raise ValueError(path)
            channels = audio.getnchannels()
            frames = audio.getnframes()
            offset = data.tell()
        data.seek(0)
        file.update(data.read(offset))
        remaining = 2 * channels * frames
        while remaining:
            chunk = data.read(min(remaining, 2**19))
            if not chunk:
                raise ValueError("Missing PCM")
            file.update(chunk)
            pcm.update(chunk)
            remaining -= len(chunk)
        while chunk := data.read(2**19):
            file.update(chunk)
    return {"sha256": file.hexdigest(), "pcm": pcm.hexdigest(), "channels": channels, "frames": frames}


def collect():
    prior = json.loads(PRIOR.read_bytes())["rows"]
    panels = json.loads((ROOT / "inputs.json").read_bytes())["panels"]
    index = json.loads(INDEX.read_bytes())["records"]
    keys = {r["meeting"] for r in prior if r["kind"] == "ami"}
    keys.update(r["meeting"] for m in panels.values() for r in m["rows"])
    keys.update(k.removesuffix(".Mix-Headset") for k, v in index.items() if v["source"] == "ami_scenario")
    records = {}
    for meeting in sorted(keys):
        file = AUDIO / (meeting + ".Mix-Headset.wav")
        info = fingerprint(file)
        if file.stem in index and index[file.stem]["sha256"] != info["sha256"]:
            raise ValueError("Changed gamma source: " + meeting)
        records[meeting] = info
    return records


def verify_windows():
    import numpy as np

    items = json.loads(PRIOR.read_bytes())["rows"]
    count = 0
    for row in items:
        if row["kind"] != "ami":
            continue
        with wave.open(str(AUDIO / (row["meeting"] + ".Mix-Headset.wav"))) as audio:
            audio.setpos(row["start"])
            data = audio.readframes(row["stop"] - row["start"])
            values = np.frombuffer(data, dtype="<i2").reshape(-1, audio.getnchannels()).astype(np.float32)
            mono = values.mean(1) / 32768.0
            if hashlib.sha256(mono.tobytes()).hexdigest() != row["pcm"]:
                raise ValueError("Gamma clip changed")
        count += 1
    return count


if __name__ == "__main__":
    rows = collect()
    if TARGET.exists():
        if json.loads(TARGET.read_bytes()) != rows:
            raise ValueError("Recording changed")
    else:
        with TARGET.open("x") as out:
            json.dump(rows, out, sort_keys=True, indent=2)
            out.write("\n")
    print(
        "verified",
        len(rows),
        len({r["pcm"] for r in rows.values()}),
        sum(r["frames"] * r["channels"] * 2 for r in rows.values()),
    )
    print("gamma20 windows", verify_windows())
