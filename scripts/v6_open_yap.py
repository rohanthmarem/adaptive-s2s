import argparse
import json
import math
import tarfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import firwin, upfirdn
from v6_boundaries import STEP, cuts, fingerprint
from v6_local_events import TICKS
from v6_turns import HISTORY, smart_turn

from adaptive_s2s.causal_prosody import extract_causal_frames
from adaptive_s2s.delivery_model import RATE, SAMPLES

PROTOCOL = Path("experiments/encoder_v6/open_yap_protocol.json")
SPEC = json.loads(PROTOCOL.read_text())
WORK = Path("out/encoder_v6/open_yap")
KERNEL = firwin(61, 1 / 3).astype(np.float32)
COLUMNS = ("filled_pause", "overlap", "word_end", "typed_filler")


def decimate(blocks):
    history = np.zeros(len(KERNEL) - 1, np.float32)
    chunks = []
    final = False
    for block in blocks:
        if final or block.ndim != 1 or not len(block):
            raise ValueError("Use a multiple of three mono samples except for the last block")
        final = bool(len(block) % 3)
        extended = np.concatenate((history, block))
        filtered = upfirdn(KERNEL, extended, down=3)
        chunks.append(filtered[len(history) // 3:(len(extended) + 2) // 3].copy())
        history = extended[-len(history):].copy()
    return np.concatenate(chunks)


def targets(transcripts, ticks):
    if set(transcripts) != {"a", "b"}:
        raise ValueError("Expected two separate, synchronized tracks")
    activity = np.zeros((ticks, 2), bool)
    y = np.zeros((ticks, len(COLUMNS)), np.int8)
    events = []
    for column, (key, row) in enumerate(sorted(transcripts.items())):
        for word in row["words"]:
            a, b = word["start"], word["end"]
            if not 0 <= a < b < math.inf or word["type"] not in ("word", "filler"):
                raise ValueError("Invalid word or filler timing")
            start = math.floor(a / STEP + 1e-5)
            end = math.ceil(b / STEP - 1e-5)
            text = word["word"].lower().strip(" .?!,;:")
            events.append((round(a, 5), round(b, 5), "word", key, text))
            activity[start:end, column] = True
            if text in {"uh", "um"}:
                y[start:end, 0] = 1
            if word["type"] == "filler":
                y[start:end, 3] = 1
            if 0 < end <= ticks:
                y[end - 1, 2] = 1
    y[:, 1] = activity.sum(1).astype(np.int8) - 1
    return y, list(cuts(sorted(events), ticks))


def mix(archive, name):
    wave = None
    for side in ("a", "b"):
        with archive.extractfile(f"{name}.{side}.flac") as stream, sf.SoundFile(stream) as source:
            if source.channels != 1 or source.samplerate != RATE * 3:
                raise ValueError("Unexpected microphone stream")
            signal = decimate(source.blocks(blocksize=RATE * 3 * 30, dtype="float32"))
        if wave is None:
            wave = signal
        else:
            if len(wave) != len(signal):
                raise ValueError("Misaligned channels")
            wave += signal
    wave *= 0.5
    return wave


def windows(wave, target):
    count = len(target) // TICKS
    frames = []
    state = None
    step = TICKS * SAMPLES
    for offset in range(0, count * step, step):
        x, _, state = extract_causal_frames(wave[offset:offset + step], state)
        frames.append(x.astype(np.float16))
    return np.stack(frames), target[:count * TICKS].reshape(count, TICKS, -1)


def examples(wave, transcripts, smart):
    y, rows = targets(transcripts, len(wave) // SAMPLES)
    x, events = windows(wave, y)
    pauses, scores, lengths, labels = [], [], [], []
    for row in rows:
        stop = row["stop"]
        n = min(stop, HISTORY)
        audio = wave[(stop - n) * SAMPLES:stop * SAMPLES]
        scores.append(smart(audio)[0])
        lengths.append(n)
        pauses.append(extract_causal_frames(audio)[0].astype(np.float16))
        labels.append(row["shift"])
    data = {
        "events": events, "x": x, "pauses": np.concatenate(pauses), "shift": np.array(labels, np.int8),
        "smart": np.array(scores), "lengths": np.array(lengths),
    }
    if not all(np.isfinite(v).all() for v in data.values()) or not len(y):
        raise ValueError("Invalid Open Yap features")
    return data


def acquire(work):
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(SPEC["repo"], SPEC["archive"], revision=SPEC["revision"],
                                repo_type="dataset", local_dir=work, etag_timeout=8))


def inputs(work):
    archive = work / SPEC["archive"]
    if not archive.is_file():
        archive = acquire(work)
    if archive.stat().st_size != SPEC["size"] or fingerprint(archive) != SPEC["sha"]:
        raise ValueError("Incorrect Open Yap archive")
    with tarfile.open(archive) as source:
        names = sorted(m.name[:-5] for m in source if m.name.endswith(".json"))
        if len(set(names)) != 16 or len(names) != 16:
            raise ValueError("Expected 16 distinct conversations")
        for idx, name in enumerate(names):
            doc = json.load(source.extractfile(name + ".json"))
            if (doc["conversation_id"] != name or doc["language"] != "en"
                    or doc["measurement_schema_version"] != 4 or doc["sample_rate"] != RATE * 3):
                raise ValueError("Invalid Open Yap metadata")
            yield idx, source, name, doc


def prepare(work):
    smart = smart_turn()
    folder = work / "inputs"
    folder.mkdir(exist_ok=True, parents=True)
    paths = []
    identity = {
        "protocol": fingerprint(PROTOCOL), "script": fingerprint(Path(__file__)),
        "boundaries": fingerprint(Path(__file__).with_name("v6_boundaries.py")),
        "turns": fingerprint(Path(__file__).with_name("v6_turns.py")),
    }
    for idx, source, name, doc in inputs(work):
        path = folder / f"pair_{idx:02d}.npz"
        tags = json.dumps(identity | {"group": idx}, sort_keys=True)
        if path.exists():
            with np.load(path) as saved:
                if str(saved["version"]) == tags:
                    paths.append(fingerprint(path))
                    continue
        wave = mix(source, name)
        data = examples(wave, doc["transcripts"], smart)
        tmp = path.with_suffix(".partial.npz")
        np.savez(tmp, **data, version=tags)
        tmp.replace(path)
        paths.append(fingerprint(path))
        print(idx, len(data["x"]), len(data["shift"]), data["shift"].sum(), flush=True)
    (folder / "index.json").write_text(json.dumps(identity | {"pairs": paths}, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, default=WORK)
    prepare(p.parse_args().work)
