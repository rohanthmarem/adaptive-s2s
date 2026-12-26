import argparse
import csv
import hashlib
import io
import json
import re
import wave
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.v6_cache import cached, continuation, digest, save

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "experiments/encoder_v6/coraa_protocol.json"
CFG = json.loads(PROTOCOL.read_bytes())
WORK = ROOT / "out/encoder_v6/coraa"
BASE = WORK.parent
TRAIN, TEST, META = "data_train.zip", "test_ser.zip", "test_ser_metadata.csv"
FEATURES = tuple(name for name in CFG["models"] if name != "duration")


@dataclass(frozen=True)
class Excerpt:
    member: str
    source: str
    active: int
    test: bool


def catalog(train, test, labels):
    key = {r["wav_file"]: r for r in labels}
    if len(key) != len(labels) or sorted(test) != sorted("test_ser/" + k for k in key):
        raise ValueError("Blind test key mismatch")
    segments = set()
    rows = []
    for held, names in enumerate((train, test)):
        for member in sorted(names):
            filename = Path(member).name
            ref = key[filename] if held else None
            match = re.fullmatch(r"([a-z0-9]+)_segment(\d+)_(.+)\.wav", ref["file"] if ref else filename)
            if not match:
                raise ValueError("Invalid excerpt identifier")
            source, number, label = match.groups()
            if label not in CFG["label"] or (ref and label != ref["label"]):
                raise ValueError("Inconsistent source label")
            segment = (source, int(number))
            if segment in segments:
                raise ValueError("Repeated segment")
            segments.add(segment)
            rows.append(Excerpt(member, source, CFG["label"][label], bool(held)))
    return rows


def inventory():
    for name, (_, expected) in CFG["sources"].items():
        if digest(WORK / name) != expected:
            raise ValueError(f"Wrong CORAA release for {name}")
    parts = []
    for archive in (TRAIN, TEST):
        with zipfile.ZipFile(WORK / archive) as z:
            parts.append([n for n in z.namelist() if n.endswith(".wav")])
    with (WORK / META).open(newline="", encoding="utf-8-sig") as stream:
        rows = catalog(*parts, list(csv.DictReader(stream)))
    first, second = [{r.source for r in rows if r.test == held} for held in (False, True)]
    counts = (len(parts[0]), len(first), len(parts[1]), len(second), len(first & second))
    expected = ("train", "train_sources", "evaluate", "evaluate_sources", "intersecting_sources")
    if counts != tuple(CFG[k] for k in expected):
        raise ValueError("Unexpected source membership")
    return rows


def pcm(blob):
    with wave.open(io.BytesIO(blob)) as w:
        if w.getparams()[:3] != (1, 2, 16000) or w.getnframes() < 1280:
            raise ValueError("Expected mono 16 kHz PCM with one complete tick")
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
        if len(x) != w.getnframes():
            raise ValueError("Truncated PCM")
    return x.astype(np.float32) / 32768


def pool(h, sizes):
    output = []
    for matrix, n in zip(h, sizes, strict=True):
        if not 0 < n <= len(matrix):
            raise ValueError("Invalid segment length")
        output.append(np.concatenate((matrix[:n].mean(0), matrix[:n].std(0))))
    return np.stack(output)


def acoustics(rows):
    from adaptive_s2s.causal_prosody import extract_causal_frames

    samples, features, hashes = [], [], set()
    with zipfile.ZipFile(WORK / TRAIN) as train, zipfile.ZipFile(WORK / TEST) as test:
        for r in rows:
            audio = pcm((test if r.test else train).read(r.member))
            hashes.add(hashlib.sha256(audio).digest())
            samples.append(len(audio))
            features.append(extract_causal_frames(audio[: len(audio) // 1280 * 1280])[0])
    if len(hashes) != len(rows):
        raise ValueError("Duplicate audio")
    ticks = np.array(samples) // 1280
    raw = pool(features, 4 * ticks)
    return {"samples": samples, "raw": raw, "frames": np.concatenate(features)}


def checkpoint(name):
    if name == "v5":
        path = ROOT / "out/causal_prosody_v5_rank/student.pt"
        expected = CFG["v5_sha"]
    else:
        path = BASE / name / "pretrained.pt"
        if name in ("unit232", "scale232"):
            spec = json.loads(PROTOCOL.with_name("distill_protocol.json").read_bytes())
            expected = spec["initial" if name == "unit232" else "target"]
        else:
            expected = continuation(path.parent, PROTOCOL.with_name("distill_protocol.json"))
    if digest(path) != expected:
        raise ValueError(f"Unexpected checkpoint for {name}")
    return path, expected


def hidden(name, path, raw, batch):
    import torch

    from adaptive_s2s.affect_runtime import AffectRuntime
    from adaptive_s2s.causal_prosody import load_causal_student

    torch.set_num_threads(1)
    with np.load(raw) as z:
        ticks = z["samples"] // 1280
        x = torch.from_numpy(z["frames"])
    if x.shape != (ticks.sum() * 4, 42) or batch < 1:
        raise ValueError("Inconsistent audio features or empty batch")
    model = load_causal_student(path)[0].eval() if name == "v5" else AffectRuntime.load(path).model
    pieces = x.split((ticks * 4).tolist())
    order = np.argsort(ticks)
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(order), batch):
            idx = order[start:start + batch]
            block = torch.nn.utils.rnn.pad_sequence([pieces[i] for i in idx], batch_first=True)
            h = model.encode_ticks(block) if name == "v5" else model.encode(block)[0]
            chunks.append(pool(h.numpy(), ticks[idx]))
    return {name: np.concatenate(chunks)[np.argsort(order)]}


def identity(name, rows):
    runtime = ROOT / "src/adaptive_s2s"
    provenance = {
        "protocol": digest(PROTOCOL),
        "features": digest(Path(__file__)),
        "causal": digest(runtime / "causal_prosody.py"),
        "order": hashlib.sha256(json.dumps([r.member for r in rows]).encode()).hexdigest(),
    }
    if name != "raw":
        if not cached(WORK / "raw.npz", provenance):
            raise ValueError("Prepare raw audio first")
        provenance.update(encoder=checkpoint(name)[1], raw=digest(WORK / "raw.npz"))
        if name != "v5":
            provenance.update(network=digest(runtime / "streaming_affect.py"))
    return provenance


def extract(name, batch):
    rows = inventory()
    meta = identity(name, rows)
    out = WORK / f"{name}.npz"
    if not cached(out, meta):
        data = acoustics(rows) if name == "raw" else hidden(name, checkpoint(name)[0], WORK / "raw.npz", batch)
        if len(data[name]) != len(rows):
            raise ValueError("Incomplete clips")
        save(out, meta, data)
    with np.load(out) as z:
        print(name, z[name].shape, digest(out), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=(*FEATURES, "verify"))
    parser.add_argument("--batch", type=int, default=6)
    args = parser.parse_args()
    if args.name == "verify":
        print(len(inventory()), "validated excerpts")
    else:
        extract(args.name, args.batch)
