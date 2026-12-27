import io
import time
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import soundfile as sf
import soxr

from scripts import v6_prosem as ps


SAMPLES = 1280
RATE = ps.SPEC["audio"]["rate"]


def decode(blob):
    x, rate = sf.read(io.BytesIO(blob), dtype="float32")
    if (
        x.ndim != 1
        or not np.isfinite(x).all()
        or len(x) * RATE < SAMPLES * rate
        or np.max(np.abs(x)) < 1e-5
    ):
        raise ValueError("Expected complete mono utterance")
    if rate != RATE:
        x = soxr.resample(x, rate, RATE)
    return np.pad(x, (0, -len(x) % SAMPLES)), len(x), rate


def nuisance(wave, n):
    x = wave[:n]
    active = np.abs(x) > np.max(np.abs(x)) * 0.01
    return [
        n / RATE,
        float(np.sqrt(np.mean(x.astype(np.float64) ** 2))),
        int(active.argmax()) / n,
        int(active[::-1].argmax()) / n,
        float(active.mean()),
    ]


def validate(data, keys, part):
    expected = {"keys", "lengths", "frames"}
    n = len(keys)
    if part in ("train", "dev"):
        expected.update(["labels", "groups"])
    if (
        not n
        or part not in ps.SPLITS
        or set(data) != expected
        or len(set(keys)) != n
        or not np.array_equal(data["keys"], keys)
        or data["keys"].dtype != np.dtype("U64")
        or data["lengths"].dtype != np.int64
        or data["lengths"].shape != (n,)
        or np.any(data["lengths"] < 4)
        or np.any(data["lengths"] % 4)
        or data["frames"].dtype != np.float32
        or data["frames"].shape != (data["lengths"].sum(), 42)
        or not np.isfinite(data["frames"]).all()
    ):
        raise ValueError("Unexpected audio inputs")
    if "labels" in expected and (
        data["labels"].dtype != np.int64
        or data["labels"].shape != (n,)
        or np.any((data["labels"] < 0) | (data["labels"] >= len(ps.LABELS)))
        or data["groups"].shape != (n,)
        or data["groups"].dtype != np.dtype("U64")
    ):
        raise ValueError("Invalid training annotations")


def load(path, expected):
    if ps.digest(path) != expected:
        raise ValueError(f"Feature digest changed at {path}")
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def publish(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".part")
    with temp.open("wb") as stream:
        np.savez(stream, **data)
    if path.exists() and ps.digest(path) != ps.digest(temp):
        raise ValueError(f"Cannot replace a different artifact at {path}")
    temp.replace(path)
    return ps.digest(path)


def build(archive, speaker, part, manifests, extract):
    records = ps.meta("waves", speaker, part, manifests)
    keys = [x["key"] for x in records]
    rates = Counter()
    states = []
    controls = []
    for row in records:
        if set(row) != {"key", "file"} or row["key"] != ps.sha("prosem-wave:" + row["file"]):
            raise ValueError("Unexpected audio metadata")
        wave, n, rate = decode(archive.read(row["file"]))
        rates[rate] += 1
        frames = extract(wave)[0]
        if len(frames) * 320 != len(wave):
            raise ValueError("Incorrect frame count")
        states.append(frames)
        controls.append(nuisance(wave, n))
    data = {
        "keys": np.array(keys),
        "lengths": np.array([len(x) for x in states], np.int64),
        "frames": np.concatenate(states).astype(np.float32, copy=False),
    }
    if part != "test":
        targets = ps.meta("targets", speaker, part, manifests)
        if [x["key"] for x in targets] != keys:
            raise ValueError("Mismatched labels")
        data["labels"] = np.array([x["label"] for x in targets], np.int64)
        data["groups"] = np.array([x["group"] for x in targets])
    validate(data, keys, part)
    baseline = np.asarray(controls, np.float32)
    if not np.isfinite(baseline).all() or baseline.shape != (len(keys), 5):
        raise ValueError("Missing acoustic controls")
    return {
        "rates": dict(rates),
        "rows": len(keys),
        "ticks": int(data["lengths"].sum() // 4),
        "seconds": round(baseline[:, 0].sum(dtype=float), 5),
        "frames": publish(ps.split_file("frames", speaker, part), data),
        "control": publish(ps.split_file("control", speaker, part), {"values": baseline, "keys": data["keys"]}),
    }


def restore(speaker, part, receipt):
    data = load(ps.split_file("frames", speaker, part), receipt["inputs"][speaker][part]["frames"])
    keys = [x["key"] for x in ps.meta("waves", speaker, part, receipt["files"])]
    validate(data, keys, part)
    return data


def main():
    from adaptive_s2s.causal_prosody import extract_causal_frames

    sources = [Path(p) for p in ("scripts/v6_prosem.py", "scripts/v6_prosem_audio.py", "src/adaptive_s2s/causal_prosody.py")]
    hashes = {str(p): ps.committed(p) for p in sources}
    manifests = ps.prepare()
    sha = ps.verify_zip()
    inputs = {speaker: {} for speaker in ps.SPEAKERS}
    with ZipFile(ps.ARCHIVE) as archive:
        for speaker, part in ps.parts():
            start = time.monotonic()
            batch = build(archive, speaker, part, manifests, extract_causal_frames)
            inputs[speaker][part] = batch
            print(speaker, part, batch["ticks"], round(time.monotonic() - start, 2), flush=True)
    ps.seal("audio", {"archive": sha, "files": manifests, "inputs": inputs, "sources": hashes})


if __name__ == "__main__":
    main()
