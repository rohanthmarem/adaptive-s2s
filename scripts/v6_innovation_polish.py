import argparse
import hashlib
import io
import json
import time
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

from scripts import run_v6_innovation as job
from scripts import v6_innovation_seal as seal
from scripts import v6_language_features as language
from scripts.v6_cache import cached, digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

RULES = job.PLAN.with_name("innovation_probe.json")
PANEL = job.PLAN.with_name("innovation_polish.json")
COVERAGE = job.PLAN.with_name("innovation_coverage.json")
HOME = job.ROOT / "nemo"
ORDER = HOME / "order.npz"
FIELDS = ("file_id", "speaker_id", "normalized_text", "emotion", "audio")


def verify_file(path, item):
    if (
        path.is_symlink()
        or not path.is_file()
        or path.stat().st_size != item["size"]
        or digest(path) != item["sha"]
    ):
        raise ValueError("Different or corrupt Polish source")


def sources(spec):
    for i, x in enumerate(spec["FILES"]):
        if x["name"] != f"data/train-{i:05d}-of-00002.parquet":
            raise ValueError("Unexpected source filename")
        yield HOME / Path(x["name"]).name, x


def fetch(spec):
    import requests

    HOME.mkdir(exist_ok=True, parents=True)
    base = (
        "https://huggingface.co/datasets/" + spec["corpus"] + "/resolve/" + spec["revision"] + "/"
    )
    for path, item in sources(spec):
        if not path.exists():
            tmp = path.with_suffix(".part")
            if tmp.is_symlink():
                raise ValueError("Invalid download location")
            start = time.monotonic()
            with requests.get(base + item["name"], stream=True, timeout=(5, 20)) as r:
                if r.status_code != 200:
                    raise OSError(f"Unavailable pinned nEMO source ({r.status_code})")
                with tmp.open("wb") as f:
                    for block in r.iter_content(2**20):
                        f.write(block)
                        if f.tell() > item["size"] or time.monotonic() - start > 220:
                            raise TimeoutError("Exceeded registered archive budget")
            verify_file(tmp, item)
            tmp.replace(path)
        verify_file(path, item)


def items(spec):
    import pyarrow.parquet as pq

    for path, item in sources(spec):
        verify_file(path, item)
        with pq.ParquetFile(path, pre_buffer=False) as archive:
            for batch in archive.iter_batches(
                columns=list(FIELDS), batch_size=12, use_threads=False
            ):
                yield from batch.to_pylist()


def identity(values):
    return hashlib.sha256(
        json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def decode(item):
    raw = item["audio"]["bytes"]
    if not isinstance(raw, bytes) or not raw:
        raise ValueError("Audio must be embedded")
    with sf.SoundFile(io.BytesIO(raw)) as handle:
        if handle.channels != 1 or len(handle) > handle.samplerate * 60:
            raise ValueError("Invalid channel layout or duration")
        return language.normalize(handle.read(dtype="float32"), handle.samplerate)


def pair_count(rows):
    seen = Counter()
    labels = Counter()
    count = 0
    for speaker, text, y in rows:
        count += seen[speaker, text] - labels[speaker, text, y]
        seen[speaker, text] += 1
        labels[speaker, text, y] += 1
    return count


def registered():
    record = committed(COVERAGE)
    spec = job.design()["evaluation"]
    if (
        record["plan"] != digest(job.PLAN)
        or record["probe"] != digest(RULES)
        or record["training"] != digest(job.LOCK)
        or record["columns"] != list(spec["labels"])
        or record["corpus"] != spec["corpus"]
        or record["revision"] != spec["revision"]
    ):
        raise ValueError("Polish coverage no longer matches the sealed experiment")
    return record


def coverage(rows, speakers, classes):
    counts = np.zeros((speakers, classes), dtype=np.int64)
    np.add.at(counts, (rows[:, 0], rows[:, 2]), 1)
    spec = json.loads(job.PLAN.read_bytes())["evaluation"]
    if (speakers, classes) == (spec["speakers"], len(spec["labels"])):
        if counts.tolist() != registered()["counts"]:
            raise ValueError("Different speaker by emotion coverage")
    elif not counts.all():
        raise ValueError("Incomplete speaker by emotion coverage")
    if np.any(counts.sum(0) <= counts):
        raise ValueError("A training fold lacks a delivery class")
    return counts


def collect(stream, spec):
    labels = list(spec["labels"])
    ids = set()
    actors = set()
    lines = set()
    observed = Counter()
    keys = []
    waves = []
    hashes = []
    for item in stream:
        if not all(isinstance(item[field], str) and item[field].strip() for field in FIELDS[:-1]):
            raise ValueError("Invalid speaker, sentence or delivery identifier")
        uid, actor, text, label = (item[key] for key in FIELDS[:-1])
        head = f"{actor}_{label}_"
        if uid in ids or not uid.startswith(head) or uid == head or label not in labels:
            raise ValueError("Nonunique or internally inconsistent utterance")
        text = unicodedata.normalize("NFC", " ".join(text.casefold().split()))
        wave = decode(item)
        hashes.append(hashlib.sha256(wave.astype("<f4", copy=False).tobytes()).hexdigest())
        ids.add(uid)
        actors.add(actor)
        lines.add(text)
        observed[label] += 1
        keys.append((uid, actor, text, label))
        waves.append(wave)
    if (
        len(waves) != spec["n"]
        or observed != spec["labels"]
        or len(actors) != spec["speakers"]
        or len(set(hashes)) != len(waves)
    ):
        raise ValueError("Unexpected cohort or repeated decoded audio")
    speaker = {a: i for i, a in enumerate(sorted(actors))}
    line = {t: i for i, t in enumerate(sorted(lines))}
    rows = np.asarray([(speaker[a], line[t], labels.index(y)) for _, a, t, y in keys], dtype="<i4")
    numbers = coverage(rows, len(actors), len(labels))
    paired = [pair_count(rows[rows[:, 0] == i].tolist()) for i in range(len(actors))]
    if not all(paired):
        raise ValueError("Missing paired readings")
    if spec.get("corpus") is not None:
        expected = registered()
        if expected["texts"] != len(lines) or expected["pairs"] != paired:
            raise ValueError("Polish sentence coverage changed")
    return (
        waves,
        rows,
        {
            "clips": len(rows),
            "rows": identity(keys),
            "pcm": identity(hashes),
            "ticks": sum(len(x) // 1280 for x in waves),
            "distinct_texts": len(lines),
            "speakers": len(actors),
            "pairs": sum(paired),
            "pairs_by_speaker": paired,
            "by_speaker_label": numbers.tolist(),
            "codes": identity(rows.tolist()),
            "duplicate_pcm": 0,
        },
    )


def dependencies():
    return {
        "plan": digest(job.PLAN),
        "weights": digest(job.LOCK),
        "probe": digest(RULES),
        "coverage": digest(COVERAGE),
        "loader": digest(Path(__file__)),
        "resampling": digest(Path(language.__file__)),
    }


def checked():
    record = committed(PANEL)
    if (
        record["inputs"] != dependencies()
        or not cached(ORDER, record["inputs"])
        or digest(ORDER) != record["order"]
    ):
        raise ValueError("Polish feature order changed")
    with np.load(ORDER, allow_pickle=False) as src:
        rows = src["rows"]
    if rows.shape != (record["clips"], 3) or identity(rows.tolist()) != record["codes"]:
        raise ValueError("Changed Polish fold identities")
    return rows


def read():
    spec = job.design()["evaluation"]
    waves, rows, proof = collect(items(spec), spec)
    record = committed(PANEL)
    if not np.array_equal(rows, checked()) or any(record[k] != v for k, v in proof.items()):
        raise ValueError("Different audio, cohort or order")
    return waves


def stage(verify):
    seal.sealed()
    committed(RULES)
    data = job.design()["evaluation"]
    if not verify:
        fetch(data)
    waves, rows, proof = collect(items(data), data)
    del waves
    deps = dependencies()
    if not cached(ORDER, deps):
        if ORDER.exists() or verify or PANEL.exists():
            raise ValueError("Refusing to alter the registered speaker split")
        save(ORDER, deps, {"rows": rows})
    result = proof | {"inputs": deps, "order": digest(ORDER)}
    if verify:
        if result != committed(PANEL) or not np.array_equal(rows, checked()):
            raise ValueError("Different retained rows")
    else:
        write_once(PANEL, result)
    print(proof["clips"], proof["speakers"], proof["ticks"], proof["pairs"], digest(PANEL))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    stage(parser.parse_args().verify)
