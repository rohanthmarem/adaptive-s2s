import argparse
import hashlib
import io
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import requests
import soundfile as sf
import soxr
import torch

from scripts import v6_scope_speech as speech
from scripts.v6_cache import digest
from scripts.v6_focus_source import words
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

PANEL = speech.PLAN.with_name("scope_words_panel.json")
PLAN = speech.PLAN.with_name("scope_inference_plan.json")
SPEC = speech.SPEC["public_evaluation"]
COHORTS = SPEC["panels"]
REV = SPEC["revision"]
REPO = "DanHardtDK/audio-focus-inference-research"
BASE = f"https://raw.githubusercontent.com/{REPO}/{REV}/"
ROOT = speech.HOME / "assets"
LIMIT = 8 * 1024**2


def unmarked(item):
    def normalize(key):
        return tuple(words(item[key].replace("’", "'")))

    first, second = normalize("S1"), normalize("S2")
    if len(first) != 5 or len(second) not in (5, 6):
        raise ValueError("Unexpected utterance format")
    return first, second


def structure(rows, spec):
    counts = Counter(rows)
    pairs = sum(n == 2 for n in counts.values())
    if (
        len(rows) != spec["n"]
        or len({r[0] for r in rows}) != spec["distinct_first"]
        or len(counts) != spec["distinct_both"]
        or pairs != spec["repeated_both"]
        or max(counts.values()) > 2
    ):
        raise ValueError("Unexpected participant or repeated transcript counts")
    return pairs


def index(data, rev):
    if data["truncated"] is not False or data["sha"] != rev:
        raise ValueError("Unpinned or truncated public index")
    table = {}
    for row in data["tree"]:
        if row["type"] != "blob" or not row["path"].startswith(("data/stimuli/", "data/speakers/")):
            continue
        name = row["path"]
        if name in table or not re.fullmatch("[a-f0-9]{40}", row["sha"]):
            raise ValueError("Duplicate or malformed public index entry")
        table[name] = {k: row[k] for k in ("sha", "size")}
    return table


def fetch(url, limit):
    with requests.get(url, stream=True, timeout=(3, 12), allow_redirects=False) as r:
        if r.status_code != 200:
            raise ValueError(f"Unavailable public asset, HTTP {r.status_code}")
        data = bytearray()
        for chunk in r.iter_content(65536):
            if len(data) + len(chunk) > limit:
                raise ValueError("Public asset size limit exceeded")
            data.extend(chunk)
        return bytes(data)


def payload(root, name, asset, download):
    path = root / name
    if (
        not re.fullmatch(r"[a-zA-Z0-9_./-]+", name)
        or ".." in Path(name).parts
        or not path.resolve().is_relative_to(root.resolve())
        or Path(name).is_absolute()
        or not 0 < asset["size"] <= LIMIT
    ):
        raise ValueError("Invalid public asset name or size")
    exists = path.is_file()
    if exists:
        if path.stat().st_size != asset["size"]:
            raise ValueError("Changed public asset length")
        data = path.read_bytes()
    elif download:
        data = fetch(BASE + name, asset["size"])
    else:
        raise ValueError("Missing required local public asset")
    actual = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    if len(data) != asset["size"] or actual != asset["sha"]:
        raise ValueError("Public asset identity mismatch")
    if not exists:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
    return data


def samples(data):
    try:
        with sf.SoundFile(io.BytesIO(data)) as stream:
            rate = stream.samplerate
            if (
                stream.channels not in (1, 2)
                or not 8000 <= rate <= 96000
                or not 0 < len(stream) <= 30 * rate
            ):
                raise ValueError("Unsupported public recording")
            x = stream.read(dtype="float32", always_2d=True).mean(1)
    except sf.LibsndfileError as e:
        raise ValueError("Unreadable public recording") from e
    if rate != 16000:
        x = soxr.resample(x, rate, 16000)
    if len(x) < 400 or not np.isfinite(x).all() or x.std() < 1e-5:
        raise ValueError("Invalid utterance")
    return x


def premise(wave, key, align):
    first, second = key
    try:
        bounds = align(wave, first + second)
        if len(bounds) != len(first) + len(second):
            raise ValueError("Misaligned transcript")
        end = bounds[len(first) - 1][1] * 320
        if not 400 <= end < len(wave) or end > bounds[len(first)][0] * 320:
            raise ValueError("Infeasible CTC alignment")
        prefix = wave[:end].copy()
        aligned = align(prefix, first)
        if len(aligned) != len(first):
            raise ValueError("Misaligned premise")
        return prefix, aligned
    except ValueError as e:
        if str(e) not in ("Infeasible CTC alignment", "Incomplete CTC alignment"):
            raise
        return np.zeros(1280, "f4"), None


def clips(name):
    spec = COHORTS[name]
    for i in range(spec["n"]):
        group = spec["group"]
        file, offset = divmod(i, 10 if group == "f" else 8)
        yield f"data/speakers/speaker{spec['speaker']}/clips/{group}{file + 1}_item{offset}.wav"


def sanitised(spec, table, download):
    rows = []
    hashes = []
    for i in range(1, spec["files"] + 1):
        name = f"data/stimuli/{spec['group']}{i}.json"
        data = payload(ROOT, name, table[name], download)
        parts = json.loads(data)
        if len(parts) != (10 if spec["group"] == "f" and i < 13 else 8):
            raise ValueError("Unexpected item numbering")
        rows.extend(unmarked(item) for item in parts)
        hashes.append(hashlib.sha256(data).hexdigest())
    observed = hashlib.sha256("".join(hashes).encode()).hexdigest()
    if observed != SPEC["metadata_sha256_concat_hex_ordered"][spec["group"]]:
        raise ValueError("Changed public transcript source")
    structure(rows, spec)
    return rows


def sentences(name):
    return speech.HOME / f"{name}_words.json"


def transcript(name):
    path = sentences(name)
    if digest(path) != verified()["parts"][name]["transcript"]:
        raise ValueError("Transcript substitution")
    rows = [(tuple(a), tuple(b)) for a, b in json.loads(path.read_bytes())]
    structure(rows, COHORTS[name])
    return rows


def pin():
    speech.registration()
    plan = committed(PLAN)
    if plan["word_plan"] != digest(speech.PLAN) or plan["reader"] != digest(Path(__file__)):
        raise ValueError("Unregistered external source and decision protocol")
    return digest(PLAN)


def roster(path, download):
    if download and not path.exists():
        raw = fetch(f"https://api.github.com/repos/{REPO}/git/trees/{REV}?recursive=1", LIMIT)
        git = index(json.loads(raw), REV)
        names = set()
        for name, spec in COHORTS.items():
            names.update(clips(name))
            names.update(
                f"data/stimuli/{spec['group']}{j}.json" for j in range(1, spec["files"] + 1)
            )
        write_once(path, {k: git[k] for k in sorted(names)})
    return json.loads(path.read_bytes())


def verified():
    receipt = committed(PANEL)
    if pin() != receipt["protocol"] or digest(speech.HOME / "assets.json") != receipt["index"]:
        raise ValueError("Unverified audio sources")
    return receipt


def prepare(download):
    proof = {"protocol": pin(), "parts": {}}
    speech.HOME.mkdir(exist_ok=True, parents=True)
    path = speech.HOME / "assets.json"
    table = roster(path, download)
    proof["index"] = digest(path)
    seen = set()
    for name, spec in COHORTS.items():
        rows = sanitised(spec, table, download)
        normalized = [[list(a), list(b)] for a, b in rows]
        if download:
            write_once(sentences(name), normalized)
        if normalized != json.loads(sentences(name).read_bytes()):
            raise ValueError("Unmarked transcript contents changed")
        inventory = []
        for i, key in enumerate(clips(name)):
            data = payload(ROOT, key, table[key], download)
            pcm = samples(data)
            fingerprint = hashlib.sha256(pcm.tobytes()).hexdigest()
            if fingerprint in seen:
                raise ValueError("Duplicate recording across released panels")
            seen.add(fingerprint)
            inventory.append([hashlib.sha256(data).hexdigest(), len(pcm), fingerprint])
            if (i + 1) % 16 == 0:
                print(name, i + 1, flush=True)
        proof["parts"][name] = {
            "transcript": digest(sentences(name)),
            "recordings": len(inventory),
            "samples": sum(row[1] for row in inventory),
            "ordered": hashlib.sha256(json.dumps(inventory).encode()).hexdigest(),
        }
    if download:
        write_once(PANEL, proof)
    elif proof != verified():
        raise ValueError("External recording inventory changed")
    print(len(seen), digest(PANEL))


def inputs(name):
    from scripts import v6_focus_align as ctc
    from scripts.benchmark_policy_check_asr import recognizer

    transcripts = transcript(name)
    table = roster(speech.HOME / "assets.json", False)
    session, vocab = recognizer()
    chars = {v: k for k, v in vocab.items()}

    def align(x, tokens):
        normalized = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
        scores = session.run(None, {"input_values": normalized[None]})[0][0]
        return ctc.spans(scores, chars, tokens)[0]

    waves = []
    spans = []
    for path, key in zip(clips(name), transcripts, strict=True):
        x = samples(payload(ROOT, path, table[path], False))
        wave, times = premise(x, key, align)
        waves.append(wave)
        spans.append(times)
    raw = speech.bank.language.acoustics(waves)
    return speech.base(raw["states"], raw["lengths"], spans, words=[5] * len(spans))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("prepare", "verify"))
    torch.set_num_threads(1)
    prepare(parser.parse_args().mode == "prepare")
