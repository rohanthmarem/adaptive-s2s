import argparse
import hashlib
import itertools
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from v6_focus_align import read_clip, viterbi
from v6_focus_source import WORK as EXPRESSO
from v6_focus_source import sha, words

from adaptive_s2s.word_focus import encoder_digest

SPEC = Path("experiments/encoder_v6/alignment_protocol.json")
PROTOCOL = json.loads(SPEC.read_text())
CFG = PROTOCOL["training"]
WORK = Path("out/encoder_v6/alignment")
AMI = Path("data/conversation/ami_scenario")
ALPHABET = "_abcdefghijklmnopqrstuvwxyz'|"
SR = 16000


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def verify(rows):
    seen = {}
    for r in rows:
        split = r["split"]
        if split not in {"train", "validation", "test"} or not r["speakers"]:
            raise ValueError("No role for this AMI meeting")
        keys = [("meeting", r["meeting"]), ("team", r["team"])]
        keys.extend(("speaker", v) for v in r["speakers"].values())
        if any(not key[1] or seen.setdefault(key, split) != split for key in keys):
            raise ValueError("Cross-split speech")


def select_turn(row, seconds):
    start, end = row["start"], row["end"]
    if (not row["clean"] or not 0 <= start < end <= seconds or len(row["words"]) < CFG["min_words"]
            or not CFG["min_seconds"] <= end - start <= CFG["max_seconds"]):
        return None
    first = max(0, round(SR * (start - CFG["pad_seconds"])))
    last = min(round(seconds * SR), round(SR * (end + CFG["pad_seconds"])))
    tokens, times = [], []
    previous = first / SR
    for text, a, b in row["words"]:
        term = text.lower().replace("’", "'")
        if not re.fullmatch("[a-z]+(?:'[a-z]+)*", term) or not previous <= a < b <= last / SR:
            return None
        previous = b
        tokens.append(term)
        times.append([a - first / SR, b - first / SR])
    labels = "|".join(tokens)
    if len(labels) + sum(a == b for a, b in itertools.pairwise(labels)) > (last - first - 80) // 320:
        return None
    return {"words": tokens, "reference": times, "start": first, "stop": last}


def meetings():
    corpus = json.loads((AMI / "manifest.json").read_text())
    verify(corpus)
    options = defaultdict(list)
    for r in corpus:
        if r["split"] not in (CFG["ami_split"], "validation"):
            continue
        name = r["meeting"]
        if not (AMI / f"audio_samples/{name}.Mix-Headset.wav").is_file():
            continue
        for i, line in enumerate((AMI / f"turns/{name}.jsonl").read_text().splitlines()):
            turn = json.loads(line)
            if (turn["split"] != r["split"] or turn["team"] != r["team"]
                    or turn["global_speaker"] != r["speakers"][turn["speaker"]]):
                raise ValueError("Channel identity mismatch")
            info = select_turn(turn, r["duration_s"])
            if info:
                options[r["team"]].append(dict(id=f"{name}-{i}", split=r["split"], meeting=name, team=r["team"],
                                               kind="ami", **info))
    for team in sorted(options):
        items = options[team]
        n = CFG["ami_per_team"] if items[0]["split"] == "train" else CFG["dev_per_team"]
        yield from sorted(items, key=lambda row: fingerprint([PROTOCOL["seed"], row["id"]]))[:n]


def read_set():
    spec = json.loads(SPEC.with_name("stress_protocol.json").read_text())
    path = EXPRESSO / "sources.json"
    if sha(path) != spec["expresso"]["manifest"]:
        raise ValueError("Unrecognized collection")
    records = json.loads(path.read_text())
    held = {tuple(words(r["text"])) for r in records if r["split"] == "benchmark"}
    for item in records:
        if item["split"] == CFG["expresso_split"]:
            tokens = words(item["text"])
            if tuple(tokens) in held:
                raise ValueError("Overlapping emphasis prompt")
            yield {"id": item["id"], "split": "train", "kind": "expresso", "sha": item["sha"], "team": item["speaker_id"],
                       "words": tokens}


def audio(row):
    if row["kind"] == "expresso":
        return read_clip(EXPRESSO, row)
    import soundfile as sf

    path = AMI / "audio_samples" / (row["meeting"] + ".Mix-Headset.wav")
    x, rate = sf.read(path, start=row["start"], stop=row["stop"], dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if rate != SR or x.ndim != 1 or len(x) != row["stop"] - row["start"] or x.std() < 1e-5 or not np.isfinite(x).all():
        raise ValueError(f"Unusable audio {row['id']}")
    return x


def select():
    records = [*read_set(), *meetings()]
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("Duplicate audio key")
    for row in records:
        wave = audio(row)
        row["samples"] = len(wave)
        row["pcm"] = hashlib.sha256(wave.tobytes()).hexdigest()
    WORK.mkdir(exist_ok=True, parents=True)
    metadata = {"protocol": sha(SPEC), "rows": records}
    save(WORK / "clips.json", metadata)
    print(fingerprint(metadata), Counter((r["kind"], r["split"]) for r in records))


def load_clips():
    meta = json.loads((WORK / "clips.json").read_text())
    if meta["protocol"] != sha(SPEC):
        raise ValueError("Rerun selection with the current protocol")
    return meta["rows"]


def forced(scores, tokens):
    labels = np.array([ALPHABET.index(c) for c in "|".join(tokens)])
    path = viterbi(scores, labels)
    states = np.zeros(len(labels) * 2 + 1, np.uint8)
    states[1::2] = labels
    return states[path]


def teacher():
    from benchmark_policy_check_asr import WEIGHTS, recognizer

    model, inverse = recognizer()
    vocab = {v.lower(): k for k, v in inverse.items()}
    order = [0] + [vocab[c] for c in ALPHABET[1:]]

    def compute(wave, row):
        x = (wave - wave.mean()) / np.sqrt(wave.var() + 1e-7)
        scores = model.run(None, {"input_values": x[None]})[0][0][:, order]
        return forced(scores, row["words"])

    return compute, {"teacher": WEIGHTS, "alphabet": ALPHABET, "path": sha(Path(__file__).with_name("v6_focus_align.py"))}


def student(encoder):
    import torch

    from adaptive_s2s.affect_runtime import AffectRuntime

    torch.set_num_threads(1)
    runtime = AffectRuntime.load(encoder)

    def compute(wave, row):
        stream = runtime.stream().complete(wave)
        return torch.cat(stream.segments, dim=1)[0].float().numpy().astype(np.float16)

    return compute, {"graph": encoder_digest(encoder)}


def save(path, data):
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(data, allow_nan=False))
    staging.replace(path)


def extract(name, encoder):
    rows = load_clips()
    if name == "targets":
        rows = [r for r in rows if r["split"] == "train"]
        compute, keys = teacher()
    else:
        compute, keys = student(encoder)
    meta = dict(**keys, selection=sha(WORK / "clips.json"), code=sha(Path(__file__)))
    out = WORK / name
    out.mkdir(exist_ok=True, parents=True)
    if (out / "source.json").is_file() and json.loads((out / "source.json").read_text()) != meta:
        raise ValueError("Mismatched extraction provenance")
    save(out / "source.json", meta)
    output = {}
    for i, row in enumerate(rows):
        key = row["id"]
        path = out / (key + ".npy")
        if not path.is_file():
            wave = audio(row)
            if hashlib.sha256(wave.tobytes()).hexdigest() != row["pcm"]:
                raise ValueError("Changed waveform")
            value = compute(wave, row)
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.save(f, value, allow_pickle=False)
            tmp.replace(path)
        output[key] = sha(path)
        if (i + 1) % 100 == 0:
            print(name, i + 1, len(rows), flush=True)
    save(out / "done.json", {"source": fingerprint(meta), "files": output})
    print(name, len(output), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["select", "targets", "hidden"])
    parser.add_argument("--encoder", type=Path, default=WORK.parent / "alpha157")
    args = parser.parse_args()
    if args.mode == "select":
        select()
    else:
        extract(args.encoder.name if args.mode == "hidden" else "targets", args.encoder)
