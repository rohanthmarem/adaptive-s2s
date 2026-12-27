from functools import lru_cache
from pathlib import Path

import numpy as np

from scripts import v6_prosem as ps
from scripts import v6_prosem_audio as audio
from scripts import v6_prosem_qwen_data as qd
from scripts import v6_prosem_slots as slots
from scripts import v6_translate_corpus as cut


CONFIG = cut.PLAN["frozen"]
LIMITS = cut.PLAN["training"]
PAD = CONFIG["pad"]
PAD_AUDIO = CONFIG["audio_start_pad_end"][1]
WIDTH = {"pq": 8, "contour": 10, "small": 320, "continued": 384, "wide": 768}


def right_pad(rows, limit):
    length = max(map(len, rows))
    if length > limit or any(not row or PAD in row or min(row) < 0 for row in rows):
        raise ValueError("Empty, padded or oversized token sequence")
    matrix = np.full((len(rows), length), PAD, dtype=np.int32)
    for i, values in enumerate(rows):
        matrix[i, :len(values)] = values
    return matrix


def language(rows, render, encode, stops, held):
    candidates = cut.options(rows)
    data = {}
    for key, count in (("text", 0), ("audio", slots.SLOTS)):
        queries = [render(CONFIG["prompt"], r.text, count) for r in rows]
        if any(ids.count(PAD_AUDIO) != count for ids in queries):
            raise ValueError("Prompt must contain exactly the specified audio slots")
        data[key] = right_pad(queries, LIMITS["prompt_tokens_max"])
    data["group"] = np.unique([r.text for r in rows], return_inverse=True)[1].reshape(-1)
    forbidden = set(stops + [PAD] + CONFIG["audio_start_pad_end"])
    tokens = {s: encode(s) for choices in candidates for s in choices}
    if any(not seq or forbidden.intersection(seq) for seq in tokens.values()):
        raise ValueError("Control token or empty translation")
    limit = LIMITS["target_tokens_max"]
    if held:
        longest = max(map(len, tokens.values()))
        if longest + 1 > limit:
            raise ValueError("Target token limit exceeded")
        table = np.full((len(rows), 4, longest), PAD, np.int32)
        for i, choices in enumerate(candidates):
            for j, text in enumerate(choices):
                ids = tokens[text]
                table[i, j, :len(ids)] = ids
        data["candidates"] = table
    else:
        data["answer"] = right_pad([tokens[r.english] + stops[:1] for r in rows], limit)
    return data


def features(source, study):
    names = set(cut.PLAN["studies"][study]) - {"randomized"}
    result = {}
    for key in sorted(names):
        values = source[key]
        target = (len(source["audio"]), slots.SLOTS, WIDTH[key])
        if values.shape != target or not np.isfinite(values).all():
            raise ValueError("Acoustic feature dimensions or values changed")
        if key == "pq":
            if values.dtype != np.uint8 or np.any(values >= ps.SPEC["pq"]["centers"]):
                raise ValueError("Invalid acoustic token bytes")
        elif values.dtype != np.float32:
            raise ValueError("Expected full precision acoustic features")
        result[key] = values
    return result


def write_shards(folder, data, base, size=40_000_000):
    rows = len(data["text"])
    if not rows or any(len(v) != rows for v in data.values()):
        raise ValueError("Unaligned translation data")
    per_row = sum(x[0].nbytes for x in data.values())
    count = max(1, size // per_row)
    parts = []
    for start in range(0, rows, count):
        shard = {k: v[start:start + count] for k, v in data.items()}
        name = f"{base}_{start}.npz"
        sha = audio.publish(folder / name, shard)
        parts.append({"name": name, "sha": sha, "size": len(shard["text"])})
    return {"shards": parts, "shapes": {k: list(v.shape) for k, v in data.items()}}


def version():
    return {
        **qd.sources(),
        **{f: ps.committed(Path(f)) for f in (
            "scripts/v6_prosem.py", "scripts/v6_translate_data.py",
            "scripts/v6_translate_corpus.py", "scripts/v6_prosem_slots.py"
        )},
    }


def tokenizer():
    from transformers import AutoTokenizer

    vocab = AutoTokenizer.from_pretrained(qd.TOKENIZER, local_files_only=True)
    stops = [vocab.convert_tokens_to_ids(s) for s in cut.PLAN["decoding"]["stopping"]]
    if len(set(stops)) != len(stops) or not set(stops).issubset(vocab.all_special_ids):
        raise ValueError("Unsupported translation stop tokens")

    @lru_cache(maxsize=8192)
    def encode(text):
        ids = vocab.encode(text, add_special_tokens=False)
        if vocab.decode(ids, skip_special_tokens=False) != text:
            raise ValueError("Non-reversible translation")
        return ids

    return encode, stops


def package():
    audio_receipt = ps.read("audio")
    qwen = ps.read("qwen_inputs")
    if (
        qwen["tokenizer"] != qd.vocabulary_pins() or qwen["code"] != qd.sources()
        or qwen["audio"] != ps.committed(ps.receipt("audio"))
        or any(CONFIG[k] != qd.CFG[k] for k in CONFIG.keys() & qd.CFG.keys() if k != "prompt")
    ):
        raise ValueError("Acoustic inputs or frozen model changed")
    bigger = {name: slots.record(name, qwen["audio"]) for name in ("continued", "wide")}
    split = ps.partition(ps.workbook())
    render = qd.renderer()
    encode, stops = tokenizer()
    record = {
        "code": version(), "parent_inputs": ps.committed(ps.receipt("qwen_inputs")),
        "tokenizer": qwen["tokenizer"], "vocabularies": qwen["vocabularies"], "stops": stops,
        "slots": {k: ps.digest(ps.ROOT / "slots" / k / "inputs.json") for k in bigger},
        "speakers": list(ps.SPEAKERS), "inputs": {},
    }
    for study in cut.PLAN["studies"]:
        record["inputs"][study] = {speaker: {} for speaker in ps.SPEAKERS}
    for speaker, part in ps.parts():
        rows = cut.ordered(split, speaker, part, audio_receipt)
        item = qwen["inputs"][speaker][part]
        keys = np.array([r.key(speaker) for r in rows])
        if item["key_order"] != ps.sha("".join(keys.tolist())):
            raise ValueError("Changed acoustic row keys")
        values = audio.load(qd.DEST / item["name"], item["sha"])
        qd.check(values, part, len(rows))
        for name, meta in bigger.items():
            values[name] = slots.retrieve(meta, speaker, part, keys)
        words = language(rows, render, encode, stops, part == "test")
        for study, inputs in record["inputs"].items():
            data = {**words, **features(values, study)}
            inputs[speaker][part] = write_shards(cut.ROOT, data, f"{study}_{speaker}_{part}")
        print(speaker, part, len(rows), words["audio"].shape[1], flush=True)
    cut.commit_record("inputs", record)


if __name__ == "__main__":
    package()
