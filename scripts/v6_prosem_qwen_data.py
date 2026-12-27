from functools import lru_cache
from pathlib import Path

import numpy as np

from adaptive_s2s.utterance_tokens import ProductVocabulary
from scripts import v6_prosem as ps
from scripts import v6_prosem_audio as audio
from scripts import v6_prosem_slots as slots

CFG = ps.SPEC["qwen"]
PQ = ps.SPEC["pq"]
DEST = ps.ROOT / "qwen"
TOKENIZER = Path("out/encoder_v6/qwen/0.8B") / CFG["revision"]
INPUTS = {**dict.fromkeys(("text", "audio"), CFG["prompt"]), "first": CFG["transfer"][0], "second": CFG["transfer"][1]}


def vocabulary_pins():
    lock = ps.RESULTS / "qwen_lock.json"
    expected = ps.checked(lock, ps.committed(lock))["inputs"]["tokenizer"]
    if {k: ps.digest(TOKENIZER / k) for k in expected} != expected:
        raise ValueError("Language tokenizer changed from the original audio bridge")
    return expected


def renderer():
    from transformers import AutoTokenizer

    from inkling_duplex.qwen_audio_bridge import resolve_audio_token_ids
    from inkling_duplex.qwen_audio_runtime import render_audio_prompt

    vocab = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    special = resolve_audio_token_ids(vocab)
    if list(special) != CFG["audio_start_pad_end"] or vocab.pad_token_id != CFG["pad"]:
        raise ValueError("Unexpected Qwen vocabulary")

    @lru_cache(maxsize=8192)
    def render(prompt, text, count):
        return render_audio_prompt(
            vocab, system_prompt=prompt, history=[], user_text=text,
            num_audio_tokens=count, audio_ids=special
        )

    for kind, prompt in INPUTS.items():
        example = render(prompt, "어디 가요", 0 if kind == "text" else slots.SLOTS)
        for letter, number in zip("ABCDEFG", CFG["choices"], strict=True):
            if vocab.encode(vocab.decode(example) + letter, add_special_tokens=False) != example + [number]:
                raise ValueError("Unexpected decision token")
    return render


def prompts(texts, render):
    if not texts or any(not text for text in texts):
        raise ValueError("Missing text reference")
    data = {}
    for kind, prompt in INPUTS.items():
        count = 0 if kind == "text" else slots.SLOTS
        ids = [render(prompt, text, count) for text in texts]
        if any(not row or CFG["pad"] in row or row.count(CFG["audio_start_pad_end"][1]) != count for row in ids):
            raise ValueError("Prompt count changed")
        table = np.full((len(texts), max(map(len, ids))), CFG["pad"], np.int32)
        for i, row in enumerate(ids):
            table[i, :len(row)] = row
        data[kind] = table
    return data


def check(data, part, n):
    expected = set(INPUTS).union(CFG["arms"])
    if part != "test":
        expected.add("labels")
    if part == "dev":
        expected.add("groups")
    if part not in ps.SPLITS or set(data) != expected:
        raise ValueError("Qwen input schema mismatch")
    for name in INPUTS:
        count = 0 if name == "text" else slots.SLOTS
        ids = data[name]
        if (
            ids.dtype != np.int32 or ids.ndim != 2 or ids.shape[0] != n
            or not 0 < ids.shape[1] <= 144 or np.any(ids < 0)
            or not np.all((ids == CFG["audio_start_pad_end"][1]).sum(1) == count)
            or np.any(ids[:, 0] == CFG["pad"])
            or np.any((ids[:, :-1] == CFG["pad"]) & (ids[:, 1:] != CFG["pad"]))
        ):
            raise ValueError("Unexpected prompt or padding")
    for arm, width in (("small", 320), ("pq", PQ["blocks"]), ("contour", 10)):
        values = data[arm]
        if values.shape != (n, slots.SLOTS, width) or not np.isfinite(values).all():
            raise ValueError("Invalid audio prefix")
        if arm == "pq":
            if values.dtype != np.uint8 or np.any(values >= PQ["centers"]):
                raise ValueError("Expected acoustic token bytes")
        elif values.dtype != np.float32:
            raise ValueError("Expected floating point slot values")
    if part != "test" and (
        data["labels"].shape != (n,) or set(data["labels"]) != set(range(len(ps.LABELS)))
    ):
        raise ValueError("Expected all intent classes on source splits")
    if part == "dev" and data["groups"].shape != (n,):
        raise ValueError("Invalid source validation groups")


def read_features(records, speaker, part, keys):
    data = {}
    for name in CFG["arms"]:
        meta = records[name]
        values = slots.retrieve(meta, speaker, part, keys)
        if name != "pq":
            data[name] = values
            continue
        source = slots.source(speaker, part)
        path = ps.ROOT / "slots/pq" / (source + ".npz")
        vocab = ProductVocabulary(**audio.load(path, meta["vocabularies"][source]))
        file = ps.split_file("slots/pq/ids", speaker, part)
        inputs = audio.load(file, meta["artifacts"][speaker][part]["ids"])
        if (
            set(inputs) != {"codes", "keys"}
            or not np.array_equal(inputs["keys"], keys)
            or not np.array_equal(vocab.decode(inputs["codes"]), values)
        ):
            raise ValueError("Decoded content differs from the byte-only prefix")
        data[name] = inputs["codes"]
    return data


def package(speaker, part, render, receipt, records):
    scripts = ps.meta("scripts", speaker, part, receipt["files"])
    if any(set(row) != {"text", "key"} for row in scripts):
        raise ValueError("Extra prompt metadata")
    keys = np.array([row["key"] for row in scripts])
    data = prompts([row["text"] for row in scripts], render)
    data.update(read_features(records, speaker, part, keys))
    if part != "test":
        labels = ps.meta("targets", speaker, part, receipt["files"])
        if [x["key"] for x in labels] != keys.tolist():
            raise ValueError("Source annotation mismatch")
        data["labels"] = np.array([x["label"] for x in labels], dtype=np.int64)
        if part == "dev":
            data["groups"] = np.unique([x["group"] for x in labels], return_inverse=True)[1]
    check(data, part, ps.DATA["splits"][part]["rows"])
    name = f"{speaker}_{part}.npz"
    digest = audio.publish(DEST / name, data)
    return {
        "name": name, "sha": digest, "key_order": ps.sha("".join(keys.tolist())),
        "shapes": {k: list(v.shape) for k, v in data.items()},
    }


def sources():
    return {
        path: ps.committed(Path(path))
        for path in (
            "scripts/v6_prosem_qwen_data.py",
            "src/adaptive_s2s/utterance_tokens.py",
            "src/inkling_duplex/qwen_audio_bridge.py",
            "src/inkling_duplex/qwen_audio_runtime.py",
            "src/inkling_duplex/utterance_bridge.py",
            "src/adaptive_s2s/audio_hnet.py",
        )
    }


def prepare():
    receipt = ps.read("audio")
    digest = ps.digest(ps.receipt("audio"))
    records = {name: slots.record(name, digest) for name in CFG["arms"]}
    manifest = {
        "audio": digest,
        "tokenizer": vocabulary_pins(),
        "code": sources(),
        "vocabularies": records["pq"]["vocabularies"],
        "slots": {arm: ps.digest(ps.ROOT / "slots" / arm / "inputs.json") for arm in CFG["arms"]},
        "inputs": {s: {} for s in ps.SPEAKERS},
    }
    render = renderer()
    if records["pq"]["small"] != records["small"]:
        raise ValueError("Product tokens encode a different model")
    for speaker, part in ps.parts():
        item = package(speaker, part, render, receipt, records)
        manifest["inputs"][speaker][part] = item
        print(speaker, part, item["shapes"]["audio"], item["sha"][:12], flush=True)
    ps.seal("qwen_inputs", manifest)


if __name__ == "__main__":
    prepare()
