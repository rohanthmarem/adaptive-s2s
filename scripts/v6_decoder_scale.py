import argparse
import hashlib
import json
import shutil
import urllib.request
from functools import partial
from pathlib import Path

import numpy as np

from scripts import v6_prosem as ps
from scripts import v6_prosem_audio as audio
from scripts import v6_prosem_qwen_data as qd
from scripts import v6_reply_corpus as corpus
from scripts import v6_reply_data as data

ROOT = corpus.ROOT / "decoder_scale"
DESIGN = ps.RESULTS / "decoder_scale_plan.json"
PLAN = json.loads(DESIGN.read_bytes())
MODEL = PLAN["backbone"]
PINS = {
    "config.json": "d0883072e01861ed0b2d47be3c16c36a8e81c224c7ffaa310c6558fb3f932b05",
    "tokenizer_config.json": "316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8",
    "chat_template.jinja": "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
    "model.safetensors.index.json": "26d3539b516be613f39563617cb9d33b3f83d401298125be392c80cefb8f7fe5",
}


def receipt(key):
    name = "decoder_scale_" + key
    if name not in PLAN["outputs"]:
        raise ValueError("Unknown decoder comparison stage")
    return ps.RESULTS / (name + ".json")


def read(key):
    path = receipt(key)
    record = ps.checked(path, ps.committed(path))
    if record["design"] != ps.committed(DESIGN):
        raise ValueError("Changed decoder comparison")
    return record


def seal(key, record):
    ps.write_json(receipt(key), record | {"design": ps.committed(DESIGN)})


def base():
    ps.committed(DESIGN)
    for key, expected in PLAN["base"].items():
        if ps.committed(ps.RESULTS / (key + ".json")) != expected:
            raise ValueError("Changed baseline for decoder comparison")
    return corpus.read("inputs")


def tokenizer_path():
    destination = ROOT / "tokenizer"
    destination.mkdir(exist_ok=True, parents=True)
    for name, digest in PINS.items():
        path = destination / name
        if not path.exists():
            url = f"https://huggingface.co/{MODEL['model']}/resolve/{MODEL['revision']}/{name}"
            with urllib.request.urlopen(url, timeout=10) as stream:
                raw = stream.read(4_000_001)
            if len(raw) > 4_000_000 or hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError("Unexpected 9B model metadata")
            with path.open("xb") as handle:
                handle.write(raw)
        if path.is_symlink() or ps.digest(path) != digest:
            raise ValueError("Changed local 9B metadata")
    source = qd.TOKENIZER / "tokenizer.json"
    target = destination / source.name
    if ps.digest(source) != MODEL["tokenizer_sha256"]:
        raise ValueError("9B and 0.8B tokenizers have different hashes")
    if not target.exists():
        shutil.copyfile(source, target)
    if target.is_symlink() or ps.digest(target) != MODEL["tokenizer_sha256"]:
        raise ValueError("Changed target tokenizer")
    return destination


def ids(batch, size):
    values = set()
    for name, array in batch.items():
        if name == "pairs":
            continue
        if (
            array.dtype.kind not in "iu"
            or array.ndim not in (2, 3)
            or not array.size
            or array.min() < 0
            or array.max() >= size
        ):
            raise ValueError("Invalid token IDs")
        values.update(np.unique(array).tolist())
    if not values:
        raise ValueError("Empty tokenizer evidence")
    return values


def same_pieces(left, right, indices):
    pieces = {}
    seen = set()
    for index in sorted(indices):
        value = left.convert_ids_to_tokens(index)
        if (
            not isinstance(value, str)
            or value in seen
            or value != right.convert_ids_to_tokens(index)
        ):
            raise ValueError("Mismatched vocabulary item")
        pieces[index] = value
        seen.add(value)
    return corpus.fingerprint(pieces)


def compare(left, right):
    if left.keys() != right.keys():
        raise ValueError("Different text and acoustic prompt fields")
    counts = {}
    for key, old in left.items():
        new = right[key]
        if new.shape != old.shape or new.dtype != old.dtype:
            raise ValueError("Changed token panel structure")
        if key == "pairs":
            if not np.array_equal(old, new):
                raise ValueError("Changed reply pairing")
            continue
        changed = (old != new).reshape(len(old), -1).any(1)
        counts[key] = {"rows": len(old), "changed": int(changed.sum())}
    return counts


def render_large(vocab, stops):
    from inkling_duplex.qwen_audio_bridge import resolve_audio_token_ids
    from inkling_duplex.qwen_audio_runtime import render_audio_prompt

    markers = resolve_audio_token_ids(vocab)
    values = [vocab.convert_tokens_to_ids(s) for s in corpus.PLAN["decoding"]["stopping"]]
    if (
        list(markers) != data.FROZEN["audio_start_pad_end"]
        or values != stops
        or vocab.pad_token_id != data.FROZEN["pad"]
    ):
        raise ValueError("Incompatible stopping, slot or padding IDs")
    return partial(render_audio_prompt, vocab, audio_ids=markers), partial(
        vocab.encode, add_special_tokens=False
    )


def verify():
    import transformers

    stamp = base()
    if transformers.__version__ != MODEL["libraries"]["transformers"]:
        raise ValueError("Changed tokenizer implementation")
    old = transformers.AutoTokenizer.from_pretrained(qd.TOKENIZER, local_files_only=True)
    new = transformers.AutoTokenizer.from_pretrained(tokenizer_path(), local_files_only=True)
    render, encode, stops = data.tokenizer()
    if stops != stamp["stops"] or stamp["tokenizer"] != qd.vocabulary_pins():
        raise ValueError("Changed base tokenizer")
    large_render, large_encode = render_large(new, stops)
    used = set(stops)
    summary = {}
    for part, panel in corpus.panels().items():
        record = stamp["inputs"][part]
        if corpus.fingerprint(panel) != record["order"]:
            raise ValueError("Changed panel")
        item = record["data"]["language"]
        expected = audio.load(corpus.ROOT / "inputs" / item["file"], item["sha"])
        counts = (expected["audio"] == data.FROZEN["audio_start_pad_end"][1]).sum(1)
        if len(counts) != corpus.PLAN["cohort"][part]["clips"] or counts.sum() != record["slots"]:
            raise ValueError("Changed slot counts")
        baseline = data.language(panel, counts, render, encode, stops[0], part == "test")
        native = data.language(panel, counts, large_render, large_encode, stops[0], part == "test")
        replay = compare(expected, baseline)
        if any(r["changed"] for r in replay.values()):
            raise ValueError("Original prompt IDs do not replay")
        used.update(ids(expected, MODEL["vocabulary"]))
        summary[part] = {
            "baseline": replay,
            "native": compare(expected, native),
            "sha256": item["sha"],
        }
    pieces = same_pieces(old, new, used)
    record = {
        "tokenizer": MODEL["tokenizer_sha256"],
        "metadata": PINS,
        "transformers": transformers.__version__,
        "id_count": len(used),
        "token_pieces": pieces,
        "stops": stops,
        "splits": summary,
        "audit": ps.committed(Path("scripts/v6_decoder_scale.py")),
    }
    seal("tokens", record)
    print(len(used), pieces, flush=True)
    for key, counts in summary.items():
        print(key, counts["native"], flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser().parse_args()
    verify()
