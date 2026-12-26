import argparse
import hashlib
import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from scripts.maptask_download import ROOT, WORK, checksum, read_checked
from scripts.maptask_eval import load_records
from scripts.v6_cache import cached, save
from scripts.v6_dialogue_pack import OPTIONS, PROTOCOL, move_prompt

DESIGN = ROOT / "experiments/encoder_v6/turn_text_protocol.json"
SPEC = json.loads(DESIGN.read_bytes())
BASE = WORK / "turn_text"
VIEWS = SPEC["turn_text"]


def prompts(row, history):
    return move_prompt(row, None), move_prompt(row, history)


def check_rows(rows, history, count):
    ids = [r["id"] for r in rows]
    if (ids != history["ids"] or len(set(ids)) != count or len(rows) != count
            or len(history["histories"]) != count):
        raise ValueError("Mismatched dialogue history")


def inventory(part):
    if part not in {"train", "dev"}:
        raise ValueError("Only training and development")
    if (checksum(PROTOCOL) != SPEC["previous"]
            or checksum(DESIGN.with_name("dialogue_dev.json")) != SPEC["prior_readout"]):
        raise ValueError("Previous protocol changed")
    for key, value in SPEC["files"].items():
        if checksum(BASE / key) != value:
            raise ValueError("Changed MiniLM artifact")
    context = ROOT / "experiments/reasoning/maptask_context_inventory.json"
    locked = json.loads(read_checked(context, OPTIONS["history"]))["parts"][part]["sha256"]
    history = json.loads(read_checked(WORK / "context" / f"{part}.json", locked))
    rows = load_records(part, labels=False)
    check_rows(rows, history, SPEC["inputs"][part])
    records = [prompts(r, h) for r, h in zip(rows, history["histories"], strict=True)]
    meta = {"phase": part, "manifest": checksum(WORK / part / "integrity.json"),
            "source": checksum(Path(__file__)), "protocol": checksum(DESIGN),
            "inputs": hashlib.sha256(json.dumps(records).encode()).hexdigest(), "history": locked}
    return [r["id"] for r in rows], records, meta


def pool(states, mask):
    if (states.ndim != 3 or states.shape[0] != 1 or mask.shape != states.shape[:2]
            or not np.isin(mask, [0, 1]).all() or not mask.any()):
        raise ValueError("Expected one masked utterance")
    vector = np.mean(states[0, mask[0] == 1], axis=0)
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or not norm > 1e-10:
        raise ValueError("Invalid turn embedding")
    return vector / norm


def encoder():
    import onnxruntime as ort
    from tokenizers import Tokenizer

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    model = ort.InferenceSession(str(BASE / "model.onnx"), options, providers=["CPUExecutionProvider"])
    tokenize = Tokenizer.from_file(str(BASE / "tokenizer.json"))
    tokenize.no_truncation()
    tokenize.no_padding()

    def encode(text):
        data = tokenize.encode(text)
        if len(data.ids) > SPEC["max_tokens"]:
            raise ValueError("History truncation would remove the current turn")
        arrays = {"input_ids": data.ids, "token_type_ids": data.type_ids, "attention_mask": data.attention_mask}
        feed = {k.name: np.asarray([arrays[k.name]], dtype=np.int64) for k in model.get_inputs()}
        h = model.run(["last_hidden_state"], feed)[0]
        return pool(h, feed["attention_mask"])

    return encode


def embed_batch(pairs, encode):
    shared = lru_cache(maxsize=4096)(encode)
    outputs = np.empty((len(pairs), 2, 384), dtype=np.float32)
    for i, pair in enumerate(pairs):
        if len(pair) != 2:
            raise ValueError("Missing context control")
        for j, text in enumerate(pair):
            outputs[i, j] = shared(text)
    return outputs


def embeddings(part, create=False):
    names, inputs, info = inventory(part)
    path = BASE / f"{part}.npz"
    if not cached(path, info):
        if not create:
            raise ValueError("Missing text embeddings")
        clock = time.perf_counter()
        vectors = embed_batch(inputs, encoder())
        print(part, vectors.shape, round(time.perf_counter() - clock, 2), flush=True)
        save(path, info, {"vectors": vectors})
    with np.load(path) as data:
        vectors = data["vectors"]
    if vectors.shape != (len(inputs), 2, 384) or not np.allclose(np.linalg.norm(vectors, axis=2), 1., atol=1e-5):
        raise ValueError("Unexpected embedding representation")
    return names, vectors


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=["train", "dev"])
    args = parser.parse_args()
    embeddings(args.part, create=True)
