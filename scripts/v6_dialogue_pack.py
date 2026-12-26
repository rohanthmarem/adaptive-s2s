import json
from functools import lru_cache

import numpy as np

from scripts.maptask_download import ROOT, WORK, checksum, read_checked
from scripts.maptask_eval import load_records, match
from scripts.v6_qwen_prepare import DEST as BINARY
from scripts.v6_qwen_prepare import PLAN, TOKENIZER

FOLDER = ROOT / "experiments/encoder_v6"
PROTOCOL = FOLDER / "dialogue_protocol.json"
OPTIONS = json.loads(PROTOCOL.read_bytes())
DEST = WORK / "dialogue"
LOCK = json.loads(read_checked(FOLDER / "qwen_lock.json", OPTIONS["prior"]))
WARM = BINARY / "studies" / LOCK["receipt"]["job"] / "projector3.pt"


def move_prompt(row, previous):
    title = PLAN["roles"][row["role"]]
    current = f'{title} now: {row["text"]}'
    if previous is None:
        return current
    partner = PLAN["roles"]["g" if row["role"] == "f" else "f"]
    prior = []
    for name, participant in (("self", title), ("partner", partner)):
        channel = previous[name]
        if channel["text"]:
            prior.append((channel["silence"], f'{participant}: {channel["text"]}'))
    return "\n".join([*(text for _, text in sorted(prior, reverse=True)), current])


def make_inputs(part, rows, histories, values, lengths, render, donor=None):
    n = len(rows)
    ids = {r["id"]: i for i, r in enumerate(rows)}
    if (part not in {"train", "dev"} or n != len(ids) or len(histories) != n or not n
            or lengths.shape != (n,) or not np.issubdtype(lengths.dtype, np.integer)
            or lengths.min() < 1 or values.shape != (lengths.sum(), PLAN["chunk_width"])
            or not np.isfinite(values).all()):
        raise ValueError("Invalid dialogue input")
    pack = {"values": values, "lengths": lengths}

    def prompts(context, counts):
        encoded = []
        token = PLAN["audio_start_pad_end"][1]
        for i, (r, size) in enumerate(zip(rows, counts, strict=True)):
            prompt = move_prompt(r, histories[i] if context else None)
            seq = render(prompt, int(size))
            if not seq or seq.count(token) != size or PLAN["pad"] in seq:
                raise ValueError("Invalid number of audio placeholders")
            encoded.append(seq)
        result = np.full((n, max(map(len, encoded))), PLAN["pad"], dtype="i")
        for i, seq in enumerate(encoded):
            result[i, :len(seq)] = seq
        return result

    if part == "train":
        labels = [{1: 0, 0: 1, None: 2}[r["target"]] for r in rows]
        selected = [(ids[a], ids[b]) for a, b in match(rows)]
        if set(labels) != {0, 1, 2} or not selected:
            raise ValueError("Missing open classes or training pairs")
        pack.update(classes=np.array(labels, dtype="i"), pairs=np.array(selected, dtype="i"))
    else:
        if any({"act", "target", "next_act", "next_reply", "next_status"} & r.keys() for r in rows):
            raise ValueError("Outcomes in development inputs")
        if donor is None or not np.issubdtype(donor.dtype, np.integer) or not np.array_equal(
            np.sort(donor), np.arange(n)
        ):
            raise ValueError("Invalid audio permutation")
        for i, j in enumerate(donor):
            if any(rows[i][field] != rows[j][field] for field in ("role", "text")):
                raise ValueError("Permutation changed the current speaker role or text")
        pack.update(donor=donor, swapped=prompts(True, lengths[donor]), no_prior=prompts(False, lengths))
    pack.update(audio_ids=prompts(True, lengths), text_ids=prompts(True, np.zeros(n, dtype="i")))
    return pack


def renderer():
    from transformers import AutoTokenizer

    from inkling_duplex.qwen_audio_bridge import resolve_audio_token_ids
    from inkling_duplex.qwen_audio_runtime import render_audio_prompt

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    audio = resolve_audio_token_ids(tokenizer)
    if list(audio) != PLAN["audio_start_pad_end"] or tokenizer.pad_token_id != PLAN["pad"]:
        raise ValueError("Unexpected tokenizer")

    @lru_cache(maxsize=4096)
    def render(text, count):
        return render_audio_prompt(tokenizer, system_prompt=OPTIONS["prompt"], history=[],
                                   user_text=text, num_audio_tokens=count, audio_ids=audio)

    probe = render("Follower now: right", 2)
    for label, token in zip("ABC", OPTIONS["choices"], strict=True):
        if tokenizer.encode(tokenizer.decode(probe) + label, add_special_tokens=False) != probe + [token]:
            raise ValueError("Unexpected choice tokens")
    return render


def prepare():
    from adaptive_s2s.map_bridge import exchange
    from scripts.v6_map_chunks import chunks, read

    previous = LOCK["inputs"]
    context = ROOT / "experiments/reasoning/maptask_context_inventory.json"
    source = json.loads(read_checked(context, OPTIONS["history"]))
    render = renderer()
    manifest = {"protocol": checksum(PROTOCOL), "tokenizer": previous["tokenizer"], "inputs": {},
                "projector": LOCK["receipt"]["outputs"][WARM.name]}
    if (manifest["projector"] != checksum(WARM) or LOCK["selected"] != 3
            or checksum(ROOT / "scripts/v6_qwen_gpu.py") != OPTIONS["reference_code"]
            or any(checksum(TOKENIZER / name) != digest for name, digest in previous["tokenizer"].items())):
        raise ValueError("Binary bridge initialization changed")
    DEST.mkdir(parents=True, exist_ok=True)
    for part in ("train", "dev"):
        inventory = previous["inputs"][part]
        if (checksum(WORK / part / "integrity.json") != inventory["index"]
                or checksum(chunks(part, "alpha157")) != inventory["chunks"]):
            raise ValueError("Unexpected source recordings or chunk inventory")
        raw = WORK / "context" / f"{part}.json"
        history = json.loads(read_checked(raw, source["parts"][part]["sha256"]))
        rows = load_records(part, labels=part == "train")
        if history["ids"] != [r["id"] for r in rows]:
            raise ValueError("Missing prior conversation")
        values, lengths = read(part, "alpha157", history["ids"])
        donor = exchange(rows, OPTIONS["seed"]) if part == "dev" else None
        pack = make_inputs(part, rows, history["histories"], values, lengths, render, donor)
        path = DEST / f"{part}.npz"
        np.savez_compressed(path, **pack)
        entry = {"index": inventory["index"], "chunks": inventory["chunks"], "history": checksum(raw),
                 "packed": checksum(path), "shapes": {k: list(v.shape) for k, v in pack.items()}}
        if donor is not None:
            entry["changed"] = int(np.sum(donor != np.arange(len(rows))))
        manifest["inputs"][part] = entry
        print(part, entry["shapes"], flush=True)
        del values, rows, history, pack
    (DEST / "inputs.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    prepare()
