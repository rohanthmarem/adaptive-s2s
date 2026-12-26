import json
from functools import lru_cache

import numpy as np

from scripts.maptask_download import ROOT, WORK, checksum
from scripts.maptask_eval import load_records, match

PLAN_PATH = ROOT / "experiments/encoder_v6/qwen_plan.json"
PLAN = json.loads(PLAN_PATH.read_bytes())
DEST = WORK / "qwen"
TOKENIZER = ROOT / "out/encoder_v6/qwen/0.8B" / PLAN["revision"]


def encode_rows(part, rows, values, lengths, render):
    if (
        part not in PLAN["splits"]
        or lengths.shape != (len(rows),)
        or not len(rows)
        or not np.issubdtype(lengths.dtype, np.integer)
        or np.any(lengths < 1)
        or values.shape != (lengths.sum(), PLAN["chunk_width"])
        or not np.isfinite(values).all()
    ):
        raise ValueError("Unexpected audio chunks")
    data = {}
    if part == "train":
        keep = np.array([r["target"] is not None for r in rows])
        rows = [r for r, used in zip(rows, keep, strict=True) if used]
        values = values[np.repeat(keep, lengths)]
        lengths = lengths[keep]
        index = {r["id"]: k for k, r in enumerate(rows)}
        if len(index) != len(rows) or {r["target"] for r in rows} != {0, 1}:
            raise ValueError("Expected distinct records and both targets")
        data["labels"] = np.array([r["target"] for r in rows], dtype="i")
        data["pairs"] = np.array(
            [(index[a], index[b]) for a, b in match(rows)], dtype="i"
        ).reshape(-1, 2)
    elif any(
        {"act", "target", "next_act", "next_reply", "next_status"}.intersection(r)
        for r in rows
    ):
        raise ValueError("Outcomes in blinded rows")

    def pad(prompts):
        result = np.full((len(rows), max(map(len, prompts))), PLAN["pad"], dtype="i")
        for i, ids in enumerate(prompts):
            result[i, : len(ids)] = ids
        return result

    slots = PLAN["audio_start_pad_end"][1]
    for mode in ("audio", "text"):
        prompts = []
        for r, n in zip(rows, lengths, strict=True):
            count = int(n) if mode == "audio" else 0
            ids = render(PLAN["roles"][r["role"]] + "\n" + r["text"], count)
            if ids.count(slots) != count or PLAN["pad"] in ids or not ids:
                raise ValueError("Invalid audio slots or padding")
            prompts.append(ids)
        data[f"{mode}_ids"] = pad(prompts)
    return {**data, "lengths": lengths, "values": values}


def tokenizer_renderer():
    from transformers import AutoTokenizer

    from inkling_duplex.qwen_audio_bridge import resolve_audio_token_ids
    from inkling_duplex.qwen_audio_runtime import render_audio_prompt

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    audio = resolve_audio_token_ids(tokenizer)
    if (
        list(audio) != PLAN["audio_start_pad_end"]
        or tokenizer.pad_token_id != PLAN["pad"]
    ):
        raise ValueError("Unexpected Qwen checkpoint")

    @lru_cache(maxsize=16384)
    def render(text, count):
        return render_audio_prompt(
            tokenizer,
            system_prompt=PLAN["system_prompt"],
            history=[],
            user_text=text,
            num_audio_tokens=count,
            audio_ids=audio,
        )

    probe = render("Giver\nright", 2)
    for label, token in zip("AB", PLAN["choices"], strict=True):
        if tokenizer.encode(
            tokenizer.decode(probe) + label, add_special_tokens=False
        ) != probe + [token]:
            raise ValueError("Unexpected decision token")
    return render


def prepare():
    from scripts.v6_map_chunks import chunks, read

    DEST.mkdir(parents=True, exist_ok=True)
    render = tokenizer_renderer()
    manifest = {"protocol": checksum(PLAN_PATH), "inputs": {}, "tokenizer": {}}
    for name in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
    ):
        manifest["tokenizer"][name] = checksum(TOKENIZER / name)
    for part in PLAN["splits"]:
        rows = load_records(part, labels=part == "train")
        x, lengths = read(part, "alpha157", [r["id"] for r in rows])
        data = encode_rows(part, rows, x, lengths, render)
        dest = DEST / f"{part}.npz"
        np.savez_compressed(dest, **data)
        manifest["inputs"][part] = {
            "index": checksum(WORK / part / "integrity.json"),
            "chunks": checksum(chunks(part, "alpha157")),
            "packed": checksum(dest),
            "shapes": {k: list(v.shape) for k, v in data.items()},
        }
        print(part, manifest["inputs"][part]["shapes"], flush=True)
        del x, rows, data
    (DEST / "inputs.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    prepare()
