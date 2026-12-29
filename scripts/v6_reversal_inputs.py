import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from scripts import v6_reversal_data as data
from scripts.v6_cache import digest
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed, write_once

PLAN = Path("experiments/encoder_v6/reversal_plan.json")
INPUTS = PLAN.with_name("reversal_inputs.json")
ROOT = Path("out/encoder_v6/reversal")
LOCK = PLAN.with_name("qwen_lock.json")
PROBE = (
    ("system", "Use one short sentence."),
    ("user", "Remind me of cabin 413."),
    ("assistant", "Okay."),
    ("user", "[Private delivery: sad]\nWhat's next?"),
)
TEXT = "674914580a9c74e4b0031003c75f7faf6bc91e81bcad441ca85695938407dfab"
TOKENS = "7ac33fe45112c53330123ce0bb06ff7d900c31559d50e2efbe14d28b52b7b437"


def hash_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def render(parts):
    if tuple(k for k, _ in parts) != tuple(k for k, _ in PROBE) or any(
        not text or text.strip() != text or "<|" in text or "think>" in text for _, text in parts
    ):
        raise ValueError("Unsupported conversation layout")
    return (
        "".join(f"<|im_start|>{role}\n{text}<|im_end|>\n" for role, text in parts)
        + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def assets():
    plan = committed(PLAN)
    core = Path(plan["core"])
    if (
        committed(core)["backbone"] != plan["backbone"]
        or plan["version"] != 1
        or plan["study"] != "reversal_speech_policy"
    ):
        raise ValueError("Expected pinned decoder and reversal protocol")
    files = committed(LOCK)["inputs"]["tokenizer"]
    folder = Path("out/encoder_v6/qwen/0.8B") / plan["backbone"]["revision"]
    if set(files) != {
        "config.json",
        "chat_template.jinja",
        "tokenizer.json",
        "tokenizer_config.json",
    } or any((folder / k).is_symlink() or digest(folder / k) != v for k, v in files.items()):
        raise ValueError("Tokenizer mismatch")
    return (
        files,
        folder,
        {
            str(k): sha(k)
            for k in (
                PLAN,
                LOCK,
                core,
                Path("scripts/v6_reversal_inputs.py"),
                Path("scripts/v6_reversal_data.py"),
            )
        },
    )


def tokenizer():
    from tokenizers import Tokenizer

    _, folder, _ = assets()
    t = Tokenizer.from_file(str(folder / "tokenizer.json"))
    if (
        hash_text(render(PROBE)) != TEXT
        or hash_text(json.dumps(t.encode(render(PROBE), add_special_tokens=False).ids)) != TOKENS
        or [t.token_to_id(k) for k in ("<|im_end|>", "<|endoftext|>")] != [248046, 248044]
    ):
        raise ValueError("Non-thinking reference prompt mismatch")
    return t


def asset(path, data, build):
    if path.is_symlink() or (not build and not path.is_file()):
        raise ValueError("Missing or redirected training inputs")
    if build and not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as f:
            np.savez(f, **data)
    with np.load(path, allow_pickle=False) as z:
        if sorted(z.files) != sorted(data) or any(
            z[k].dtype != v.dtype or not np.array_equal(z[k], v) for k, v in data.items()
        ):
            raise ValueError("Changed reversal inputs")
    return digest(path)


def tables(build):
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    files, folder, pins = assets()
    tmpl = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(
        (folder / "chat_template.jinja").read_text()
    )
    t = tokenizer()

    def encode(text):
        ids = t.encode(text, add_special_tokens=False).ids
        if t.decode(ids, skip_special_tokens=False) != text:
            raise ValueError("Failed lossless vocabulary roundtrip")
        return ids

    def prompt(parts):
        expected = tmpl.render(
            messages=[{"role": k, "content": v} for k, v in parts],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if render(parts) != expected:
            raise ValueError("Private cue escaped template")
        return encode(expected)

    receipt = {"sources": pins, "tokenizer": files, "template": TEXT, "probe": TOKENS, "inputs": {}}
    for split in ("train", "dev"):
        arrays = data.pack(split, prompt, encode if split == "train" else None)
        receipt["inputs"][split] = {
            "sha": asset(ROOT / (split + ".npz"), arrays, build),
            "layout": {
                k: {
                    "shape": list(v.shape),
                    "dtype": str(v.dtype),
                    "tokens": int((v >= 0).sum()),
                    "longest": int((v >= 0).sum(-1).max()),
                }
                for k, v in arrays.items()
                if k != "preference"
            },
        }
    return receipt


def frozen():
    files, _, pins = assets()
    proof = committed(INPUTS)
    if (
        proof["sources"] != pins
        or proof["tokenizer"] != files
        or proof["template"] != TEXT
        or proof["probe"] != TOKENS
        or set(proof["inputs"]) != {"train", "dev"}
        or any(
            (ROOT / (k + ".npz")).is_symlink() or digest(ROOT / (k + ".npz")) != v["sha"]
            for k, v in proof["inputs"].items()
        )
    ):
        raise ValueError("Invalid input evidence")
    return proof


if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    proof = tables(args.build)
    if args.build:
        write_once(INPUTS, proof)
    elif frozen() != proof:
        raise ValueError("Changed input replay")
    print(
        digest(INPUTS),
        {k: {a: t["longest"] for a, t in v["layout"].items()} for k, v in proof["inputs"].items()},
    )
