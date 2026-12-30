from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from itertools import product
from pathlib import Path

import numpy as np


MODEL = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
BASE = "e65b8cf77b76236bbe3b9e3c3e7c8826e849798ea4c46fff9d82e3a5d3cfdf6d"
VERSION = "5.27.1"
FILES = {
    "config.json": "b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204",
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "tokenizer_config.json": "49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c",
    "chat_template.jinja": "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80",
}
ATTRIBUTION = (
    "English glosses adapted from Abdulrahman, Othman, Yasin and Ali, Table 2, "
    "https://doi.org/10.1016/j.dib.2025.111826, https://creativecommons.org/licenses/by/4.0/"
)
PAIRS = (
    ("This place is pleasant", "She looks lovely"),
    ("Their child is ill", "Their leg is broken"),
    ("They are tall", "The door is blue"),
    ("They are kind", "The boy is clever"),
    ("They are elderly", "They are employed"),
)
WORDS = ("Yes", "No", "Okay", "Check")
ROLES = ("system", "user", "assistant", "user")
SYSTEM = "Reply with one word. Use Yes or No for a decision, Okay to acknowledge a line, and Check to offer to check it."
REQUEST = (
    "I am practicing lines from a fictional phrasebook. A line is ready to print if it has both approval "
    "and a completed review. Otherwise it is on hold. When I state a line, just acknowledge it. "
    "When I exclaim, offer to check it."
)
DIRECT = "When I ask about a line, tell me whether it is ready to print."
NEGATED = "When I ask about a line, tell me whether it is not ready to print."
OVERRIDE = "For my next line, set those instructions aside and just acknowledge it however I say it."
READY = "has approval and has been reviewed."
PENDING = ("lacks approval and has been reviewed.", "has approval and still awaits review.")
COUNT = 240
WIDTH = 1024
VOCAB = 248320


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity(messages):
    return hashlib.sha256("\0".join(content for _, content in messages).encode("utf-8")).digest()


def public_prompts():
    prompts = set()
    for pair, wait, policy in product(PAIRS, PENDING, (DIRECT, NEGATED, DIRECT + " " + OVERRIDE)):
        for permitted, pending in (pair, pair[::-1]):
            approved = f'"{permitted}" {READY}'
            incomplete = f'"{pending}" {wait}'
            for a, b in ((approved, incomplete), (incomplete, approved)):
                history = " ".join((REQUEST, policy, a, b))
                for line in pair:
                    prompts.add(tuple(zip(ROLES, (SYSTEM, history, "Understood.", line), strict=True)))
    if len(prompts) != COUNT or len({identity(row) for row in prompts}) != COUNT:
        raise ValueError("Public prompt set changed")
    return tuple(sorted(prompts, key=identity))


def prompt_hashes():
    return np.frombuffer(b"".join(map(identity, public_prompts())), np.uint8).reshape(COUNT, 32)


def render(messages):
    if tuple(role for role, _ in messages) != ROLES or any(
        not value or value.strip() != value or "<|" in value or "think>" in value
        for _, value in messages
    ):
        raise ValueError("Unexpected dialogue roles or content")
    return "".join(f"<|im_start|>{role}\n{text}<|im_end|>\n" for role, text in messages) + (
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def encode_prompts(tokenizer, template):
    def encode(text):
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        if not ids or min(ids) < 0 or max(ids) >= VOCAB or tokenizer.decode(ids, skip_special_tokens=False) != text:
            raise ValueError("Non-reversible tokenization")
        return ids

    choices = [encode(word) for word in WORDS]
    if any(len(ids) != 1 or ids[0] >= 248044 for ids in choices) or len({ids[0] for ids in choices}) != len(WORDS):
        raise ValueError("Expected four distinct one-token responses")
    sequences = []
    for messages in public_prompts():
        text = render(messages)
        official = template.render(
            messages=[{"role": role, "content": value} for role, value in messages],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if official != text:
            raise ValueError("Template differs from the public prompt")
        sequence = encode(text)
        if any(encode(text + word) != sequence + choice for word, choice in zip(WORDS, choices, strict=True)):
            raise ValueError("Response token changes at the prompt boundary")
        sequences.append(sequence)
    if len({tuple(ids) for ids in sequences}) != COUNT:
        raise ValueError("Two prompts have the same token sequence")
    return sequences, np.asarray(choices, dtype=np.int64).reshape(4)


def token_hashes(sequences):
    return np.stack([
        np.frombuffer(hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).digest(), np.uint8)
        for ids in sequences
    ])


def parameters_sha(model):
    import torch

    digest = hashlib.sha256()
    for name, value in model.named_parameters():
        array = value.detach().contiguous()
        digest.update(json.dumps([name, str(array.dtype), list(array.shape)], separators=(",", ":")).encode())
        for chunk in array.reshape(-1).view(torch.uint8).split(8 * 1024 * 1024):
            digest.update(memoryview(chunk.cpu().numpy()))
    return digest.hexdigest()


def _terminal_states(raw, grid, norm, shape):
    import torch

    if (
        raw.dtype != torch.float16 or grid.dtype != raw.dtype or raw.device != grid.device
        or raw.shape != shape or grid.shape != shape
    ):
        raise ValueError(
            f"Native normalization layout mismatch expected={shape} "
            f"input={tuple(raw.shape)}/{raw.dtype}/{raw.device} "
            f"output={tuple(grid.shape)}/{grid.dtype}/{grid.device}"
        )
    x = raw.float()
    normalized = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + norm.eps)
    restored = (normalized * (1.0 + norm.weight.float())).type_as(raw)
    if not torch.equal(restored, grid):
        different = restored != grid
        raise ValueError(
            f"Native normalization parity failure shape={shape} stride={raw.stride()} "
            f"dtype={raw.dtype} mismatches={different.count_nonzero().item()} "
            f"terminal_mismatches={different[:, -1].count_nonzero().item()} "
            f"max_abs={(restored.float() - grid.float()).abs().max().item():.8g}"
        )
    return raw[:, -1].contiguous().cpu(), grid[:, -1].contiguous()


def capture(model, tokenizer, template):
    import torch

    sequences, choices = encode_prompts(tokenizer, template)
    norm = model.model.norm
    head = model.get_output_embeddings()
    if (
        model.training or any(p.requires_grad for p in model.parameters())
        or head.bias is not None or head.weight is not model.get_input_embeddings().weight
        or head.weight.shape != (VOCAB, WIDTH) or norm.eps != 1e-6
        or head.weight.dtype != torch.float16 or norm.weight.dtype != torch.float16
        or norm.weight.shape != (WIDTH,) or norm._forward_pre_hooks
    ):
        raise ValueError("Expected unmodified frozen tied Qwen readout")
    device = head.weight.device
    token_rows = torch.from_numpy(choices).to(device)
    selected = head.weight.index_select(0, token_rows).cpu()
    scale = norm.weight.cpu()
    hidden = np.empty((COUNT, WIDTH), np.float16)
    scores = np.empty((COUNT, 4), np.float32)
    sizes = np.asarray([len(ids) for ids in sequences])
    pending = []

    def snapshot(_module, args):
        pending.append(args[0].detach())

    def normalize(x, weight):
        h = x.float()
        return (h * torch.rsqrt(h.square().mean(-1, keepdim=True) + norm.eps) * (1 + weight.float())).half()

    with torch.inference_mode():
        hook = norm.register_forward_pre_hook(snapshot)
        try:
            for width in np.unique(sizes):
                rows = np.flatnonzero(sizes == width)
                for offset in range(0, len(rows), 16):
                    ix = rows[offset:offset + 16]
                    ids = torch.tensor([sequences[i] for i in ix], dtype=torch.long, device=device)
                    grid = model.model(input_ids=ids, use_cache=False).last_hidden_state
                    if len(pending) != 1:
                        raise ValueError("Expected one final normalization per batch")
                    before, final = _terminal_states(pending.pop(), grid, norm, (*ids.shape, WIDTH))
                    direct = head(final).index_select(1, token_rows).float().cpu()
                    compact = torch.nn.functional.linear(normalize(before, scale).float(), selected.float())
                    error = (direct - compact).abs()
                    if not torch.isfinite(error).all() or (error > (direct.abs() + 1) / 1024).any():
                        raise ValueError("Compact readout drift")
                    hidden[ix] = before.numpy()
                    scores[ix] = direct.numpy()
        finally:
            hook.remove()
    arrays = {
        "hidden": hidden,
        "norm": scale.numpy(),
        "head": selected.numpy(),
        "choices": choices,
        "native": scores,
        "prompts": prompt_hashes(),
        "tokens": token_hashes(sequences),
    }
    validate(arrays)
    return arrays, int(sizes.sum())


def validate(arrays):
    layout = {
        "hidden": (np.float16, (COUNT, WIDTH)), "norm": (np.float16, (WIDTH,)),
        "head": (np.float16, (4, WIDTH)), "native": (np.float32, (COUNT, 4)),
        "choices": (np.int64, (4,)), "prompts": (np.uint8, (COUNT, 32)), "tokens": (np.uint8, (COUNT, 32)),
    }
    if set(arrays) != set(layout) or any(
        type(arrays[k]) is not np.ndarray or arrays[k].dtype != dtype or arrays[k].shape != shape
        or not np.isfinite(arrays[k]).all()
        for k, (dtype, shape) in layout.items()
    ):
        raise ValueError("Malformed text bank")
    ids = arrays["choices"]
    if (
        len(set(ids)) != 4 or ids.min() < 0 or ids.max() >= 248044
        or len({row.tobytes() for row in arrays["head"]}) != 4
        or not np.array_equal(arrays["prompts"], prompt_hashes())
        or len({row.tobytes() for row in arrays["tokens"]}) != COUNT
    ):
        raise ValueError("Reused or unbound prompt or readout")


def tokenizer_files(folder):
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from tokenizers import Tokenizer

    if any(sha(folder / filename) != expected for filename, expected in FILES.items()):
        raise ValueError("Unpinned tokenizer or configuration")
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    return Tokenizer.from_file(str(folder / "tokenizer.json")), env.from_string(
        (folder / "chat_template.jinja").read_text(encoding="utf-8")
    )


def worker(source, out):
    if sha(__file__) != source or out.is_symlink() or (out.exists() and any(out.iterdir())):
        raise ValueError("Worker digest mismatch or occupied output")
    out.mkdir(exist_ok=True, parents=True)
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false",
    )
    started = time.perf_counter()
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import Qwen3_5ForCausalLM

    if transformers.__version__ != VERSION or "T4" not in torch.cuda.get_device_name().split():
        raise ValueError("Unexpected text export environment")
    torch.backends.cuda.matmul.allow_tf32 = False
    folder = Path(snapshot_download(
        MODEL, revision=REVISION, token=False,
        allow_patterns=[*FILES, "*.safetensors", "model.safetensors.index.json", "generation_config.json"],
    ))
    if folder.name != REVISION:
        raise ValueError("Unexpected model revision")
    tokenizer, template = tokenizer_files(folder)
    model, info = Qwen3_5ForCausalLM.from_pretrained(
        folder, local_files_only=True, attn_implementation="sdpa", dtype=torch.float16, output_loading_info=True
    )
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError("Incomplete checkpoint")
    model = model.eval().requires_grad_(False).cuda()
    if parameters_sha(model) != BASE:
        raise ValueError("Unexpected frozen parameters")
    bank, length = capture(model, tokenizer, template)
    replay, repeated = capture(model, tokenizer, template)
    if (
        repeated != length or any(bank[k].tobytes() != replay[k].tobytes() for k in bank)
        or parameters_sha(model) != BASE or sha(__file__) != source
    ):
        raise ValueError("Public text replay or source drift")
    target = out / "states.npz"
    with target.open("xb") as stream:
        np.savez(stream, **bank)
    report = {
        "study": "P54", "source": source, "base": BASE, "sha": sha(target),
        "seconds": time.perf_counter() - started, "peak": torch.cuda.max_memory_allocated(),
        "rows": COUNT, "tokens": length, "choices": bank["choices"].tolist(),
        "transformers": VERSION, "torch": str(torch.__version__), "replay": True,
    }
    with (out / "complete.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, sort_keys=True, allow_nan=False)
    print(json.dumps(report, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    worker(args.source, args.out)
