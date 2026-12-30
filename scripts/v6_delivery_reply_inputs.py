import hashlib
import io
import json
from pathlib import Path

import numpy as np

from scripts import v6_delivery_reply_gpu as gpu
from scripts.v6_prosem import committed


BASE = Path("experiments/decode/delivery_reply")
PLAN = BASE / "plan.json"
INPUTS = BASE / "inputs.json"
PRED = BASE / "predictions.json"
SCORE = BASE / "result.json"
P49 = Path("experiments/encoder_v6/tone_memory_inputs.json")
LOCK = P49.with_name("qwen_lock.json")
WORK = Path("out/decode/delivery_reply")
PACKET = WORK / "prompts.npy"
PANELS = {"p45": 42, "novel": 168}
PATHS = ("direct", "permission", "unhinted")
FILES = (
    "scripts/run_v6_delivery_reply.py", "scripts/v6_delivery_reply_gpu.py",
    "scripts/v6_delivery_reply_inputs.py", "scripts/v6_delivery_reply_judge.py",
    "scripts/v6_delivery_reply_score.py", "tests/test_v6_delivery_reply.py",
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def expect(value, message):
    if not value:
        raise ValueError(message)


def local(path):
    expect(path.resolve() == path.absolute(), f"Redirected path {path.name}")
    return path


def read(path):
    def distinct(pairs):
        result = dict(pairs)
        expect(len(pairs) == len(result), f"Duplicate field in {path.name}")
        return result

    obj = json.loads(local(path).read_bytes(), object_pairs_hook=distinct)
    json.dumps(obj, allow_nan=False)
    return obj


def write(path, obj):
    payload = json.dumps(obj, sort_keys=True, allow_nan=False, indent=2) + "\n"
    with local(path).open("x", encoding="utf-8") as stream:
        stream.write(payload)


def registered():
    expect(committed(local(PLAN)) == gpu.PROTOCOL, "Commit the original D43 plan")
    plan = read(PLAN)
    generation = plan["generation"]
    expect(
        generation["revision"] == gpu.REVISION and generation["weights"] == gpu.BACKBONE
        and generation["config"] == gpu.CONFIG and generation["transformers"] == gpu.VERSION
        and generation["shape"] == [gpu.ROWS, gpu.WIDTH] and generation["batch"] == gpu.BATCH
        and generation["cap_including_stop"] == gpu.CAP and generation["stops"] == list(gpu.STOPS)
        and plan["population"]["distinct"] == list(PANELS.values())
        and plan["population"]["P49_text_tables"] == list(PANELS), "D43 method changed",
    )
    for path, pin in plan["pins"].items():
        expect(committed(local(Path(path))) == pin, f"D43 dependency changed at {path}")
    code = {path: committed(local(Path(path))) for path in FILES}
    return plan, code


def tokenizer():
    from tokenizers import Tokenizer

    lock = read(LOCK)["inputs"]["tokenizer"]
    path = Path("out/encoder_v6/qwen/0.8B") / gpu.REVISION / "tokenizer.json"
    expect(gpu.sha(path) == lock[path.name] and lock["config.json"] == gpu.CONFIG, "Changed Qwen assets")
    codec = Tokenizer.from_file(str(path))
    ids = tuple(codec.token_to_id(k) for k in ("<|im_end|>", "<|endoftext|>"))
    expect(ids == gpu.STOPS, "Changed Qwen stops")
    return codec


def blind_tables():
    proof = read(P49)
    result = {}
    for name, count in PANELS.items():
        path = Path("out/encoder_v6/tone_memory_inputs") / f"{name}.npz"
        info = proof["tables"][name]
        expect(gpu.sha(path) == info["sha"], "Changed P49 blind ID matrix")
        with np.load(path, allow_pickle=False) as f:
            expect(sorted(f.files) == ["current", "ids", "prior"], "Unexpected P49 data fields")
            ids = f["ids"]
        sizes = gpu.lengths(ids, 192, count)
        expect(
            (count, sizes.sum(), sizes.max()) == (info["rows"], info["tokens"], info["longest"]),
            "Changed P49 text population",
        )
        result[name] = ids
    return result


def append(text, instruction):
    expect(
        text.startswith("<|im_start|>system\n") and text.endswith(SUFFIX)
        and text.count("<|im_start|>") == 5 and text.count("<|im_end|>") == 4
        and text.count("<|im_start|>user\n") == 2 and "[Private" not in text
        and "<|" not in instruction and "think>" not in instruction,
        "Unregistered blind Qwen conversation",
    )
    return text.removesuffix(SUFFIX) + instruction + SUFFIX


def encode(codec, text):
    ids = codec.encode(text, add_special_tokens=False).ids
    expect(
        0 < len(ids) <= gpu.WIDTH and codec.decode(ids, skip_special_tokens=False) == text,
        "Lossy or over-budget prompt",
    )
    return ids


def expand(tables, codec, config):
    expect(tuple(tables) == tuple(PANELS) and tuple(config["instructions"]) == PATHS, "Changed D43 cells")
    paths = []
    for name, n in PANELS.items():
        base = tables[name]
        sizes = gpu.lengths(base, 192, n)
        for i, size in enumerate(sizes):
            original = base[i, :size].tolist()
            text = codec.decode(original, skip_special_tokens=False)
            expect(encode(codec, text) == original, "Noncanonical P49 text IDs")
            for j, key in enumerate(PATHS):
                rendered = append(text, config["common"] + config["instructions"][key])
                order = hashlib.sha256(rendered.encode("utf-8")).digest()
                paths.append((order, name, i, j, encode(codec, rendered)))
    expect(len(paths) == gpu.ROWS == len({p[0] for p in paths}), "Repeated or missing D43 prompt")
    positions = {k: np.full((n, len(PATHS)), -1, np.int64) for k, n in PANELS.items()}
    prompts = np.full((gpu.ROWS, gpu.WIDTH), -1, np.int64)
    for index, (_, name, i, j, ids) in enumerate(sorted(paths)):
        prompts[index, :len(ids)] = ids
        positions[name][i, j] = index
    expect(
        np.array_equal(np.sort(np.concatenate(list(positions.values()), axis=0).ravel()), np.arange(gpu.ROWS)),
        "Invalid path bijection",
    )
    gpu.validate_prompts(prompts)
    return prompts, positions


def build(create=False):
    plan, code = registered()
    tables = blind_tables()
    codec = tokenizer()
    prompts, positions = expand(tables, codec, plan["generation"])
    sizes = gpu.validate_prompts(prompts)
    stream = io.BytesIO()
    np.save(stream, prompts, allow_pickle=False)
    payload = stream.getvalue()
    receipt = {
        "study": "D43", "plan": gpu.PROTOCOL, "code": code, "p49": gpu.sha(P49),
        "sha": hashlib.sha256(payload).hexdigest(), "bytes": len(payload),
        "rows": len(sizes), "longest": int(sizes.max()), "tokens": int(sizes.sum()),
        "paths": {
            name: {
                key: {"rows": len(grid), "tokens": int(sizes[grid[:, j]].sum())}
                for j, key in enumerate(PATHS)
            }
            for name, grid in positions.items()
        },
        "positions": hashlib.sha256(np.vstack(list(positions.values())).astype("<i8").tobytes()).hexdigest(),
    }
    if create:
        expect(all(not local(p).exists() for p in (INPUTS, PACKET, PRED, SCORE)), "D43 already locked")
        WORK.mkdir(mode=0o700, parents=True, exist_ok=True)
        with PACKET.open("xb") as destination:
            destination.write(payload)
        expect(gpu.sha(PACKET) == receipt["sha"], "Prompt serialization failed")
        write(INPUTS, receipt)
    else:
        expect(
            committed(local(INPUTS)) == gpu.sha(INPUTS) and read(INPUTS) == receipt
            and gpu.sha(PACKET) == receipt["sha"], "D43 input or source changed",
        )
    return receipt, prompts, positions, tables, codec
