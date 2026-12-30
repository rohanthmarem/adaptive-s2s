import argparse
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np


STUDY = "delivery_reply"
PROTOCOL = "16925056c5f256221acd6757e2434c07af35441c0270f9cdcc92ece7b085895c"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
CONFIG = "b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204"
BACKBONE = "e65b8cf77b76236bbe3b9e3c3e7c8826e849798ea4c46fff9d82e3a5d3cfdf6d"
VERSION = "5.27.1"
WORKER = "v6_delivery_reply_gpu.py"
LIBRARIES = {
    "v6_free_reply_decode.py": "048724699ec51c1f8be51d8322c8aeb330eac1fa8399e5e1ac70c70689f64068",
    "v6_reply_reduction.py": "a0b17f91b347ab1c7ccf22666bc88093d3b908fa56b27be2abe9312b77cd630d",
}
ROWS, WIDTH, BATCH, CAP = 630, 256, 24, 48
VOCAB = 248320
STOPS = (248046, 248044)


def sha(path):
    if path.resolve() != path.absolute() or not path.is_file():
        raise ValueError(f"Missing or redirected {path.name}")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def header(job, inputs, files):
    if (
        not re.fullmatch("[0-9a-f]{32}", job) or set(files) != {WORKER, "prompts.npy", *LIBRARIES}
        or any(files[k] != pin for k, pin in LIBRARIES.items())
        or any(not re.fullmatch("[0-9a-f]{64}", value) for value in (inputs, *files.values()))
    ):
        raise ValueError("Unregistered D43 request")
    return {
        "study": STUDY, "job": job, "protocol": PROTOCOL, "inputs": inputs,
        "files": files, "trainer": files[WORKER],
    }


def lengths(rows, width, n=ROWS):
    if (
        type(rows) is not np.ndarray or rows.dtype != np.int64 or rows.shape != (n, width)
        or rows.min() < -1 or rows.max() >= VOCAB or (rows[:, 0] < 0).any()
        or ((rows[:, :-1] < 0) & (rows[:, 1:] >= 0)).any()
    ):
        raise ValueError("Noncanonical ID matrix")
    return (rows >= 0).sum(axis=1)


def validate_prompts(rows):
    sizes = lengths(rows, WIDTH)
    if len(np.unique(rows, axis=0)) != len(rows):
        raise ValueError("Repeated anonymous prompt")
    return sizes


def counts(rows):
    sizes = lengths(rows, CAP, len(rows))
    last = rows[np.arange(len(rows)), sizes - 1]
    stopped = np.isin(last, STOPS)
    if (np.isin(rows, STOPS).sum(axis=1) != stopped).any() or ((sizes < CAP) & ~stopped).any():
        raise ValueError("A reply was truncated, or continued after a stop")
    return {
        "rows": len(rows), "tokens": int(sizes.sum()), "capped": int((~stopped).sum()),
        "stops": {str(t): int((last == t).sum()) for t in STOPS},
    }


def groups(sizes):
    ordered = np.argsort(sizes, kind="stable")
    for batch in np.split(ordered, np.flatnonzero(np.diff(sizes[ordered])) + 1):
        for start in range(0, len(batch), BATCH):
            yield batch[start:start + BATCH]


def evidence(prompts, replies):
    sizes = validate_prompts(prompts)
    generated = lengths(replies, CAP)
    parts = list(groups(sizes))
    steps = [min(CAP, 1 + 4 * ((int(generated[p].max()) + 2) // 4)) for p in parts]
    slots = sum(len(p) * n for p, n in zip(parts, steps, strict=True))
    summary = counts(replies)
    return summary | {
        "groups": len(parts), "max_group": max(map(len, parts)), "forward_steps": sum(steps),
        "computed_slots": slots, "inactive_slots": slots - summary["tokens"],
        "polls": sum(1 + (n + 2) // 4 for n in steps),
    }, counts(replies[parts[0]]) | {"exact": True}


def validate(record, job, source, prompts, replies):
    results, replay = evidence(prompts, replies)
    stats = record["timing"]
    checks = stats["comparison"]
    if (
        record["study"] != STUDY or record["job"] != job or record["source"] != source
        or record["frozen"] != BACKBONE or "T4" not in record["device"]
        or record["transformers"] != VERSION or record["peak_bytes"] <= 0
        or not 0 < stats["elapsed_s"] <= stats["wall_s"] <= record["seconds"] < math.inf
        or not 0 < record["load_s"] < record["seconds"] or not 0 < stats["replay"]["elapsed_s"]
        or any(stats[k] != v for k, v in results.items())
        or any(stats["replay"][k] != v for k, v in replay.items())
        or checks["rows"] != 16
    ):
        raise ValueError("Changed D43 backbone, timings or completion evidence")
    for name in ("grouped_vs_native", "panel_vs_native", "panel_vs_grouped"):
        row = checks[name]
        if (
            row["sequences"] != 16 or not 0 <= row["exact_sequences"] <= 16
            or not 0 <= row["exact_tokens"] <= row["tokens"] <= 16 * CAP
            or row["tokens"] < 16
        ):
            raise ValueError("Invalid singleton parity audit")
    json.dumps(record, allow_nan=False)


def load_model():
    import torch
    from huggingface_hub import snapshot_download
    from transformers import Qwen3_5ForCausalLM

    snapshot = Path(snapshot_download(
        "Qwen/Qwen3.5-0.8B", revision=REVISION,
        allow_patterns=["*.safetensors", "model.safetensors.index.json", "config.json", "generation_config.json"],
    ))
    if snapshot.name != REVISION or sha((snapshot / "config.json").resolve()) != CONFIG:
        raise ValueError("Unexpected Qwen model revision")
    model, loading = Qwen3_5ForCausalLM.from_pretrained(
        snapshot, local_files_only=True, attn_implementation="sdpa",
        dtype=torch.float16, output_loading_info=True,
    )
    if loading["missing_keys"] or loading["mismatched_keys"]:
        raise ValueError("Incomplete language model")
    return model.eval().requires_grad_(False).cuda()


def worker(job, study, source, root=Path("/content")):
    start = time.perf_counter()
    marker = root / "source.json"
    if study != STUDY or sha(marker) != source:
        raise ValueError("Unbound generation job")
    meta = json.loads(marker.read_bytes())
    if (
        meta != header(job, meta["inputs"], meta["files"])
        or any(sha(root / name) != pin for name, pin in meta["files"].items())
    ):
        raise ValueError("Changed D43 request")
    out = root / "results"
    out.mkdir(exist_ok=True)
    if out.is_symlink() or any(out.iterdir()):
        raise FileExistsError("Previous generation results")
    prompts = np.load(root / "prompts.npy", allow_pickle=False)
    validate_prompts(prompts)
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false",
    )
    import torch
    import transformers
    import v6_free_reply_decode as decoder
    import v6_reply_reduction as audit

    device = torch.cuda.get_device_name()
    if "T4" not in device or transformers.__version__ != VERSION:
        raise ValueError("Unregistered GPU environment")
    model = load_model()
    if audit.model_hash(model) != BACKBONE:
        raise ValueError("Wrong frozen model")
    load_s = time.perf_counter() - start
    replies, stats = decoder.decode(model, prompts, stops=STOPS, cap=CAP, batch=BATCH)
    if audit.model_hash(model) != BACKBONE or sha(root / "prompts.npy") != meta["files"]["prompts.npy"]:
        raise ValueError("Decoder or prompts changed")
    path = out / "replies.npy"
    with path.open("xb") as stream:
        np.save(stream, replies, allow_pickle=False)
    record = {
        "study": STUDY, "job": job, "source": source, "device": device, "frozen": BACKBONE,
        "timing": stats, "load_s": load_s, "seconds": time.perf_counter() - start,
        "peak_bytes": torch.cuda.max_memory_allocated(), "torch": str(torch.__version__),
        "transformers": transformers.__version__, "numpy": np.__version__, "replies": sha(path),
    }
    validate(record, job, source, prompts, replies)
    with (out / "complete.json").open("x") as f:
        json.dump(record, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    print("D43", job, ROWS, round(record["seconds"], 2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for field in ("job", "study", "source"):
        cli.add_argument("--" + field, required=True)
    worker(**vars(cli.parse_args()))
