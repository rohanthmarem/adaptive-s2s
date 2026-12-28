import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def request(root, job, signature):
    path = root / "request.json"
    if digest(path) != signature:
        raise ValueError("Invalid rendering request")
    manifest = json.loads(path.read_bytes())
    expected = {"plan.json", "utterances.json", "v6_firm_gpu.py"}
    if (
        not re.fullmatch("[a-f0-9]{32}", job)
        or manifest["job"] != job
        or manifest["study"] != "firm"
        or set(manifest["files"]) != expected
        or any(digest(root / name) != sha for name, sha in manifest["files"].items())
    ):
        raise ValueError("Unauthorized rendering input")
    return manifest


def validate(rows, plan):
    panel = plan["sampling"]
    columns = {"ordinal", "seed", "speaker", "text", "instruct"}
    if (
        not isinstance(rows, list)
        or len(rows) != 58
        or panel["rows"] != len(rows)
        or set(plan["privacy"]["input_columns"]) != columns
    ):
        raise ValueError("Unexpected rendering schedule")
    for i, row in enumerate(rows):
        if (
            set(row) != columns
            or type(row["ordinal"]) is not int
            or row["ordinal"] != i
            or type(row["seed"]) is not int
            or any(
                not isinstance(row[k], str) or not row[k].strip()
                for k in ("instruct", "speaker", "text")
            )
        ):
            raise ValueError("Invalid public utterance")
    styles = [rows[0]["instruct"], rows[1]["instruct"]]
    if len(set(styles)) != 2:
        raise ValueError("Missing speech contrast")
    seen = set()
    offset = 0
    seed = plan["host"]["seed"]
    for split, count, instructions in [
        ("train", 8, styles),
        ("val", 2, styles),
        ("train", 2, styles[1:]),
    ]:
        for _ in range(count):
            words = rows[offset]["text"]
            if words in seen:
                raise ValueError("Repeated script")
            seen.add(words)
            for voice in panel[split]["voices"]:
                for instruction in instructions:
                    item = rows[offset]
                    if (item["seed"], item["speaker"], item["text"], item["instruct"]) != (
                        seed,
                        voice,
                        words,
                        instruction,
                    ):
                        raise ValueError("Changed pair, seed or speaker")
                    offset += 1
                seed += 1
    if offset != len(rows):
        raise ValueError("Invalid schedule boundaries")


def verify_model(root, files):
    for name, spec in files.items():
        path = root / name
        if path.stat().st_size != spec["bytes"]:
            raise ValueError("Changed synthesis model size")
        if "sha256" in spec:
            valid = digest(path) == spec["sha256"]
        else:
            prefix = f"blob {spec['bytes']}\0".encode()
            valid = hashlib.sha1(prefix + path.read_bytes()).hexdigest() == spec["git_blob"]
        if not valid:
            raise ValueError("Changed synthesis model bytes")


def wave_name(i):
    return f"{i:03d}.npy"


def observe(row, signal, rate, seen):
    if (
        rate != 24000
        or signal.dtype != np.dtype("float32")
        or signal.ndim != 1
        or not rate // 10 <= signal.size <= rate * 16
        or not np.isfinite(signal).all()
        or float(np.max(np.abs(signal))) < 1e-5
    ):
        raise ValueError(f"Invalid speech at ordinal {row['ordinal']}")
    sha = hashlib.sha256(np.ascontiguousarray(signal).tobytes()).hexdigest()
    if sha in seen:
        raise ValueError("Duplicate rendered audio")
    seen.add(sha)
    return {
        "ordinal": row["ordinal"],
        "seed": row["seed"],
        "samples": signal.size,
        "rate": rate,
        "pcm": sha,
    }


def render(rows, plan, out, generate):
    validate(rows, plan)
    results = []
    seen = set()
    for row in rows:
        i = row["ordinal"]
        path = out / wave_name(i)
        with path.open("xb") as f:
            signal, rate = generate(row, plan["host"])
            np.save(f, signal, allow_pickle=False)
        results.append(observe(row, signal, rate, seen) | {"file": digest(path)})
        if i % 4 == 0 or i == len(rows) - 1:
            print("render", i + 1, len(rows), flush=True)
    return results


def model_adapter(plan, root):
    config = plan["versions"]
    wheel = root / config["wheel"]
    with urlopen(config["url"], timeout=20) as response:
        raw = response.read(config["bytes"] + 1)
    if len(raw) != config["bytes"] or hashlib.sha256(raw).hexdigest() != config["sha"]:
        raise ValueError("Synthesis wheel mismatch")
    wheel.write_bytes(raw)
    install = root / "firm_modules"
    install.mkdir()
    with ZipFile(wheel) as bundle:
        bundle.extractall(install)
    sys.path.insert(0, str(install))
    import accelerate
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from qwen_tts import Qwen3TTSModel

    name = torch.cuda.get_device_name()
    if (
        name not in ("Tesla T4", "NVIDIA T4")
        or plan["host"]["gpu"] != "T4"
        or accelerate.__version__ != config["accelerate"]
        or transformers.__version__ != config["transformers"]
    ):
        raise ValueError("Unexpected synthesis runtime")
    spec = plan["model"]
    local = Path(
        snapshot_download(
            spec["repo"],
            revision=spec["revision"],
            allow_patterns=list(spec["files"]),
            token=False,
            max_workers=2,
        )
    )
    verify_model(local, spec["files"])
    print("checkpoint", spec["revision"], flush=True)
    instance = Qwen3TTSModel.from_pretrained(
        str(local),
        device_map="cuda:0",
        dtype=torch.float16,
        attn_implementation="sdpa",
        local_files_only=True,
    )
    instance.model.eval()
    speakers = set(instance.get_supported_speakers())
    required = [s for fold in ("train", "val") for s in plan["sampling"][fold]["voices"]]
    if any(s.lower() not in speakers for s in required):
        raise ValueError("Unsupported requested voice")

    @torch.inference_mode()
    def generate(row, opts):
        transformers.set_seed(row["seed"])
        waves, rate = instance.generate_custom_voice(
            text=row["text"],
            speaker=row["speaker"],
            language=opts["language"],
            instruct=row["instruct"],
            max_new_tokens=opts["max_new_tokens"],
            do_sample=opts["do_sample"],
            subtalker_dosample=opts["subtalker_dosample"],
        )
        if len(waves) != 1:
            raise ValueError("Expected one output per request")
        return np.asarray(waves[0], dtype=np.float32), int(rate)

    return generate, {
        "gpu": name,
        "transformers": transformers.__version__,
        "accelerate": accelerate.__version__,
        "wheel": digest(wheel),
        "torch": torch.__version__,
        "revision": spec["revision"],
    }


def run(root, job, signature):
    start = time.monotonic()
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    request(root, job, signature)
    plan = json.loads((root / "plan.json").read_bytes())
    rows = json.loads((root / "utterances.json").read_bytes())
    validate(rows, plan)
    out = root / "results"
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Refusing to replace synthesis evidence")
    generate, versions = model_adapter(plan, root)
    import torch

    loaded = time.monotonic()
    print("ready", versions, round(loaded - start, 1), flush=True)
    results = render(rows, plan, out, generate)
    torch.cuda.synchronize()
    report = {
        "job": job,
        "request": signature,
        "runtime": versions,
        "renders": results,
        "seconds": time.monotonic() - start,
        "load_seconds": loaded - start,
        "peak": torch.cuda.max_memory_allocated(),
    }
    (out / "complete.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("complete", job, round(report["seconds"], 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--source", required=True)
    args = parser.parse_args()
    run(Path("/content"), args.job, args.source)
