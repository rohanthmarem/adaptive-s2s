import argparse
import json
import os
import subprocess
import sys
import time
from importlib.metadata import distribution, version
from pathlib import Path

import numpy as np

from scripts import v6_slue_data as data
from scripts import v6_slue_words as words
from scripts.v6_cache import digest


def cuda_environment(source, locate=distribution):
    paths = []
    for package, soname in (("cublas", "libcublas.so.12"), ("cudnn", "libcudnn.so.9")):
        wheel = locate(f"nvidia-{package}-cu12")
        lib = Path(wheel.locate_file(f"nvidia/{package}/lib"))
        if not (lib / soname).is_file():
            raise FileNotFoundError(str(lib / soname))
        paths.append(str(lib))
    if source.get("LD_LIBRARY_PATH"):
        paths.append(source["LD_LIBRARY_PATH"])
    return {**source, "LD_LIBRARY_PATH": os.pathsep.join(paths)}


def decode_all(plan, output):
    import pyarrow.parquet as pq

    model = words.whisper(plan["device"])
    chunks = iter(plan["batches"])
    texts = []
    for path, tag in data.archives():
        with pq.ParquetFile(path, pre_buffer=False) as archive:
            for records in data.blocks(archive, data.CFG["chunk_size"]):
                batch = next(chunks, None)
                keys = [row["file"] for row in records]
                if batch != {
                    "ids": words.stamp({}, keys),
                    "length": len(keys),
                    "archive": tag,
                }:
                    raise ValueError("Interview order changed")
                target = output / f"part_{len(texts):03}.json"
                results = words.transcribe_part(
                    target,
                    batch,
                    (data.pcm(r["audio"]["bytes"]) for r in records),
                    lambda wave: words.decode(model, wave, data.CFG["asr"]),
                )
                texts.append(results)
                print("ASR", target.name, len(results), flush=True)
    if next(chunks, None) is not None:
        raise ValueError("Missing source group")
    return [s for part in texts for s in part], model.model.compute_type


def run(job, root, output):
    request = root / "request.json"
    plan = json.loads(request.read_bytes())
    if plan["job"] != job or any(
        digest(root / name) != expected for name, expected in plan["inputs"].items()
    ):
        raise ValueError("Inconsistent program or test plan")
    output.mkdir(exist_ok=True, parents=True)
    data.download()
    start = time.monotonic()
    texts, precision = decode_all(plan, output)
    middle = time.monotonic()
    if len(texts) != data.CFG["clips"]:
        raise ValueError("Incomplete Whisper outputs")
    scores = words.classify_texts(texts)
    dest = output / "scores.npy"
    np.save(dest, scores)
    receipt = {
        "job": job,
        "request": digest(request),
        "words": words.stamp({}, texts),
        "scores": digest(dest),
        "asr_s": middle - start,
        "text_s": time.monotonic() - middle,
        "precision": precision,
        "versions": {
            name: version(name)
            for name in (
                "nvidia-cublas-cu12",
                "nvidia-cudnn-cu12",
                "faster-whisper",
                "ctranslate2",
                "onnxruntime",
                "pyarrow",
                "tokenizers",
                "soundfile",
            )
        },
    }
    (output / "complete.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(receipt, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--job", required=True)
    cli.add_argument("--worker", action="store_true")
    args = cli.parse_args()
    if args.worker:
        run(args.job, Path.cwd(), Path.cwd() / "results")
    else:
        subprocess.run(
            [sys.executable, "-u", __file__, "--job", args.job, "--worker"],
            env=cuda_environment(os.environ),
            check=True,
        )
