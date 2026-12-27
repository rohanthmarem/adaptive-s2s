import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

import numpy as np

from scripts import v6_slue_data as data
from scripts import v6_slue_words as words
from scripts.run_v6_colab import notebook_entry
from scripts.v6_cache import digest

RUNS = data.ROOT / "offload"
PROGRAM = Path("scripts/v6_slue_gpu.py")


def request(job):
    if not re.fullmatch("[0-9a-f]{32}", job):
        raise ValueError("Unexpected study ID")
    index = data.load_index()
    batches = []
    for part in index["shards"]:
        meta = json.loads((data.PACKS / part["file"]).with_suffix(".json").read_bytes())
        if meta["sha"] != part["sha"] or meta["inputs"]["names"] != part["names"]:
            raise ValueError("Acoustic input mismatch")
        batches.append(
            {
                "ids": words.stamp({}, part["names"]),
                "length": part["clips"],
                "archive": meta["inputs"]["archive"],
            }
        )
    paths = [
        Path("scripts") / f"v6_{s}.py" for s in ("slue_data", "slue_words", "cache")
    ]
    inputs = {str(p): digest(p) for p in [*paths, data.DESIGN]}
    inputs[PROGRAM.name] = digest(PROGRAM)
    return {
        "job": job,
        "device": "cuda",
        "inputs": inputs,
        "batches": batches,
        "acoustics": digest(data.INDEX),
    }


def validated(root, plan):
    path = root / "request.json"
    manifest = json.loads((root / "complete.json").read_bytes())
    score = root / "scores.npy"
    if (
        plan != json.loads(path.read_bytes())
        or manifest["request"] != digest(path)
        or manifest["job"] != plan["job"]
        or manifest["scores"] != digest(score)
    ):
        raise ValueError("Unexpected batch or transcript scores")
    texts = []
    for i, part in enumerate(plan["batches"]):
        values = words.read(root / f"part_{i:03}.json", part)
        if len(values) != part["length"]:
            raise ValueError("Partial transcript")
        texts.extend(values)
    scores = np.load(score)
    if (
        manifest["words"] != words.stamp({}, texts)
        or scores.shape != (len(texts),)
        or not np.isfinite(scores).all()
        or not scores.std() > 0
        or any(not t.strip() and v != 0 for t, v in zip(texts, scores, strict=True))
    ):
        raise ValueError("Unverified word control")
    return texts, scores, manifest


def launch(temp, preview):
    job = uuid.uuid4().hex
    plan = request(job)
    target = temp / "preview" if preview else RUNS / job
    target.mkdir(exist_ok=False, parents=True)
    path = target / "request.json"
    path.write_text(json.dumps(plan, indent=2) + "\n")
    entry = notebook_entry(temp, PROGRAM)
    for key in plan["inputs"]:
        if key == PROGRAM.name:
            continue
        dest = temp / key
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(key, dest)
    (temp / "scripts/__init__.py").touch()
    args = [
        "colab-pool",
        "run",
        "--account",
        "auto",
        "--gpu",
        "T4",
        "--session",
        "words-" + job[:8],
        "--pip",
        "faster-whisper==1.2.1 nvidia-cublas-cu12==12.8.4.1 nvidia-cudnn-cu12==9.10.2.21",
    ]
    for src in [temp / "scripts", temp / "experiments", PROGRAM, path]:
        args.extend(["--upload", f"{src}:/content/{src.name}"])
    args.extend(
        [
            "--download",
            f"/content/results:{target}",
            "--download-on-fail",
            "--timeout",
            "3600",
            str(entry),
            "--",
            "--job",
            job,
        ]
    )
    print(
        "study",
        job,
        len(plan["batches"]),
        sum(b["length"] for b in plan["batches"]),
        flush=True,
    )
    if preview:
        return
    subprocess.run(
        args,
        check=True,
        env=os.environ
        | {
            "PYTHONUNBUFFERED": "1",
            "COLAB_CLI_ASSIGN_RETRIES": "0",
            "COLAB_CLI_REQUEST_TIMEOUT": "120",
        },
    )
    texts, _, info = validated(target, plan)
    print("verified", job, len(texts), info["precision"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--preview", action="store_true")
    with tempfile.TemporaryDirectory() as folder:
        launch(Path(folder), cli.parse_args().preview)
