import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

MAX_PART = 44_000_000
WORK = Path("out/encoder_v6")


def verify_download(target, job):
    path = target / "complete.json"
    receipt = json.loads(path.read_text()) if path.is_file() else {}
    outputs = receipt.get("outputs", {})
    if receipt.get("job") != job or not any(n.endswith(".pt") for n in outputs):
        raise RuntimeError("No matching completion receipt. Inspect the remote training log.")
    for name, expected in outputs.items():
        artifact = target / name
        if Path(name).name != name or not artifact.is_file():
            raise RuntimeError(f"Missing training output {name}")
        with artifact.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise RuntimeError(f"Training output checksum mismatch for {name}")


def uploads(path, name, temp):
    if path.stat().st_size <= MAX_PART:
        yield path, name
        return
    with path.open("rb") as f:
        number = 0
        while part := f.read(MAX_PART):
            part_path = temp / f"{name}.part{number:03d}"
            part_path.write_bytes(part)
            yield part_path, part_path.name
            number += 1


def rehearsal(source, directory, count=3072):
    import numpy as np
    from v6_selection import sample_windows

    index = source / "ssl.json"
    selected = np.concatenate([x for x, in sample_windows(index, count, ("x",))])
    path = directory / "rehearsal.npz"
    np.savez(path, split="train", x=selected, index_sha=hashlib.sha256(index.read_bytes()).hexdigest())
    return path


def notebook_entry(directory, source):
    expected = hashlib.sha256(source.read_bytes()).hexdigest()
    entry = directory / "colab_entry.py"
    entry.write_text(
        "import hashlib, runpy\n"
        "from pathlib import Path\n"
        f"source = Path({source.name!r})\n"
        f"if hashlib.sha256(source.read_bytes()).hexdigest() != {expected!r}:\n"
        "    raise ValueError('Changed notebook source')\n"
        "runpy.run_path(str(source), run_name='__main__')\n"
    )
    return entry


def launch(args, directory):
    distill = getattr(args, "distill_from", None)
    continuation = getattr(args, "continuation", False)
    growth = getattr(args, "growth", False)
    if growth and continuation:
        raise ValueError("Choose one continuation recipe")
    if distill and not continuation:
        raise ValueError("Causal distillation requires a paired continuation")
    if (continuation or growth) and (not args.ssl or not args.init or "--pretrain-only" not in args.training):
        raise ValueError("A continuation needs an initial encoder and unlabeled shards")
    target = args.out / args.run
    job = uuid.uuid4().hex
    target.mkdir(exist_ok=True, parents=True)
    package = directory / "adaptive_s2s"
    package.mkdir()
    shutil.copyfile("src/adaptive_s2s/streaming_affect.py", package / "streaming_affect.py")
    timeline = getattr(args, "timeline", None)
    if timeline:
        if "--pretrain-only" in args.training:
            raise ValueError("No annotated windows in self-supervised pretraining")
        shutil.copyfile("src/adaptive_s2s/speaker_change.py", package / "speaker_change.py")
    command = [
        "colab-pool", "run", "--account", "auto", "--session", f"v6-{args.run}", "--gpu", args.gpu,
        "--upload", f"{package}:/content/adaptive_s2s",
    ]
    if "--pretrain-only" in args.training:
        if not args.ssl or args.spans:
            raise ValueError("Pretraining alone requires unlabeled shards and no labeled spans")
    else:
        for local, remote in uploads(args.data, "development.npz", directory):
            command.extend(["--upload", f"{local}:/content/{remote}"])
    if timeline:
        for local, remote in uploads(timeline, "timeline.npz", directory):
            command.extend(["--upload", f"{local}:/content/{remote}"])
    if args.spans:
        for local, remote in uploads(args.spans, "spans.npz", directory):
            command.extend(["--upload", f"{local}:/content/{remote}"])
    if getattr(args, "rehearsal", None):
        if not args.init or args.ssl or "--pretrain-only" in args.training:
            raise ValueError("Rehearsal requires an already pretrained checkpoint")
        sample = rehearsal(args.rehearsal, directory)
        command.extend(["--upload", f"{sample}:/content/rehearsal.npz"])
    script = "scripts/train_v6.py"
    if args.ssl:
        script = "scripts/pretrain_v6.py"
        index = args.ssl / "ssl.json"
        command.extend(["--upload", f"{index}:/content/ssl.json", "--upload", "scripts/train_v6.py:/content/train_v6.py"])
        for shard in json.loads(index.read_text())["shards"]:
            local = args.ssl / shard["path"]
            command.extend(["--upload", f"{local}:/content/{local.name}"])
    if args.init:
        command.extend(["--upload", f"{args.init}:/content/init.pt"])
    if continuation or growth:
        plan = "depth_ssl_protocol.json" if growth else "distill_protocol.json"
        command.extend(["--upload", f"{script}:/content/pretrain_v6.py",
                        "--upload", f"experiments/encoder_v6/{plan}:/content/{plan}"])
        if growth:
            command.extend(["--upload", "scripts/v6_nv_model.py:/content/v6_nv_model.py"])
        source = Path("scripts/v6_depth.py" if growth else "scripts/v6_distill.py")
        command.extend(["--upload", f"{source}:/content/{source.name}"])
        script = str(notebook_entry(directory, source))
        if distill:
            command.extend(["--upload", f"{distill}:/content/teacher.pt"])
    command.extend(["--download", f"/content/results:{target}", "--download-on-fail", "--timeout", "1200", script, "--"])
    command.extend(["--job", job, "--source-sha", hashlib.sha256(Path("scripts/train_v6.py").read_bytes()).hexdigest()])
    if args.init:
        command.extend(["--init", "init.pt"])
    if timeline:
        command.extend(["--timeline", "timeline.npz"])
    if args.spans:
        command.extend(["--spans", "spans.npz"])
    if getattr(args, "rehearsal", None):
        command.extend(["--rehearsal", "rehearsal.npz"])
    command.extend(args.training[1:] if args.training[:1] == ["--"] else args.training)
    env = os.environ | {"COLAB_CLI_ASSIGN_RETRIES": "0", "COLAB_CLI_REQUEST_TIMEOUT": "120", "PYTHONUNBUFFERED": "1"}
    if args.preview:
        print(command)
        return
    subprocess.run(command, env=env, check=True)
    verify_download(target, job)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--gpu", choices=("T4", "L4"), default="T4")
    parser.add_argument("--data", type=Path, default=WORK / "development.npz")
    parser.add_argument("--out", type=Path, default=WORK)
    parser.add_argument("--ssl", type=Path)
    parser.add_argument("--spans", type=Path)
    parser.add_argument("--timeline", type=Path)
    parser.add_argument("--rehearsal", type=Path)
    parser.add_argument("--init", type=Path)
    parser.add_argument("--growth", action="store_true")
    parser.add_argument("--continuation", action="store_true")
    parser.add_argument("--distill-from", type=Path)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("training", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        launch(options, Path(temp))
