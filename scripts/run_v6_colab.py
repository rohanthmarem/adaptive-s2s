import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

MAX_PART = 44_000_000
WORK = Path("out/encoder_v6")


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


def launch(args, directory):
    target = args.out / args.run
    target.mkdir(exist_ok=True, parents=True)
    package = directory / "adaptive_s2s"
    package.mkdir()
    shutil.copyfile("src/adaptive_s2s/streaming_affect.py", package / "streaming_affect.py")
    command = [
        "colab-pool", "run", "--account", "auto", "--session", f"v6-{args.run}", "--gpu", args.gpu,
        "--upload", f"{package}:/content/adaptive_s2s",
    ]
    for local, remote in uploads(args.data, "development.npz", directory):
        command.extend(["--upload", f"{local}:/content/{remote}"])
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
    command.extend(["--download", f"/content/results:{target}", "--download-on-fail", "--timeout", "1200", script, "--"])
    if args.init:
        command.extend(["--init", "init.pt"])
    command.extend(args.training[1:] if args.training[:1] == ["--"] else args.training)
    env = os.environ | {"COLAB_CLI_ASSIGN_RETRIES": "0", "COLAB_CLI_REQUEST_TIMEOUT": "120", "PYTHONUNBUFFERED": "1"}
    if args.preview:
        print(command)
        return
    subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--gpu", choices=("T4", "L4"), default="T4")
    parser.add_argument("--data", type=Path, default=WORK / "development.npz")
    parser.add_argument("--out", type=Path, default=WORK)
    parser.add_argument("--ssl", type=Path)
    parser.add_argument("--init", type=Path)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("training", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        launch(options, Path(temp))
