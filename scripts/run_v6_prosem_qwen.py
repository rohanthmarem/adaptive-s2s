import argparse
import json
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

from scripts import v6_prosem as ps
from scripts import v6_prosem_qwen_data as qd
from scripts.run_v6_colab import verify_download


TRAINER = Path("scripts/v6_prosem_qwen_gpu.py")


def study(job):
    if uuid.UUID(hex=job).hex != job:
        raise ValueError("Invalid study ID")
    return qd.DEST / "studies" / job


def files(stamp):
    if stamp["audio"] != ps.committed(ps.receipt("audio")) or stamp["code"] != qd.sources():
        raise ValueError("Audio or source mismatch")
    inputs = {
        "inputs.json": ps.receipt("qwen_inputs"),
        "plan.json": ps.PLAN,
    }
    for path in stamp["code"]:
        if path.startswith("src/"):
            inputs[path[4:]] = Path(path)
    for speaker, part in ps.parts():
        item = stamp["inputs"][speaker][part]
        name = f"{speaker}_{part}.npz"
        path = qd.DEST / name
        if item["name"] != name or ps.digest(path) != item["sha"]:
            raise ValueError("Unverified prompt archive")
        inputs[name] = path
    for speaker in ps.SPEAKERS:
        name = speaker + ".npz"
        path = ps.ROOT / "slots/pq" / name
        if ps.digest(path) != stamp["vocabularies"][speaker]:
            raise ValueError("Invalid acoustic vocabulary")
        inputs[name] = path
    return inputs


def source(stamp):
    return {
        "trainer": ps.committed(TRAINER),
        "runner": ps.committed(Path("scripts/run_v6_prosem_qwen.py")),
        "metrics": ps.committed(Path("scripts/v6_prosem_metrics.py")),
        "report": ps.committed(Path("scripts/v6_prosem_qwen_report.py")),
        "files": {key: ps.digest(path) for key, path in files(stamp).items()},
    }


def outputs(job, stamp):
    target = study(job)
    if json.loads((target / "source.json").read_bytes()) != source(stamp):
        raise ValueError("Training source mismatch")
    verify_download(target, job)
    record = json.loads((target / "complete.json").read_bytes())
    if (
        record["study"] != ps.committed(ps.PLAN)
        or record["inputs"] != ps.committed(ps.receipt("qwen_inputs"))
        or "T4" not in record["device"]
        or record["transformers"] != qd.CFG["transformers"]
    ):
        raise ValueError("Training protocol mismatch")
    return record


def launch(preview):
    stamp = ps.read("qwen_inputs")
    fingerprints = source(stamp)
    inputs = files(stamp)
    if any(path.stat().st_size > 44_000_000 for path in inputs.values()):
        raise ValueError("Use a smaller upload packet")
    print("upload", len(inputs), sum(x.stat().st_size for x in inputs.values()), flush=True)
    if preview:
        return
    job = uuid.uuid4().hex
    target = study(job)
    target.mkdir(parents=True)
    ps.write_json(target / "source.json", fingerprints)
    command = [
        "colab-pool", "run", "--account", "auto", "--gpu", "T4",
        "--session", "prosem-" + job[:8], "--pip", "transformers==" + qd.CFG["transformers"],
    ]
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        for remote, path in inputs.items():
            local = folder / remote
            local.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, local)
            if ps.digest(local) != fingerprints["files"][remote]:
                raise ValueError("Upload changed during staging")
        for item in sorted(folder.iterdir()):
            command.extend(["--upload", f"{item}:/content/{item.name}"])
        command.extend([
            "--download", f"/content/results:{target}", "--download-on-fail",
            "--timeout", "9800", str(TRAINER.resolve()), "--", "--job", job,
        ])
        print("study", job, flush=True)
        subprocess.run(command, check=True)
    receipt = outputs(job, stamp)
    print("verified", job, round(receipt["seconds"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--preview", action="store_true")
    group.add_argument("--launch", action="store_true")
    args = parser.parse_args()
    launch(args.preview)
