import argparse
import json
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

from scripts import v6_binding_data as data
from scripts import v6_binding_gpu as gpu
from scripts import v6_prosem as ps
from scripts.run_v6_colab import verify_download

TRAINER = Path("scripts/v6_binding_gpu.py")


def destination(study, job):
    if study not in data.SPEC["jobs"] or uuid.UUID(hex=job).hex != job:
        raise ValueError("Unknown study or job identity")
    return data.ROOT / "studies" / study / job


def files(stamp):
    if any(stamp[k] != v for k, v in data.pins().items()):
        raise ValueError("Binding inputs or training dependencies changed")
    inputs = {"inputs.json": data.receipt("inputs"), "plan.json": data.PLAN}
    for name in stamp["code"]:
        if name.startswith("src/"):
            inputs[name[4:]] = Path(name)
    for path in (data.GENERATOR, Path("scripts/v6_prosem_qwen_gpu.py")):
        inputs[path.name] = path
    archives = {data.name(s, p) for s, p in ps.parts()}
    tables = {data.vocab_name(s, code) for s in ps.SPEAKERS for code in gpu.CODE_FIELDS}
    if set(stamp["inputs"]) != archives or set(stamp["vocabularies"]) != tables:
        raise ValueError("Incomplete Qwen input set")
    for name in sorted(archives | tables):
        path = data.ROOT / name
        sha = stamp["inputs"][name]["sha"] if name in archives else stamp["vocabularies"][name]
        if ps.digest(path) != sha:
            raise ValueError("Binding archive changed")
        inputs[name] = path
    return inputs


def source(study, inputs):
    return {
        "study": study,
        "trainer": ps.committed(TRAINER),
        "runner": ps.committed(Path("scripts/run_v6_binding.py")),
        "report": ps.committed(Path("scripts/v6_binding_report.py")),
        "metrics": ps.committed(Path("scripts/v6_prosem_metrics.py")),
        "files": {key: ps.digest(path) for key, path in inputs.items()},
    }


def outputs(study, job, stamp):
    target = destination(study, job)
    if json.loads((target / "source.json").read_bytes()) != source(study, files(stamp)):
        raise ValueError("Study fingerprint changed")
    verify_download(target, job)
    record = json.loads((target / "complete.json").read_bytes())
    if (
        record["study"] != study
        or record["plan"] != ps.committed(data.PLAN)
        or record["inputs"] != ps.committed(data.receipt("inputs"))
        or "T4" not in record["device"]
        or record["transformers"] != data.CFG["transformers"]
    ):
        raise ValueError("Training protocol mismatch")
    return record


def launch(study, preview):
    stamp = data.load("inputs")
    inputs = files(stamp)
    fingerprints = source(study, inputs)
    if any(path.stat().st_size > 44_000_000 for path in inputs.values()):
        raise ValueError("Use a smaller upload packet")
    print("upload", len(inputs), sum(x.stat().st_size for x in inputs.values()), flush=True)
    if preview:
        return
    job = uuid.uuid4().hex
    target = destination(study, job)
    target.mkdir(parents=True)
    ps.write_json(target / "source.json", fingerprints)
    command = [
        "colab-pool",
        "run",
        "--account",
        "auto",
        "--gpu",
        "T4",
        "--session",
        "binding-" + job[:8],
        "--pip",
        "transformers==" + data.CFG["transformers"],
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
        command.extend(
            [
                "--download",
                f"/content/results:{target}",
                "--download-on-fail",
                "--timeout",
                "11500",
                str(TRAINER.resolve()),
                "--",
                "--job",
                job,
                "--study",
                study,
            ]
        )
        print("binding", study, job, flush=True)
        subprocess.run(command, check=True)
    receipt = outputs(study, job, stamp)
    print("verified", job, round(receipt["seconds"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", choices=list(data.SPEC["jobs"]))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--preview", action="store_true")
    group.add_argument("--launch", action="store_true")
    args = parser.parse_args()
    launch(args.study, args.preview)
