import argparse
import json
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

from scripts import v6_prosem as ps
from scripts import v6_translate_corpus as cut
from scripts import v6_translate_data as data
from scripts.run_v6_colab import MAX_PART, verify_download


TRAINER = Path("scripts/v6_translate_gpu.py")


def result(study, job):
    if study not in cut.PLAN["studies"] or uuid.UUID(hex=job).hex != job:
        raise ValueError("Unknown translation experiment")
    return cut.ROOT / "runs" / study / job


def files(manifest, study):
    if (
        manifest["parent_inputs"] != ps.committed(ps.receipt("qwen_inputs"))
        or manifest["code"] != data.version()
        or manifest["speakers"] != list(ps.SPEAKERS)
    ):
        raise ValueError("Translation inputs have changed")
    inputs = {
        "inputs.json": cut.receipt("inputs"),
        "plan.json": cut.DESIGN,
        "v6_prosem_qwen_gpu.py": Path("scripts/v6_prosem_qwen_gpu.py"),
        "inkling_duplex/acoustic_generation.py": Path("src/inkling_duplex/acoustic_generation.py"),
    }
    for path in manifest["code"]:
        if path.startswith("src/"):
            inputs[path[4:]] = Path(path)
    for speaker, part in ps.parts():
        item = manifest["inputs"][study][speaker][part]
        for shard in item["shards"]:
            name = shard["name"]
            path = cut.ROOT / name
            if (
                name in inputs or Path(name).name != name or not name.startswith(study + "_")
                or ps.digest(path) != shard["sha"] or path.stat().st_size > MAX_PART
            ):
                raise ValueError("Invalid translation shard")
            inputs[name] = path
    if study == "bytes":
        for speaker in ps.SPEAKERS:
            path = ps.ROOT / "slots/pq" / (speaker + ".npz")
            if ps.digest(path) != manifest["vocabularies"][speaker]:
                raise ValueError("Changed acoustic vocabulary")
            inputs[path.name] = path
    return inputs


def source(study, inputs):
    return {
        "study": study, "trainer": ps.committed(TRAINER),
        "runner": ps.committed(Path("scripts/run_v6_translate.py")),
        "metrics": ps.committed(Path("scripts/v6_translate_metrics.py")),
        "report": ps.committed(Path("scripts/v6_translate_report.py")),
        "files": {k: ps.committed(p) if p.suffix == ".py" else ps.digest(p)
                  for k, p in inputs.items()},
    }


def outputs(study, job, manifest):
    target = result(study, job)
    recorded = target / "source.json"
    if json.loads(recorded.read_bytes()) != source(study, files(manifest, study)):
        raise ValueError("Training or scoring code changed")
    verify_download(target, job)
    record = json.loads((target / "complete.json").read_bytes())
    if (
        record["source"] != ps.digest(recorded) or record["study"] != study
        or record["plan"] != ps.committed(cut.DESIGN)
        or record["inputs"] != ps.committed(cut.receipt("inputs"))
        or "T4" not in record["device"]
        or record["transformers"] != cut.PLAN["frozen"]["transformers"]
    ):
        raise ValueError("Training protocol mismatch")
    return record


def launch(study, preview):
    manifest = cut.sealed("inputs")
    inputs = files(manifest, study)
    fingerprints = source(study, inputs)
    print("upload", study, len(inputs), sum(x.stat().st_size for x in inputs.values()), flush=True)
    if preview:
        return
    job = uuid.uuid4().hex
    target = result(study, job)
    target.mkdir(parents=True)
    ps.write_json(target / "source.json", fingerprints)
    command = [
        "colab-pool", "run", "--account", "auto", "--gpu", "T4",
        "--session", "meaning-" + job[:8], "--pip",
        "transformers==" + cut.PLAN["frozen"]["transformers"],
    ]
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        for remote, path in inputs.items():
            local = folder / remote
            local.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, local)
            if ps.digest(local) != fingerprints["files"][remote]:
                raise ValueError("Upload changed during staging")
        shutil.copyfile(target / "source.json", folder / "source.json")
        for item in sorted(folder.iterdir()):
            command.extend(["--upload", f"{item}:/content/{item.name}"])
        command.extend([
            "--download", f"/content/results:{target}", "--download-on-fail",
            "--timeout", "15900", str(TRAINER.resolve()), "--", "--job", job,
            "--study", study, "--source", ps.digest(target / "source.json"),
        ])
        print("study", study, job, flush=True)
        subprocess.run(command, check=True)
    record = outputs(study, job, manifest)
    print("verified", job, round(record["seconds"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", choices=cut.PLAN["studies"])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--preview", action="store_true")
    group.add_argument("--launch", action="store_true")
    args = parser.parse_args()
    launch(args.study, args.preview)
