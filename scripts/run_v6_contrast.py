import argparse
import json
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

from scripts import run_v6_translate as previous
from scripts import v6_contrast_data as cut
from scripts import v6_prosem as ps
from scripts.run_v6_colab import MAX_PART, verify_download

TRAINER = Path("scripts/v6_contrast_gpu.py")


def result(study, job):
    if study not in cut.PLAN["studies"] or uuid.UUID(hex=job).hex != job:
        raise ValueError("Unknown translation experiment")
    return cut.ROOT / "runs" / study / job


def files(manifest, study):
    if study not in cut.PLAN["studies"] or manifest != cut.inputs():
        raise ValueError("Unknown translation study or inputs")
    deployment = previous.files(cut.parent.sealed("inputs"), "bytes")
    for speaker in ps.SPEAKERS:
        del deployment[speaker + ".npz"]
    deployment.update(
        {
            "plan.json": cut.DESIGN,
            "inputs.json": cut.receipt("inputs"),
            "v6_translate_gpu.py": previous.TRAINER,
            "v6_contrast_loss.py": Path("scripts/v6_contrast_loss.py"),
        }
    )
    for kind in ("tables", "acoustic"):
        for speaker in ps.SPEAKERS:
            for record in manifest[kind][speaker].values():
                name = record["name"]
                path = cut.ROOT / name
                if (
                    Path(name).name != name
                    or not name.endswith(".npz")
                    or name in deployment
                    or path.stat().st_size > MAX_PART
                    or ps.digest(path) != record["sha"]
                ):
                    raise ValueError("Invalid acoustic input")
                deployment[name] = path
    return deployment


def preview_inputs(folder, manifest, study):
    from scripts import v6_contrast_gpu as gpu

    plan = cut.PLAN
    for speaker in ps.SPEAKERS:
        for part in ps.SPLITS:
            rows = gpu.load(folder, manifest, speaker, part, plan)
            n = ps.DATA["splits"][part]["rows"]
            if len(rows["group"]) != n:
                raise ValueError("Incomplete translation input")
            for arm in plan["studies"][study]:
                table = gpu.vocabulary(folder, manifest, cut.codec.source(speaker, part), plan, arm)
                table.decode(gpu.inputs(rows, plan, arm).numpy())
            if part == "train":
                mask = gpu.objective.decisions(
                    rows["answer"], rows["group"], plan["frozen"]["pad"], manifest["stops"][0]
                )
                print("branch", speaker, int(mask.sum()), int(mask.any(1).sum()))
            print(speaker, part, n, flush=True)


def source(study, inputs):
    return {
        "study": study,
        "trainer": ps.committed(TRAINER),
        "runner": ps.committed(Path("scripts/run_v6_contrast.py")),
        "metrics": ps.committed(Path("scripts/v6_translate_metrics.py")),
        "parent_report": ps.committed(Path("scripts/v6_translate_report.py")),
        "report": ps.committed(Path("scripts/v6_contrast_report.py")),
        "files": {
            k: ps.committed(p) if p.suffix == ".py" else ps.digest(p) for k, p in inputs.items()
        },
    }


def outputs(study, job, manifest):
    target = result(study, job)
    recorded = target / "source.json"
    if json.loads(recorded.read_bytes()) != source(study, files(manifest, study)):
        raise ValueError("Training or scoring code changed")
    verify_download(target, job)
    record = json.loads((target / "complete.json").read_bytes())
    if (
        record["source"] != ps.digest(recorded)
        or record["study"] != study
        or record["plan"] != ps.committed(cut.DESIGN)
        or record["inputs"] != ps.committed(cut.receipt("inputs"))
        or "T4" not in record["device"]
        or record["microbatch"] != cut.PLAN["training"]["microbatch"]
        or record["transformers"] != cut.PLAN["frozen"]["transformers"]
    ):
        raise ValueError("Training protocol mismatch")
    return record


def launch(study, preview):
    manifest = cut.inputs()
    inputs = files(manifest, study)
    fingerprints = source(study, inputs)
    print("upload", study, len(inputs), sum(x.stat().st_size for x in inputs.values()), flush=True)
    job = uuid.uuid4().hex
    target = result(study, job)
    if not preview:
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
        "contrast-" + job[:8],
        "--pip",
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
        if preview:
            preview_inputs(folder, manifest, study)
            return
        shutil.copyfile(target / "source.json", folder / "source.json")
        for item in sorted(folder.iterdir()):
            command.extend(["--upload", f"{item}:/content/{item.name}"])
        command.extend(
            [
                "--download",
                f"/content/results:{target}",
                "--download-on-fail",
                "--timeout",
                "15900",
                str(TRAINER.resolve()),
                "--",
                "--job",
                job,
                "--study",
                study,
                "--source",
                ps.digest(target / "source.json"),
            ]
        )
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
