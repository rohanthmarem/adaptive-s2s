import argparse
import json
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

from scripts import v6_prosem as ps
from scripts import v6_reply_corpus as cut
from scripts import v6_reply_data as data
from scripts.run_v6_colab import MAX_PART, verify_download

TRAINER = Path("scripts/v6_reply_gpu.py")


def result(study, job):
    if study not in cut.PLAN["studies"] or uuid.UUID(hex=job).hex != job:
        raise ValueError("Unknown English reply experiment")
    return cut.ROOT / "runs" / study / job


def files(manifest, study):
    if (
        manifest["dependencies"] != data.dependencies()
        or manifest["tokenizer"] != data.qd.vocabulary_pins()
    ):
        raise ValueError("English reply inputs have changed")
    sources = [
        "adaptive_s2s/audio_hnet.py",
        "adaptive_s2s/utterance_tokens.py",
        "inkling_duplex/qwen_audio_bridge.py",
        "inkling_duplex/acoustic_generation.py",
        "inkling_duplex/utterance_bridge.py",
        "inkling_duplex/timed_bridge.py",
    ]
    inputs = {
        "inputs.json": cut.receipt("inputs"),
        "plan.json": cut.DESIGN,
        "v6_prosem_qwen_gpu.py": Path("scripts/v6_prosem_qwen_gpu.py"),
        "v6_translate_gpu.py": Path("scripts/v6_translate_gpu.py"),
        **{name: Path("src") / name for name in sources},
    }
    keys = {"language"} | {cut.PLAN["arms"][x][0] for x in cut.PLAN["studies"][study]}
    for split in cut.PLAN["cohort"]:
        for key in sorted(keys):
            record = manifest["inputs"][split]["data"][key]
            name = record["file"]
            path = cut.ROOT / "inputs" / name
            if (
                name != f"{split}_{key}.npz"
                or path.is_symlink()
                or ps.digest(path) != record["sha"]
                or path.stat().st_size > MAX_PART
            ):
                raise ValueError("Unregistered input bundle")
            inputs[name] = path
    return inputs


def source(study, inputs):
    return {
        "study": study,
        "trainer": ps.committed(TRAINER),
        "runner": ps.committed(Path("scripts/run_v6_reply.py")),
        "metrics": ps.committed(Path("scripts/v6_reply_metrics.py")),
        "report": ps.committed(Path("scripts/v6_reply_report.py")),
        "local_checks": {
            name: ps.committed(Path("scripts") / name)
            for name in ("v6_translate_metrics.py", "v6_translate_report.py", "run_v6_colab.py")
        },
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
        or record["transformers"] != cut.PLAN["frozen"]["transformers"]
    ):
        raise ValueError("Training protocol mismatch")
    return record


def launch(study, preview):
    manifest = cut.read("inputs")
    inputs = files(manifest, study)
    fingerprints = source(study, inputs)
    print("upload", study, len(inputs), sum(x.stat().st_size for x in inputs.values()), flush=True)
    if preview:
        from scripts.v6_reply_gpu import loaded

        for split in cut.PLAN["cohort"]:
            arrays = loaded(cut.ROOT / "inputs", split, study, manifest, cut.PLAN)
            print(split, len(arrays["audio"]), sorted(arrays))
        return
    job = uuid.uuid4().hex
    target = result(study, job)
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
        "response-" + job[:8],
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
