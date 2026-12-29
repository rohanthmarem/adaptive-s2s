import argparse
import copy
import json
import re
import tempfile
import uuid
from pathlib import Path

from scripts import v6_decoder_device as hardware
from scripts import v6_frozen_job as remote
from scripts import v6_prosem as ps
from scripts import v6_tone_data as data
from scripts import v6_tone_gpu as worker
from scripts.run_v6_colab import verify_download
from scripts.v6_study_job import execute

TRAINER = Path("scripts/v6_tone_gpu.py")
RUNNER = Path("scripts/run_v6_tone.py")
STUDY = worker.STUDY
PLAN = data.PLAN
ROOT = data.ROOT
CFG = data.CFG
PRED = PLAN.with_name("tone_readout_predictions.json")
RESULT = PLAN.with_name("tone_readout_validation.json")
TIMEOUT = CFG["execution"]["timeout"]
REFERENCE = "e65b8cf77b76236bbe3b9e3c3e7c8826e849798ea4c46fff9d82e3a5d3cfdf6d"


def folder(job):
    if not isinstance(job, str) or not re.fullmatch("[a-f0-9]{32}", job):
        raise ValueError("Invalid job id")
    return ROOT / "jobs" / job


def remote_fields(receipt):
    plan = {
        k: copy.deepcopy(CFG[k])
        for k in ("study", "backbone", "intervention", "training", "decoding", "checks")
    }
    plan["prompt"] = CFG["inputs"]["prompt"]
    meta = {
        "stops": receipt["stops"],
        "cap": receipt["cap"],
        "files": {p: receipt["files"][p] for p in worker.PARTS},
    }
    worker.settings(plan, meta)
    return plan, meta


def signature(work, locked):
    receipt = data.frozen()
    plan, meta = remote_fields(receipt)
    files = {name: Path("src") / name for name in worker.SOURCE}
    files.update({name + ".py": Path("scripts") / (name + ".py") for name in worker.PROGRAMS})
    for name, item in (("settings.json", plan), ("inputs.json", meta)):
        ps.write_json(work / name, item)
        files[name] = work / name
    for k in worker.PARTS:
        path = data.path(k)
        if path.name != k + "_tone.npz" or path != ROOT / path.name or path.is_symlink():
            raise ValueError("Unregistered numeric asset")
        files[path.name] = path
    checks = (
        RUNNER,
        data.HERE,
        data.INPUTS,
        data.census.HERE,
        data.census.OUTPUT,
        Path("scripts/v6_quartet_contrasts.py"),
        Path("scripts/v6_frozen_job.py"),
        Path("scripts/run_v6_colab.py"),
        Path("scripts/v6_study_job.py"),
    )
    hashes = {
        k: ps.committed(path) if locked and k.endswith(".py") else ps.digest(path)
        for k, path in files.items()
    }
    if (
        set(files) != worker.FILES
        or {k for k in hashes if not k.endswith(".py")} != set(CFG["execution"]["upload"])
        or any(hashes[item["file"]] != item["sha"] for item in meta["files"].values())
        or len({v.name for v in checks}) != len(checks)
    ):
        raise ValueError("Unexpected upload")
    return files, {
        "files": hashes,
        "trainer": hashes[TRAINER.name],
        "study": STUDY,
        "design": ps.committed(PLAN),
        "hardware": hardware.profile("T4"),
        "tokenizer": {"config.json": receipt["tokenizer"]["config.json"]},
        "checks": {p.name: ps.committed(p) for p in checks} if locked else {},
    }


def validate_command(command, stage, target, job):
    files = sorted(k for k in stage.iterdir() if k.name != "colab_entry.py")
    required = [
        "colab-pool",
        "run",
        "--account",
        "auto",
        "--gpu",
        "T4",
        "--session",
        "tonereadout-" + job[:8],
        "--pip",
        "transformers==" + CFG["backbone"]["transformers"],
    ]
    for path in files:
        required.extend(["--upload", f"{path}:/content/{path.name}"])
    required.extend(
        [
            "--download",
            f"/content/results:{target}",
            "--download-on-fail",
            "--timeout",
            "7200",
            str(stage / "colab_entry.py"),
            "--",
            "--job",
            job,
            "--study",
            STUDY,
            "--source",
            ps.digest(target / "source.json"),
        ]
    )
    if command != required:
        raise ValueError("Unexpected study upload or launch arguments")


def request(work, stage, target, job, *, locked=True):
    folder(job)
    payload, header = signature(work, locked)
    command = remote.stage(
        stage,
        target,
        "tonereadout",
        job,
        TRAINER,
        payload,
        header,
        CFG["backbone"]["transformers"],
        TIMEOUT,
    )
    validate_command(command, stage, target, job)
    return command


def validate_stage(stage, head):
    plan, meta = worker.configuration(stage, head, STUDY)
    cfg = worker.settings(plan, meta)
    _, _, train, dev = worker.compile_inputs(stage, meta, cfg)
    if (len(train["prompts"]), len(dev["prompts"]), cfg["cap"]) != (271, 73, 192):
        raise ValueError("Incomplete lexical groups")


def launch(preview):
    if (PRED.exists() or RESULT.exists()) and not preview:
        raise FileExistsError("Validation predictions sealed")
    job = uuid.uuid4().hex
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        stage = work / "stage"
        stage.mkdir()
        target = work / "preview" if preview else folder(job)
        command = request(work, stage, target, job)
        head = json.loads((target / "source.json").read_bytes())
        validate_stage(stage, head)
        print(
            STUDY,
            job,
            command.count("--upload"),
            sum((stage / name).stat().st_size for name in head["files"]),
            flush=True,
        )
        if preview:
            return
        execute(command)
    print("returned", job, round(outputs(job)["seconds"]), flush=True)


def authenticate(record, expected, job, source):
    if (
        record["job"] != job
        or record["source"] != source
        or record["study"] != STUDY
        or record["plan"] != expected["design"]
        or record["inputs"] != expected["files"]["inputs.json"]
        or record["versions"]["transformers"] != CFG["backbone"]["transformers"]
        or record["parameters"] != 752393024
        or record["model_sha"] != REFERENCE
        or record["unchanged"] is not True
        or record["greedy_replay"] is not True
        or set(record["outputs"]) != worker.ARTIFACTS
        or hardware.matched(record) != "T4"
        or not 0 < record["peak_bytes"] < 16 * 1024**3
        or not 0 < record["load_seconds"] < record["seconds"] <= TIMEOUT
    ):
        raise ValueError("Unexpected decoder record")


def outputs(job):
    target = folder(job)
    marker = target / "source.json"
    with tempfile.TemporaryDirectory() as scratch:
        _, expected = signature(Path(scratch), True)
    if json.loads(marker.read_bytes()) != expected:
        raise ValueError("Changed training receipt")
    verify_download(target, job)
    record = json.loads((target / "complete.json").read_bytes())
    authenticate(record, expected, job, ps.digest(marker))
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--preview", action="store_true")
    task.add_argument("--launch", action="store_true")
    launch(parser.parse_args().preview)
