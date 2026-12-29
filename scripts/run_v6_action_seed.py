import argparse
import json
import tempfile
import uuid
from pathlib import Path

from scripts import run_v6_native_code as prior
from scripts import v6_action_seed_data as data
from scripts import v6_action_seed_gpu as worker

ps = data.ps
TRAINER = Path("scripts/v6_action_seed_gpu.py")
RUNNER = Path("scripts/run_v6_action_seed.py")
REPORT = Path("scripts/v6_action_seed_score.py")
STUDY = worker.STUDY
TIMEOUT = data.CFG["execution"]["timeout"]


def folder(job):
    prior.folder(job)
    return data.ROOT / "jobs" / job


def files(work):
    receipt = data.frozen()
    stamp = {k: receipt[k] for k in ("design", "files", "stops", "initial")}
    plan = data.settings()
    worker.settings(plan, stamp)
    config = work / "settings.json"
    numeric = work / "inputs.json"
    ps.write_json(config, plan)
    ps.write_json(numeric, stamp)
    payload = {name: Path("src") / name for name in worker.SOURCE}
    payload.update({p + ".py": Path("scripts") / (p + ".py") for p in worker.PROGRAMS})
    for part in worker.PARTS:
        path = data.source.path(part)
        if path.name != part + "_code.npz" or path.name != stamp["files"][part]["file"]:
            raise ValueError("Unknown development partition")
        payload[path.name] = path
    return payload | {
        "initial.npz": data.WORDS,
        "settings.json": config,
        "inputs.json": numeric,
    }, receipt


def signature(work, locked):
    payload, receipt = files(work)
    hashes = {
        k: (ps.committed(v) if locked and k.endswith(".py") else ps.digest(v))
        for k, v in payload.items()
    }
    verify = (
        RUNNER,
        REPORT,
        data.HERE,
        data.INPUTS,
        prior.RUNNER,
        Path("scripts/v6_frozen_job.py"),
        Path("scripts/run_v6_colab.py"),
        Path("scripts/v6_study_job.py"),
    )
    if set(hashes) != worker.FILES or len(verify) != len({p.name for p in verify}):
        raise ValueError("Missing worker or verifier")
    header = {
        "files": hashes,
        "trainer": hashes[TRAINER.name],
        "study": STUDY,
        "design": ps.committed(data.PLAN),
        "hardware": prior.hardware.profile("T4"),
        "tokenizer": {"config.json": receipt["tokenizer"]["config.json"]},
        "checks": {p.name: ps.committed(p) for p in verify} if locked else {},
    }
    return payload, header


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
        "actionseed-" + job[:8],
        "--pip",
        "transformers==" + data.CFG["backbone"]["transformers"],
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
    command = prior.remote.stage(
        stage,
        target,
        "actionseed",
        job,
        TRAINER,
        payload,
        header,
        data.CFG["backbone"]["transformers"],
        TIMEOUT,
    )
    validate_command(command, stage, target, job)
    return command


def launch(preview):
    if (data.PRED.exists() or data.RESULT.exists()) and not preview:
        raise FileExistsError("Validation predictions sealed")
    job = uuid.uuid4().hex
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        stage = work / "stage"
        stage.mkdir()
        target = work / "preview" if preview else folder(job)
        command = request(work, stage, target, job)
        head = json.loads((target / "source.json").read_bytes())
        plan, stamp = worker.configuration(stage, head, STUDY)
        cfg = worker.settings(plan, stamp)
        for part, item in stamp["files"].items():
            batch = worker.native.load(stage, item, part, cfg)
            if part == "val":
                worker.scenarios(batch)
        worker.seeds.verify(worker.read_bank(stage, stamp["initial"]), worker.seeds.VOCAB)
        print(
            STUDY,
            job,
            command.count("--upload"),
            sum((stage / name).stat().st_size for name in head["files"]),
            flush=True,
        )
        if preview:
            return
        prior.execute(command)
    print("returned", job, round(outputs(job)["seconds"]), flush=True)


def outputs(job):
    target = folder(job)
    marker = target / "source.json"
    with tempfile.TemporaryDirectory() as scratch:
        _, expected = signature(Path(scratch), True)
    if json.loads(marker.read_bytes()) != expected:
        raise ValueError("Changed action initialization trial")
    prior.verify_download(target, job)
    record = json.loads((target / "complete.json").read_bytes())
    if (
        record["job"] != job
        or record["source"] != ps.digest(marker)
        or record["study"] != STUDY
        or record["plan"] != expected["design"]
        or record["inputs"] != expected["files"]["inputs.json"]
        or record["versions"]["transformers"] != data.CFG["backbone"]["transformers"]
        or record["parameters"] != data.corpus.read("mechanism_predictions")["lm_parameters"]
        or prior.hardware.matched(record) != "T4"
        or not 0 < record["peak_bytes"] < 16 * 1024**3
        or not 0 < record["load_seconds"] < record["seconds"] <= TIMEOUT
    ):
        raise ValueError("Unexpected trainer receipt")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--preview", action="store_true")
    task.add_argument("--launch", action="store_true")
    launch(parser.parse_args().preview)
