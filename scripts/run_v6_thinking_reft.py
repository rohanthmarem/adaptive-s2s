import argparse
import json
import tempfile
import uuid
from pathlib import Path

from scripts import run_v6_native_code as prior
from scripts import v6_action_seed_data as data
from scripts import v6_thinking_reft_gpu as worker

ps = data.ps
TRAINER = Path("scripts/v6_thinking_reft_gpu.py")
RUNNER = Path("scripts/run_v6_thinking_reft.py")
REPORT = Path("scripts/v6_thinking_reft_report.py")
STUDY = worker.STUDY
ROOT = data.corpus.ROOT / "thinking_reft"
PLAN = data.PLAN.with_name("thinking_reft_plan_v2.json")
CFG = json.loads(PLAN.read_bytes())
PRED = PLAN.with_name("thinking_reft_predictions.json")
RESULT = PLAN.with_name("thinking_reft_validation.json")
TIMEOUT = CFG["execution"]["timeout"]


def folder(job):
    prior.folder(job)
    return ROOT / "jobs" / job


def manifest(receipt):
    if receipt["parent"] != CFG["inputs"]["parent_index_sha256"]:
        raise ValueError("Unrecognized parent language splits")
    return {"design": ps.committed(PLAN), "files": receipt["files"], "stops": receipt["stops"]}


def files(work):
    receipt = data.frozen()
    stamp = manifest(receipt)
    if json.loads(PLAN.read_bytes()) != CFG or any(
        ps.committed(Path(p)) != sha for p, sha in CFG["pins"].items()
    ):
        raise ValueError("Changed protocol dependencies")
    worker.settings(CFG, stamp)
    numeric = work / "inputs.json"
    ps.write_json(numeric, stamp)
    payload = {name: Path("src") / name for name in worker.SOURCE}
    payload.update({p + ".py": Path("scripts") / (p + ".py") for p in worker.PROGRAMS})
    for part in worker.PARTS:
        path = data.source.path(part)
        if path.name != part + "_code.npz" or path.name != stamp["files"][part]["file"]:
            raise ValueError("Unknown development partition")
        payload[path.name] = path
    return payload | {
        "settings.json": PLAN,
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
        Path("scripts/v6_reply_batch_audit.py"),
        Path("experiments/encoder_v6/reply_batch_audit_plan.json"),
        prior.RUNNER,
        Path("scripts/v6_frozen_job.py"),
        Path("scripts/run_v6_colab.py"),
        Path("scripts/v6_study_job.py"),
    )
    if (
        set(hashes) != worker.FILES
        or len(verify) != len({p.name for p in verify})
        or {k: v for k, v in hashes.items() if k.endswith(".py")} != CFG["worker_pins"]
        or {k for k in hashes if not k.endswith(".py")} != set(CFG["inputs"]["remote"])
        or any(hashes[part + "_code.npz"] != item["sha"] for part, item in receipt["files"].items())
    ):
        raise ValueError("Missing worker or verifier")
    header = {
        "files": hashes,
        "trainer": hashes[TRAINER.name],
        "study": STUDY,
        "design": ps.committed(PLAN),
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
        "thinkingreft-" + job[:8],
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
    command = prior.remote.stage(
        stage,
        target,
        "thinkingreft",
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
    plan, stamp = worker.configuration(stage, head, STUDY)
    cfg = worker.settings(plan, stamp)
    seen = set()
    for part in worker.PARTS:
        batch = worker.language(stage, stamp, part, cfg)
        prompts = {tuple(row[row != cfg["pad"]].tolist()) for row in batch["audio"]}
        if len(prompts) != plan["cohort"][part]["scripts"] or prompts & seen:
            raise ValueError("Unexpected prompt coverage or overlap")
        seen.update(prompts)
        if part == "val":
            worker.baseline.scenarios(batch)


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
        prior.execute(command)
    print("returned", job, round(outputs(job)["seconds"]), flush=True)


def outputs(job):
    target = folder(job)
    marker = target / "source.json"
    with tempfile.TemporaryDirectory() as scratch:
        _, expected = signature(Path(scratch), True)
    if json.loads(marker.read_bytes()) != expected:
        raise ValueError("Changed context intervention trial")
    prior.verify_download(target, job)
    record = json.loads((target / "complete.json").read_bytes())
    if (
        record["job"] != job
        or record["source"] != ps.digest(marker)
        or record["study"] != STUDY
        or record["plan"] != expected["design"]
        or record["inputs"] != expected["files"]["inputs.json"]
        or record["versions"]["transformers"] != CFG["backbone"]["transformers"]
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
