import argparse
import json
import os
import re
import tempfile
import uuid
from pathlib import Path

from scripts import run_v6_tone_rollout as learner
from scripts import v6_decoder_device as hardware
from scripts import v6_frozen_job as remote
from scripts import v6_prosem as ps

STUDY = "tone_branch_development"
PLAN = ps.RESULTS / "tone_branch_development_plan.json"
CFG = json.loads(PLAN.read_bytes())
ROOT = learner.ROOT
WORK = ROOT / "branch_dev"
FIT = ps.RESULTS / "tone_branch_fit.json"
HERE = Path("scripts/run_v6_tone_branch.py")
TRAINER = Path("scripts/v6_tone_branch_gpu.py")
PUBLIC = {
    "inputs.json",
    "settings.json",
    "context.pt",
    "branch.pt",
    "rotated.pt",
    "dev_tone.npz",
    "initial_tone.npz",
}
TIMEOUT = CFG["hardware"]["timeout"]
ARMS = ("branch", "rotated")
exact = learner.exact


def folder(job):
    if not isinstance(job, str) or not re.fullmatch(r"[a-f0-9]{32}", job):
        raise ValueError("Invalid collection ID")
    return WORK / job


def controllers(fit):
    impl = fit["implementation"]
    trained = fit["training"]
    if (
        fit["study"] != "tone_branch_fit"
        or fit["collection"] != CFG["training_job"]
        or fit["development_accessed"] is not False
        or fit["promote"] is not False
        or impl["deterministic"] is not True
        or impl["threads"] != 1
        or impl["device"] != "cpu"
        or trained["parameters"] != 16416
        or set(trained["arms"]) != set(ARMS)
        or set(fit["checkpoints"]) != {"initial", *ARMS}
        or trained["initial"] != fit["checkpoints"]["initial"]["state"]
    ):
        raise ValueError("Unverified fit")
    result = {}
    for name in ARMS:
        record = fit["checkpoints"][name]
        run = trained["arms"][name]
        if (
            not re.fullmatch("[a-f0-9]{64}", record["state"])
            or run["state"] != record["state"]
            or run["start"] != trained["initial"]
            or run["steps"] != 48
            or type(run["accepted"]) is not int
            or not 0 <= run["accepted"] <= 48
            or run["accepted"] + run["blocked"] != 48
            or run["max_nll_excess"] > 0
            or not 0 < record["bytes"] <= 500000
        ):
            raise ValueError("Unmatched frozen controller")
        result[name] = record["state"]
    return result


def signature(work):
    checks = {
        p.name: ps.committed(p)
        for p in (PLAN, FIT, HERE, TRAINER, learner.HERE, learner.PRED, learner.INPUTS)
    }
    saved = json.loads(FIT.read_bytes())
    states = controllers(saved)
    tag = CFG["training_job"]
    directory = learner.folder(tag)
    if (
        CFG["study"] != STUDY
        or CFG["hardware"] != learner.CFG["hardware"]
        or CFG["anchor"] != learner.CFG["anchor"]
        or saved["worker"] != learner.outputs(tag)
        or saved["worker_sha256"] != ps.digest(directory / "complete.json")
        or any(ps.committed(Path(k)) != v for k, v in saved["sources"].items())
    ):
        raise ValueError("Changed training dependencies")
    origin = work / "origin"
    origin.mkdir()
    prior, previous = learner.signature(origin)
    source = json.loads(prior["inputs.json"].read_bytes())
    receipt = json.loads(learner.INPUTS.read_bytes())
    if (
        receipt["files"]["dev"] != CFG["development"]
        or receipt["files"]["initial"] != CFG["initialization"]
    ):
        raise ValueError("Changed evaluation inputs")
    source.update(files={p: receipt["files"][p] for p in ("dev", "initial")}, states=states)
    ps.write_json(work / "inputs.json", source)
    files = {
        k: v
        for k, v in prior.items()
        if k.endswith(".py") or k in ("settings.json", "context.pt", "initial_tone.npz")
    }
    files[TRAINER.name] = TRAINER
    files["inputs.json"] = work / "inputs.json"
    files["dev_tone.npz"] = exact(ROOT / "dev_tone.npz", CFG["development"]["sha"])
    for k in states:
        path = directory / "fit" / (k + ".pt")
        item = saved["checkpoints"][k]
        if path.stat().st_size != item["bytes"]:
            raise ValueError("Changed controller size")
        files[path.name] = exact(path, item["sha256"])
    if (
        len(files) != 20
        or {k for k in files if not k.endswith(".py")} != PUBLIC
        or PUBLIC != set(CFG["public_artifacts"])
    ):
        raise ValueError("Unregistered upload")
    hashes = {k: ps.digest(v) for k, v in files.items()}
    parent = json.loads(learner.PRED.read_bytes())["training_receipt"]
    return files, {
        "study": STUDY,
        "design": checks[PLAN.name],
        "checks": checks,
        "files": hashes,
        "trainer": hashes[TRAINER.name],
        "tokenizer": previous["tokenizer"],
        "hardware": hardware.profile("T4"),
        "states": states
        | {"base": parent["model_sha"], "context": parent["training"]["context"]["final"]},
    }


def request(work, target, job):
    folder(job)
    stage = work / "stage"
    stage.mkdir()
    files, header = signature(work)
    cmd = remote.stage(
        stage,
        target,
        "tonebranch",
        job,
        TRAINER,
        files,
        header,
        CFG["hardware"]["model"]["transformers"],
        TIMEOUT,
    )
    expected = [
        "colab-pool",
        "run",
        "--account",
        "auto",
        "--gpu",
        "T4",
        "--session",
        "tonebranch-" + job[:8],
        "--pip",
        "transformers==5.27.1",
    ]
    uploads = {Path(k).parts[0] for k in header["files"]} | {"source.json"}
    for name in sorted(uploads):
        expected += ["--upload", f"{stage / name}:/content/{name}"]
    expected += [
        "--download",
        f"/content/results:{target}",
        "--download-on-fail",
        "--timeout",
        str(TIMEOUT),
        str(stage / "colab_entry.py"),
        "--",
        "--job",
        job,
        "--study",
        STUDY,
        "--source",
        ps.digest(target / "source.json"),
    ]
    if cmd != expected:
        raise ValueError("Unexpected launch, transfer or hardware")
    return cmd


def attest(record, header, job, source, root):
    t = record["teacher"]
    if (
        record["source"] != source
        or record["job"] != job
        or record["study"] != STUDY
        or record["plan"] != header["design"]
        or record["inputs"] != header["files"]["inputs.json"]
        or record["parameters"] != 752393024
        or record["versions"]["transformers"] != "5.27.1"
        or record["hardware"] != header["hardware"]
        or record["hardware"] != hardware.profile("T4")
        or "T4" not in record["device"].split()
        or record["context_sha"] != CFG["anchor"]["state"]
        or record["model_sha"] != CFG["anchor"]["model_sha"]
        or record["unchanged"] is not True
        or record["duplicate_anchor"] is not True
        or not 0 < record["peak_bytes"] < 16 * 1024**3
        or not 0 < record["load_seconds"] < record["seconds"] <= TIMEOUT
        or not 0 <= t["max_error"] <= 1e-4
        or not 0 <= t["selected_gold_error"] <= 1e-4
        or record["fidelity"]["first_token_match"] is not True
        or not all(0 <= record["fidelity"][key] <= 0.02 for key in ("incremental", "suffix"))
        or record["states"] != header["states"]
        or t["queries"] != 73
        or record["queries"] != 73
        or record["paths"] != 876
        or not 0 < record["generation_seconds"] <= record["seconds"]
        or t["tokens"] != 32112
        or not 1168 <= t["positions_checked"] <= 9344
        or not 0 <= t["opportunities"] <= 1168
        or set(record["outputs"]) != {"teacher.npz", "paths.npz"}
    ):
        raise ValueError("Unverified development run")
    for name, sha in record["outputs"].items():
        exact(root / name, sha)


def outputs(job):
    root = folder(job)
    with tempfile.TemporaryDirectory() as work:
        _, expected = signature(Path(work))
    marker = root / "source.json"
    if json.loads(marker.read_bytes()) != expected:
        raise ValueError("Changed source manifest")
    record = json.loads((root / "complete.json").read_bytes())
    attest(record, expected, job, ps.digest(marker), root)
    return record


def launch(preview):
    job = uuid.uuid4().hex
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch) if preview else WORK / ("stage_" + job)
        if not preview:
            work.mkdir(parents=True)
        target = work / "preview" if preview else folder(job)
        command = request(work, target, job)
        print(STUDY, job, command.count("--upload"), ps.digest(target / "source.json"), flush=True)
        if not preview:
            os.execvpe(
                command[0],
                command,
                os.environ
                | {
                    "PYTHONUNBUFFERED": "1",
                    "COLAB_CLI_REQUEST_TIMEOUT": "120",
                    "COLAB_CLI_ASSIGN_RETRIES": "0",
                },
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--preview", action="store_true")
    group.add_argument("--launch", action="store_true")
    group.add_argument("--audit")
    args = parser.parse_args()
    if args.audit:
        print(outputs(args.audit)["teacher"])
    else:
        launch(args.preview)
