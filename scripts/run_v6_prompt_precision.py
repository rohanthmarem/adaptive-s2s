import argparse
import json
import tempfile
import uuid
from pathlib import Path

import numpy as np
import torch

from scripts import run_v6_speech_prompt as prior
from scripts import v6_prompt_precision_gpu as gpu
from scripts import v6_speech_prompt_report as previous

ps = prior.ps
PATH = ps.RESULTS / "prompt_precision_plan.json"
STOP = PATH.with_name("speech_prompt_replay_stop.json")
DESIGN = json.loads(PATH.read_bytes())
STUDY = gpu.STUDY
PREDICTIONS = PATH.with_name("prompt_precision_predictions.json")
RESULTS = PATH.with_name("prompt_precision_test.json")
TRAINER = Path("scripts/v6_prompt_precision_gpu.py")
RUNNER = Path("scripts/run_v6_prompt_precision.py")
REPORT = Path("scripts/v6_prompt_precision_report.py")
MODULE = Path("src/inkling_duplex/anchored_prompt.py")
TIMEOUT = 1100
folder = prior.folder


def rules(d):
    fields = {
        "new_fit": False,
        "rows": 15,
        "candidates": 5,
        "strict_model_hash": True,
        "timeout": TIMEOUT,
        "target": "T4",
    }
    if (
        d["study"] != STUDY
        or d["endpoint"] != prior.PLAN["evaluation"]
        or any(d["execution"][k] != v for k, v in fields.items())
        or d["controls"]["max_abs_logp"] != 1e-5
        or d["controls"]["same_margin"] != previous.metrics.MARGIN
        or d["intervention"]["new_weights"] != 0
        or d["intervention"]["selection_changes"] != 0
    ):
        raise ValueError("Unexpected precision study settings")


def accept_stop(fn):
    try:
        fn()
    except ValueError as exc:
        if str(exc) != "Template scores or ordering differ":
            raise
        return
    raise ValueError("Registered projection failure did not reproduce")


def stopped():
    rules(DESIGN)
    if ps.checked(PATH, ps.committed(PATH)) != DESIGN or any(
        ps.committed(Path(p)) != sha for p, sha in DESIGN["pins"].items()
    ):
        raise ValueError("Changed prior study")
    stop = ps.checked(STOP, DESIGN["pins"][str(STOP)])
    job = DESIGN["job"]
    record = prior.outputs(job)
    root = folder(job)
    if (
        stop["job"] != job
        or stop["status"] != "blocked"
        or stop["score"] is not None
        or stop["receipt"] != ps.digest(root / "complete.json")
        or stop["outputs"] != record["outputs"]
        or stop["reference"] != ps.committed(previous.centroid_job.PREDICTIONS)
        or stop["design"] != ps.committed(prior.DESIGN)
        or stop["expected_max_abs"] != 1e-5
        or stop["validation_only"] != {k: v["selected"] for k, v in record["arms"].items()}
    ):
        raise ValueError("Previous rejection must be preserved")
    accept_stop(lambda: previous.audit(root, record, prior.data.read(prior.data.INPUTS)))
    return record


def allowed(payload, expected):
    if (
        set(payload) != expected
        or {k for k in payload if not k.endswith(".py")} != gpu.ARCHIVES
        or any(".." in Path(k).parts or Path(k).is_absolute() for k in payload)
    ):
        raise ValueError(
            "Projection replay only accepts frozen artifacts and the unique test prompts"
        )


def materials(work, locked):
    record = stopped()
    root = folder(record["job"])
    old = prior.files(work)
    parent = prior.signature(old, locked=True)
    if parent != json.loads((root / "source.json").read_bytes()):
        raise ValueError("Parent training signature changed")
    drop = {"train_code.npz", "val_code.npz"}
    added = {
        TRAINER.name: TRAINER,
        "inkling_duplex/anchored_prompt.py": MODULE,
        "precision.json": PATH,
        "stop.json": STOP,
    }
    selected = {k + ".pt": root / (k + ".pt") for k in gpu.previous.VARIANTS}
    files = {k: p for k, p in old.items() if k not in drop} | added | selected
    allowed(files, (set(parent["files"]) - drop) | set(added) | set(selected))
    hashes = {k: v for k, v in parent["files"].items() if k not in drop}
    hashes.update({k: ps.committed(p) if locked else ps.digest(p) for k, p in added.items()})
    hashes.update({k: record["outputs"][k] for k in selected})
    if any(p.is_symlink() or ps.digest(p) != hashes[k] for k, p in files.items()):
        raise ValueError("Changed projected inputs")
    checks = parent["checks"] | {
        p.name: (ps.committed(p) if locked else ps.digest(p)) for p in (RUNNER, REPORT)
    }
    signature = parent | {
        "study": STUDY,
        "files": hashes,
        "checks": checks,
        "design": hashes["precision.json"],
        "trainer": hashes[TRAINER.name],
    }
    return files, signature


def validate_command(command):
    required = {"--account": "auto", "--gpu": "T4", "--study": STUDY, "--timeout": str(TIMEOUT)}
    if (
        command[:6] != ["colab-pool", "run", "--account", "auto", "--gpu", "T4"]
        or command.count("--download") != 1
        or any(
            command.count(k) != 1 or command[command.index(k) + 1 : command.index(k) + 2] != [v]
            for k, v in required.items()
        )
    ):
        raise ValueError("Unexpected account, study, timeout or device")


def request(work, stage, target, job, *, locked=True):
    folder(job)
    payload, header = materials(work, locked)
    cmd = prior.remote.stage(
        stage,
        target,
        "precision",
        job,
        TRAINER,
        payload,
        header,
        prior.PLAN["backbone"]["transformers"],
        TIMEOUT,
    )
    validate_command(cmd)
    return cmd


def preview(root, header):
    _, _, manifest, cfg, _ = gpu.configuration(root, header, STUDY)
    data = gpu.native.cross(gpu.native.load(root, manifest["files"]["test"], "test", cfg))
    centers = torch.from_numpy(np.load(root / "centroids.npy", allow_pickle=False))
    gpu.previous.acoustic.check(centers)
    for arm in gpu.previous.VARIANTS:
        record = torch.load(root / (arm + ".pt"), map_location="cpu", weights_only=True)
        layer = gpu.previous.SpeechPrompt.restore(record)
        if layer.variant != arm or len(layer.source) != len(centers):
            raise ValueError("Selection changed")
    batches = gpu.geometry(data, cfg)
    print({k: [len(b) for b in v] for k, v in batches.items()}, flush=True)


def launch(dry):
    if PREDICTIONS.exists() and not dry:
        raise FileExistsError("Test prediction bank sealed")
    job = uuid.uuid4().hex
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        root = work / "stage"
        root.mkdir()
        target = work / "preview" if dry else folder(job)
        command = request(work, root, target, job, locked=True)
        header = json.loads((target / "source.json").read_bytes())
        print(
            STUDY,
            job,
            command.count("--upload"),
            sum((root / k).stat().st_size for k in header["files"]),
            flush=True,
        )
        if dry:
            preview(root, header)
            return
        prior.parent.execute(command)
    print("returned", job, round(outputs(job)["seconds"]), flush=True)


FIRST_DOWNLOAD = "eed7f7247d6c4accbdf1f0d907cb1ade"
FIRST_RUNNER = "8063f546e5cbb9bac31b95e6eaf5dd33a63cb3ca344ba85473461e746c675123"
FIRST_SOURCE = "14701eceb5c1769300f3494a96261c0d67a1cc3ff379f4b3ae772aa90c433569"
FIRST_RECEIPT = "ae96f34b8c74954da4714006cfd46f86a8d93d3b52af3dc6f2485bb4f3e7bfdb"


def check_source(target, job, expected):
    marker = target / "source.json"
    receipt = target / "complete.json"
    if target.is_symlink() or marker.is_symlink() or not marker.is_file():
        raise ValueError("Missing registered trial inputs")
    if job == FIRST_DOWNLOAD:
        if (
            ps.digest(marker) != FIRST_SOURCE
            or receipt.is_symlink()
            or not receipt.is_file()
            or ps.digest(receipt) != FIRST_RECEIPT
            or expected["checks"][RUNNER.name] != ps.committed(RUNNER)
        ):
            raise ValueError("The first inference download changed")
        expected = expected | {"checks": expected["checks"] | {RUNNER.name: FIRST_RUNNER}}
    if json.loads(marker.read_bytes()) != expected:
        raise ValueError("Changed registered reply trial")


def inference_receipt(target, job):
    required = gpu.names()
    if (
        target.is_symlink()
        or not target.is_dir()
        or {p.name for p in target.iterdir()} != required | {"complete.json", "source.json"}
        or any(p.is_symlink() or not p.is_file() for p in target.iterdir())
    ):
        raise ValueError("Unexpected prediction files")
    record = json.loads((target / "complete.json").read_bytes())
    hashes = record.get("outputs")
    if (
        record.get("job") != job
        or not isinstance(hashes, dict)
        or set(hashes) != required
        or any(ps.digest(target / name) != hashes[name] for name in required)
    ):
        raise ValueError("Incomplete or mismatched prediction bank")
    return record


def outputs(job):
    target = folder(job)
    marker = target / "source.json"
    with tempfile.TemporaryDirectory() as scratch:
        _, expected = materials(Path(scratch), locked=True)
    check_source(target, job, expected)
    record = inference_receipt(target, job)
    if (
        record["job"] != job
        or record["source"] != ps.digest(marker)
        or record["study"] != STUDY
        or record["plan"] != ps.committed(PATH)
        or record["inputs"] != ps.committed(prior.data.INPUTS)
        or record["versions"]["transformers"] != prior.data.PLAN["backbone"]["transformers"]
        or record["parameters"] != prior.data.corpus.read("mechanism_predictions")["lm_parameters"]
        or prior.hardware.matched(record) != "T4"
        or set(record["outputs"]) != gpu.names()
        or record["previous"] != DESIGN["job"]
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
