import argparse
import json
import tempfile
import uuid
from pathlib import Path

from scripts import run_v6_reply_lora as base
from scripts import v6_context_reply_data as slots

ps = base.ps
PLAN = json.loads(slots.DESIGN.read_bytes())
TRAINER = Path("scripts/v6_context_reply_gpu.py")
REPORT = Path("scripts/v6_context_reply_report.py")
STUDY = PLAN["study"]
PREDICTIONS = slots.DESIGN.with_name("context_reply_predictions.json")
RESULTS = slots.DESIGN.with_name("context_reply_test.json")


def folder(job):
    if not isinstance(job, str) or uuid.UUID(hex=job).hex != job:
        raise ValueError("Invalid job identity")
    return slots.ROOT / "jobs" / job


def checkpoint():
    lock = base.read("small")
    if (
        lock["job"] != PLAN["ancestor"]["job"]
        or lock["outputs"]["paired.pt"] != PLAN["ancestor_sha"]
    ):
        raise ValueError("Unregistered parent adapter")
    path = base.result("small", lock["job"]) / "paired.pt"
    if ps.digest(path) != PLAN["ancestor_sha"]:
        raise ValueError("Changed parent adapter")
    return path


def files():
    record = slots.seal(verify=True)
    if PLAN != slots.design():
        raise ValueError("Unregistered trial")
    payload = base.files(base.scale.base()).copy()
    for part, meta in record["parts"].items():
        del payload[f"{part}_small.npz"]
        asset = slots.path(part)
        if asset.name in payload or asset.name != meta["file"] or ps.digest(asset) != meta["sha"]:
            raise ValueError("Changed context archive")
        payload[asset.name] = asset
    if {k for k in payload if k.endswith(".npz")} != {
        f"{part}_{key}.npz" for part in PLAN["cohort"] for key in ("context", "language")
    } or any(k.endswith(".pt") for k in payload):
        raise ValueError("Unexpected training assets")
    return payload | {
        TRAINER.name: TRAINER,
        "inkling_duplex/context_bridge.py": Path("src/inkling_duplex/context_bridge.py"),
        "v6_contrast_loss.py": Path("scripts/v6_contrast_loss.py"),
        "context.json": slots.DESIGN,
        "slots.json": slots.LOCK,
        "frozen.pt": checkpoint(),
    }


def execute(command):
    if (
        command[:6] != ["colab-pool", "run", "--account", "auto", "--gpu", "T4"]
        or command.count("--account") != 1
        or command.count("--gpu") != 1
    ):
        raise ValueError("Unregistered accelerator or manual account override")
    base.execute(command)


def source(data):
    ancestor = data["frozen.pt"]
    if ancestor != checkpoint():
        raise ValueError("Incorrect parent checkpoint path")
    parent = base.source("small", {k: v for k, v in data.items() if k != "frozen.pt"}, "T4")
    parent["files"]["frozen.pt"] = ps.digest(ancestor)
    return parent | {
        "study": STUDY,
        "runner": ps.committed(Path("scripts/run_v6_context_reply.py")),
        "trainer": ps.committed(TRAINER),
        "checks": parent["checks"]
        | {
            "base_runner": parent["runner"],
            "report": ps.committed(REPORT),
            "reference": ps.committed(base.receipt("small", "test")),
        },
    }


def launch(preview):
    if not preview and PREDICTIONS.exists():
        raise FileExistsError("Predictions already committed")
    payload = files()
    signature = source(payload)
    job = uuid.uuid4().hex
    with tempfile.TemporaryDirectory() as work:
        stage = Path(work) / "payload"
        stage.mkdir()
        out = Path(work) / "preview" if preview else folder(job)
        command = base.remote.stage(
            stage,
            out,
            "contextreply",
            job,
            TRAINER,
            payload,
            signature,
            base.scale.corpus.PLAN["frozen"]["transformers"],
            PLAN["runtime"]["timeout"],
        )
        print(
            STUDY,
            job,
            command.count("--upload"),
            sum(p.stat().st_size for p in payload.values()),
            flush=True,
        )
        if preview:
            from scripts import v6_context_reply_gpu as worker

            packed = worker.configuration(stage, signature, STUDY)
            for split in base.scale.corpus.PLAN["cohort"]:
                for arm in PLAN["training"]:
                    batch = worker.load(stage, packed, split, arm)
                    print(split, arm, list(batch["small"].shape), flush=True)
            return
        execute(command)
    print("returned", job, round(outputs(job)["seconds"]), flush=True)


def outputs(job):
    root = folder(job)
    marker = root / "source.json"
    if json.loads(marker.read_bytes()) != source(files()):
        raise ValueError("Changed multimodal study")
    base.verify_download(root, job)
    record = json.loads((root / "complete.json").read_bytes())
    model = base.scale.corpus.PLAN
    if (
        record["job"] != job
        or record["source"] != ps.digest(marker)
        or record["study"] != STUDY
        or record["plan"] != ps.committed(slots.DESIGN)
        or record["inputs"] != ps.committed(slots.LOCK)
        or record["versions"]["transformers"] != model["frozen"]["transformers"]
        or record["parameters"] != base.scale.corpus.read("mechanism_predictions")["lm_parameters"]
        or base.hardware.matched(record) != "T4"
        or not 0 < record["load_seconds"] < record["seconds"] <= PLAN["runtime"]["timeout"]
    ):
        raise ValueError("Invalid training receipt")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--preview", action="store_true")
    task.add_argument("--launch", action="store_true")
    launch(parser.parse_args().preview)
