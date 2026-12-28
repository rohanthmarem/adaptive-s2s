import argparse
import json
import tempfile
import uuid
from pathlib import Path

from scripts import run_v6_reply_lora as base
from scripts import v6_resolution_slots as slots
from scripts.v6_study_job import execute

ps = base.ps
PLAN = json.loads(slots.DESIGN.read_bytes())
TRAINER = Path("scripts/v6_resolution_reply_gpu.py")
REPORT = Path("scripts/v6_resolution_reply_report.py")
STUDY = "resolution"
PREDICTIONS = slots.DESIGN.with_name("resolution_reply_predictions.json")
RESULTS = slots.DESIGN.with_name("resolution_reply_test.json")


def folder(job):
    if uuid.UUID(hex=job).hex != job:
        raise ValueError("Invalid job identity")
    return slots.ROOT / "jobs" / job


def files():
    stamp = base.scale.base()
    record = slots.verify()
    if (
        ps.checked(slots.DESIGN, ps.committed(slots.DESIGN)) != PLAN
        or PLAN["small_reference"] != base.read("small")["job"]
    ):
        raise ValueError("Changed evaluation design")
    data = base.files(stamp) | {
        TRAINER.name: TRAINER,
        "slots.json": slots.LOCK,
        "resolution.json": slots.DESIGN,
    }
    for split in base.scale.corpus.PLAN["cohort"]:
        earlier = stamp["inputs"][split]["data"]
        for key in ("continued", "wide", "small", "language"):
            saved = earlier[key]
            item = saved["file"]
            path = base.scale.corpus.ROOT / "inputs" / f"{split}_{key}.npz"
            if item != path.name or ps.digest(path) != saved["sha"]:
                raise ValueError("Changed control data")
            data[item] = path
        for key in record["parts"][split]:
            if key == "reversed" and split != "test":
                continue
            path = slots.path(split, key)
            if path.name in data:
                raise ValueError("Overlapping acoustic data")
            data[path.name] = path
    return data


def source(data):
    parent = base.source("small", data, PLAN["device"])
    return parent | {
        "study": STUDY,
        "runner": ps.committed(Path("scripts/run_v6_resolution_reply.py")),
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
            "resolutionreply",
            job,
            TRAINER,
            payload,
            signature,
            base.scale.corpus.PLAN["frozen"]["transformers"],
            PLAN["timeout"],
        )
        print(
            STUDY,
            job,
            command.count("--upload"),
            sum(p.stat().st_size for p in payload.values()),
            flush=True,
        )
        if preview:
            from scripts import v6_resolution_reply_gpu as worker

            packed = worker.configuration(stage, signature, STUDY)
            for split in base.scale.corpus.PLAN["cohort"]:
                for arm in [*PLAN["training"], *(["reversed"] if split == "test" else [])]:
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
        or base.hardware.matched(record) != PLAN["device"]
        or not 0 < record["load_seconds"] < record["seconds"] <= PLAN["timeout"]
    ):
        raise ValueError("Invalid training receipt")
    from scripts import v6_reply_reduction as audit

    audit.verify(record, model["training"]["wiring"]["pairs"])
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--preview", action="store_true")
    task.add_argument("--launch", action="store_true")
    launch(parser.parse_args().preview)
