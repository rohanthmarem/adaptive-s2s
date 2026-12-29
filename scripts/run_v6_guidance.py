import argparse
import json
import tempfile
import uuid
from pathlib import Path

from scripts import run_v6_direction as origin

base = origin.base
ps = origin.ps
slots = origin.slots
DESIGN = slots.DESIGN.with_name("guidance_plan.json")
PLAN = json.loads(DESIGN.read_bytes())
TRAINER = Path("scripts/v6_guidance_gpu.py")
REPORT = Path("scripts/v6_guidance_report.py")
CORE = Path("src/inkling_duplex/acoustic_guidance.py")
STUDY = PLAN["study"]
PREDICTIONS = DESIGN.with_name("guidance_predictions.json")
RESULTS = DESIGN.with_name("guidance_test.json")
checkpoint = origin.checkpoint


def folder(job):
    if not isinstance(job, str) or uuid.UUID(hex=job).hex != job:
        raise ValueError("Invalid guidance receipt identifier")
    return slots.ROOT / "guidance" / job


def files():
    prior = origin.files()
    assets = {
        TRAINER.name: TRAINER,
        "inkling_duplex/acoustic_guidance.py": CORE,
        "guidance.json": DESIGN,
    }
    if (
        ps.checked(DESIGN, ps.committed(DESIGN)) != PLAN
        or set(prior) & set(assets)
        or PLAN["execution"]["runtime_seconds"] != 3800
        or len(PLAN["pins"]) != 14
        or any(ps.committed(Path(p)) != h for p, h in PLAN["pins"].items())
        or any(k.endswith((".pt", ".npz")) for k in assets)
    ):
        raise ValueError("Unverified speech guidance inputs")
    return prior | assets


def source(data):
    previous = origin.source(data)
    return previous | {
        "study": STUDY,
        "runner": ps.committed(Path("scripts/run_v6_guidance.py")),
        "trainer": ps.committed(TRAINER),
        "checks": previous["checks"]
        | {
            "direction_runner": previous["runner"],
            "direction_trainer": previous["trainer"],
            "guidance_report": ps.committed(REPORT),
            "guidance_core": ps.committed(CORE),
            "direction_predictions": ps.committed(origin.PREDICTIONS),
            "direction_scores": ps.committed(origin.RESULTS),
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
            "speechguidance",
            job,
            TRAINER,
            payload,
            signature,
            base.scale.corpus.PLAN["frozen"]["transformers"],
            PLAN["execution"]["runtime_seconds"],
        )
        print(
            STUDY,
            job,
            command.count("--upload"),
            sum(p.stat().st_size for p in payload.values()),
            flush=True,
        )
        if preview:
            from scripts import v6_guidance_gpu as worker

            packed = worker.configuration(stage, signature, STUDY)
            held, bank = worker.parent.load(stage, packed)
            print("test", list(held["small"].shape), sorted(bank), flush=True)
            return
        origin.execute(command)
    print("returned", job, round(outputs(job)["seconds"]), flush=True)


def download(root, job, expected):
    names = {f"{arm}.npz" for arm in PLAN["arms"]}
    marker = root / "source.json"
    receipt = root / "complete.json"
    if (
        PLAN["execution"]["training"] is not False
        or {p.name for p in root.iterdir()} != names | {marker.name, receipt.name}
        or any(not p.is_file() or p.is_symlink() for p in root.iterdir())
    ):
        raise ValueError("Expected exactly the frozen prediction files and receipts")
    source_hash = ps.digest(marker)
    if json.loads(marker.read_bytes()) != expected:
        raise ValueError("Changed acoustic guidance payload")
    record = json.loads(receipt.read_bytes())
    if (
        record["job"] != job
        or record["source"] != source_hash
        or set(record["outputs"]) != names
        or any(ps.digest(root / name) != record["outputs"][name] for name in names)
    ):
        raise ValueError("Invalid speech prediction download")
    return record


def outputs(job):
    root = folder(job)
    record = download(root, job, source(files()))
    model = base.scale.corpus.PLAN
    if (
        record["study"] != STUDY
        or record["plan"] != ps.committed(DESIGN)
        or record["inputs"] != ps.committed(slots.INPUTS)
        or record["versions"]["transformers"] != model["frozen"]["transformers"]
        or record["parameters"] != base.scale.corpus.read("mechanism_predictions")["lm_parameters"]
        or base.hardware.matched(record) != "T4"
        or not 0
        < record["load_seconds"]
        < record["seconds"]
        <= PLAN["execution"]["runtime_seconds"]
    ):
        raise ValueError("Invalid speech inference receipt")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--preview", action="store_true")
    task.add_argument("--launch", action="store_true")
    launch(parser.parse_args().preview)
