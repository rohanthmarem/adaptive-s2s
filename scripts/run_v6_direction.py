import argparse
import json
import tempfile
import uuid
from pathlib import Path

from scripts import run_v6_reply_lora as base
from scripts import v6_direction_data as slots

ps = base.ps
PLAN = json.loads(slots.DESIGN.read_bytes())
TRAINER = Path("scripts/v6_direction_gpu.py")
REPORT = Path("scripts/v6_direction_report.py")
STUDY = PLAN["study"]
PREDICTIONS = slots.DESIGN.with_name("direction_predictions.json")
RESULTS = slots.DESIGN.with_name("direction_test.json")


def folder(job):
    if not isinstance(job, str) or uuid.UUID(hex=job).hex != job:
        raise ValueError("Invalid job identity")
    return slots.ROOT / "jobs" / job


def checkpoint():
    from scripts import run_v6_context_reply as reference

    origin = reference.checkpoint()
    if ps.digest(origin) != PLAN["ancestor_sha"]:
        raise ValueError("Changed reference speech checkpoint")
    return origin


def files():
    receipt = slots.prepare()
    paths = base.files(base.scale.base())
    wanted = {"test_language.npz", "test_small.npz"}
    extras = {f"{part}_{key}.npz" for part in ("train", "val") for key in ("language", "small")}
    if (
        {k for k in paths if k.endswith(".npz")} != wanted | extras
        or any(k.endswith(".pt") for k in paths)
        or ps.digest(slots.VALUES) != receipt["payload"]["sha"]
    ):
        raise ValueError("Unexpected assets in paired steering experiment")
    incoming = {
        TRAINER.name: TRAINER,
        "inkling_duplex/speech_direction.py": Path("src/inkling_duplex/speech_direction.py"),
        "inkling_duplex/context_bridge.py": Path("src/inkling_duplex/context_bridge.py"),
        "v6_contrast_loss.py": Path("scripts/v6_contrast_loss.py"),
        "v6_context_reply_gpu.py": Path("scripts/v6_context_reply_gpu.py"),
        "direction.json": slots.DESIGN,
        "slots.json": slots.INPUTS,
        "direction.npz": slots.VALUES,
        "frozen.pt": checkpoint(),
    }
    if set(incoming) & set(paths):
        raise ValueError("Duplicate asset in speech intervention")
    return {k: p for k, p in paths.items() if k not in extras} | incoming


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
        "runner": ps.committed(Path("scripts/run_v6_direction.py")),
        "trainer": ps.committed(TRAINER),
        "checks": parent["checks"]
        | {
            "base_runner": parent["runner"],
            "origin": ps.committed(Path("scripts/run_v6_context_reply.py")),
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
            "speechdirection",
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
            from scripts import v6_direction_gpu as worker

            packed = worker.configuration(stage, signature, STUDY)
            held, bank = worker.load(stage, packed)
            print("test", list(held["small"].shape), sorted(bank), flush=True)
            return
        execute(command)
    print("returned", job, round(outputs(job)["seconds"]), flush=True)


def download(root, job, expected, history):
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
    if history is not None and job == history["job"]:
        if history["source"] != source_hash or history["completion"] != ps.digest(receipt):
            raise ValueError("Archived speech inference changed")
        expected = expected | {"runner": history["runner"]}
    if json.loads(marker.read_bytes()) != expected:
        raise ValueError("Changed multimodal study")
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
    archive = slots.DESIGN.with_name("direction_download.json")
    history = ps.checked(archive, ps.committed(archive))
    record = download(root, job, source(files()), history)
    model = base.scale.corpus.PLAN
    if (
        record["study"] != STUDY
        or record["plan"] != ps.committed(slots.DESIGN)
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
