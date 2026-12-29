import argparse
import json
import tempfile
import uuid
from pathlib import Path

from scripts import run_v6_direction as origin
from scripts import v6_speech_centroids_data as centroids
from scripts import v6_speech_centroids_gpu as worker

base = origin.base
ps = origin.ps
slots = origin.slots
DESIGN = centroids.DESIGN
PLAN = centroids.PLAN
TRAINER = Path("scripts/v6_speech_centroids_gpu.py")
REPORT = Path("scripts/v6_speech_centroids_report.py")
CORE = Path("src/inkling_duplex/speech_centroids.py")
STUDY = PLAN["study"]
PREDICTIONS = DESIGN.with_name("speech_centroids_predictions.json")
RESULTS = DESIGN.with_name("speech_centroids_test.json")
checkpoint = origin.checkpoint


def folder(job):
    if not isinstance(job, str) or uuid.UUID(hex=job).hex != job:
        raise ValueError("Invalid centroid receipt identifier")
    return centroids.ROOT / job


def files():
    prior = origin.files()
    receipt = centroids.prepare()
    assets = {
        TRAINER.name: TRAINER,
        "inkling_duplex/speech_centroids.py": CORE,
        "centroids.json": DESIGN,
        "centroids.npy": centroids.TABLE,
        "centroids_inputs.json": centroids.INPUTS,
    }
    if (
        set(prior) & set(assets)
        or PLAN["execution"]["runtime_seconds"] != 3800
        or {name for name in prior if not name.endswith((".py", ".json"))}
        != {"test_small.npz", "test_language.npz", "direction.npz", "frozen.pt"}
        or receipt["table"]["sha"] != ps.digest(centroids.TABLE)
    ):
        raise ValueError("Unverified speech centroid inputs")
    return prior | assets


def source(data):
    archive = "centroids.npy"
    if (
        data.get(archive) != centroids.TABLE
        or data.get("centroids_inputs.json") != centroids.INPUTS
    ):
        raise ValueError("Expected the committed centroid receipt and its local artifact")
    receipt = ps.checked(centroids.INPUTS, ps.committed(centroids.INPUTS))
    digest = ps.digest(centroids.TABLE)
    if receipt["table"]["file"] != archive or receipt["table"]["sha"] != digest:
        raise ValueError("Centroid archive differs from the training receipt")
    previous = origin.source({k: v for k, v in data.items() if k != archive})
    return previous | {
        "files": previous["files"] | {archive: digest},
        "study": STUDY,
        "runner": ps.committed(Path("scripts/run_v6_speech_centroids.py")),
        "trainer": ps.committed(TRAINER),
        "checks": previous["checks"]
        | {
            "direction_runner": previous["runner"],
            "direction_trainer": previous["trainer"],
            "speech_centroids_report": ps.committed(REPORT),
            "speech_centroids_core": ps.committed(CORE),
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
            "speechcentroids",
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
            packed = worker.configuration(stage, signature, STUDY)
            held, bank = worker.parent.load(stage, packed)
            centers = worker.templates(stage)
            for name in worker.output_names(PLAN):
                fields, _ = worker.inputs(name, held, centers, bank[worker.PRIMARY])
                if len(fields["small"]) != worker.rows(name):
                    raise ValueError("Unexpected physical input count")
            print(
                "test",
                list(held["small"].shape),
                list(centers.shape),
                worker.output_names(PLAN),
                flush=True,
            )
            return
        origin.execute(command)
    print("returned", job, round(outputs(job)["seconds"]), flush=True)


def download(root, job, expected):
    names = {f"{arm}.npz" for arm in worker.output_names(PLAN)}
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
        raise ValueError("Changed centroid payload")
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
        or record["inputs"] != ps.committed(centroids.INPUTS)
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
