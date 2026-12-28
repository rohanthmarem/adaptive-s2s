import argparse
import json
import tempfile
import uuid
from pathlib import Path

from scripts import run_v6_contrast as prior
from scripts import v6_frozen_job as remote
from scripts import v6_prosem as ps
from scripts.run_v6_colab import verify_download
from scripts.v6_study_job import execute

TRAINER = Path("scripts/v6_assignment_gpu.py")
DESIGN = ps.RESULTS / "assignment_plan.json"
ROOT = ps.ROOT / "assignment"
PLAN = json.loads(DESIGN.read_bytes())


def receipt(stage):
    if stage not in PLAN["locks"]:
        raise ValueError("Unknown study stage")
    return ps.RESULTS / f"assignment_{stage}.json"


def basis():
    for path, ref in PLAN["pins"].items():
        if ps.committed(Path(path)) != ref:
            raise ValueError(f"Changed baseline {path}")
    return ps.committed(DESIGN)


def seal(stage, result):
    ps.write_json(receipt(stage), {"plan": basis(), "stage": stage, "result": result})


def sealed(stage):
    path = receipt(stage)
    value = ps.checked(path, ps.committed(path))
    if value["plan"] != basis() or value["stage"] != stage:
        raise ValueError("Changed assignment protocol")
    return value["result"]


def manifest():
    packet = prior.cut.inputs()
    return packet | {"parent": packet["plan"], "plan": basis()}


def inputs():
    path = receipt("inputs")
    record = ps.checked(path, ps.committed(path))
    if record != manifest():
        raise ValueError("Changed acoustic or language inputs")
    return record


def result(study, job):
    if study not in PLAN["studies"] or uuid.UUID(hex=job).hex != job:
        raise ValueError("Unknown assignment study or job")
    return ROOT / "runs" / study / job


def files(record, study):
    if study not in PLAN["studies"] or record != inputs():
        raise ValueError("Unknown assignment study or inputs")
    return prior.files(prior.cut.inputs(), "objective") | {
        TRAINER.name: TRAINER,
        "plan.json": DESIGN,
        "inputs.json": receipt("inputs"),
        "v6_assignment_loss.py": Path("scripts/v6_assignment_loss.py"),
    }


def preview_inputs(folder, manifest, study):
    from scripts import v6_assignment_gpu as gpu

    for speaker in ps.SPEAKERS:
        for part in ps.SPLITS:
            rows = gpu.prior.load(folder, manifest, speaker, part, PLAN)
            n = ps.DATA["splits"][part]["rows"]
            if len(rows["group"]) != n:
                raise ValueError("Incomplete assignment input")
            gpu.validate_groups(rows)
            for arm in PLAN["studies"][study]:
                table = gpu.prior.vocabulary(
                    folder, manifest, prior.cut.codec.source(speaker, part), PLAN, arm
                )
                table.decode(gpu.prior.inputs(rows, PLAN, arm).numpy())
            if part == "train":
                grouped = rows["group"]
                edges = gpu.objective.pairs(
                    rows["answer"], grouped, PLAN["frozen"]["pad"], manifest["stops"][0]
                )
                cfg = PLAN["training"]
                for epoch in range(cfg["epochs"]):
                    packs = gpu.objective.batches(
                        grouped,
                        PLAN["study_seeds"][study] + epoch,
                        cfg["group_batch"],
                        cfg["microbatch"],
                    )
                    if sum(len(x) for pack in packs for x in pack) != n:
                        raise ValueError("Wrong example count")
                print("contrasts", speaker, len(edges))
            print(speaker, part, n, flush=True)


def source(study, assets):
    return prior.source(study, assets) | {
        "trainer": ps.committed(TRAINER),
        "runner": ps.committed(Path("scripts/run_v6_assignment.py")),
        "report": ps.committed(Path("scripts/v6_assignment_report.py")),
        "seed": PLAN["study_seeds"][study],
    }


def outputs(study, job, manifest):
    target = result(study, job)
    recorded = target / "source.json"
    if json.loads(recorded.read_bytes()) != source(study, files(manifest, study)):
        raise ValueError("Training or scoring code changed")
    verify_download(target, job)
    record = json.loads((target / "complete.json").read_bytes())
    if (
        record["source"] != ps.digest(recorded)
        or record["study"] != study
        or record["plan"] != ps.committed(DESIGN)
        or record["inputs"] != ps.committed(receipt("inputs"))
        or any(item["seed"] != PLAN["study_seeds"][study] for item in record["studies"].values())
        or "T4" not in record["device"]
        or record["microbatch"] != PLAN["training"]["microbatch"]
        or record["transformers"] != PLAN["frozen"]["transformers"]
    ):
        raise ValueError("Training protocol mismatch")
    return record


def launch(study, preview):
    manifest = inputs()
    assets = files(manifest, study)
    fingerprints = source(study, assets)
    print("upload", study, len(assets), sum(x.stat().st_size for x in assets.values()), flush=True)
    job = uuid.uuid4().hex
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory) / "stage"
        folder.mkdir()
        target = Path(directory) / "preview" if preview else result(study, job)
        command = remote.stage(
            folder,
            target,
            "assignment",
            job,
            TRAINER,
            assets,
            fingerprints,
            PLAN["frozen"]["transformers"],
            15900,
        )
        if preview:
            preview_inputs(folder, manifest, study)
            return
        print("study", study, job, flush=True)
        execute(command)
    record = outputs(study, job, manifest)
    print("verified", job, round(record["seconds"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", nargs="?", choices=PLAN["studies"])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", action="store_true")
    group.add_argument("--preview", action="store_true")
    group.add_argument("--launch", action="store_true")
    args = parser.parse_args()
    if args.prepare != (args.study is None):
        parser.error("Supply a study only with --preview or --launch")
    if args.prepare:
        ps.write_json(receipt("inputs"), manifest())
        print("prepared", ps.digest(receipt("inputs")))
    else:
        launch(args.study, args.preview)
