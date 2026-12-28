import argparse
import json
import tempfile
import uuid
from pathlib import Path

from scripts import run_v6_reply_lora as prior
from scripts import run_v6_reply_replay as replay
from scripts import v6_frozen_job as remote
from scripts import v6_prosem as ps
from scripts import v6_reply_corpus as corpus
from scripts.v6_study_job import execute

ROOT = corpus.ROOT / "training_repeat"
PLAN = prior.DESIGN.with_name("reply_repeat_plan.json")
RESULT = PLAN.with_name("reply_repeat_result.json")
WORKER = Path("scripts/v6_reply_repeat_gpu.py")


def directory(job):
    if uuid.UUID(hex=job).hex != job:
        raise ValueError("Invalid replay identity")
    return ROOT / job


def material():
    plan = ps.checked(PLAN, ps.committed(PLAN))
    partial = ps.checked(replay.RESULT, ps.committed(replay.RESULT))
    before = prior.read("small")
    signature = ps.checked(prior.result("small", before["job"]) / "source.json", before["source"])
    hashes = signature["files"]
    config = ps.checked(corpus.DESIGN, hashes["plan.json"])
    inputs = ps.checked(corpus.receipt("inputs"), hashes["inputs.json"])
    payload, settings = replay.material()
    del payload[replay.WORKER.name]
    if (
        partial["job"] != plan["partial"]
        or not partial["comparisons"]["strict"]["exact"]
        or plan["reference"] != before["job"]
        or plan["arm"] != "paired"
        or plan["partitions"] != ["train", "val"]
        or plan["body"] != before["body_after"]
        or plan["bridge"] != before["wiring"]["bridge"]
        or any(
            plan[k] != settings["protocol"][k]
            for k in ("software", "arm", "seed", "micro_pairs", "batch_pairs", "replicates")
        )
        or plan["epochs"] != config["training"]["epochs"]
    ):
        raise ValueError("Unmatched deterministic training request")
    settings["protocol"] = plan
    settings["rows"] = {"train": settings["rows"]}
    val = inputs["inputs"]["val"]["data"]
    settings["rows"]["val"] = {k: val[k] for k in ("language", "small")}
    settings["reference"]["val"] = config["cohort"]["val"]
    for k, r in settings["rows"]["val"].items():
        name = f"val_{k}.npz"
        p = corpus.ROOT / "inputs" / name
        if (
            r["file"] != name
            or r["sha"] != hashes[name]
            or p.is_symlink()
            or ps.digest(p) != r["sha"]
        ):
            raise ValueError("Wrong validation packet")
        payload[name] = p
    return payload | {WORKER.name: WORKER}, settings


def source(payload, settings):
    return {
        "study": "reply_repeat",
        "runner": ps.committed(Path("scripts/run_v6_reply_repeat.py")),
        "test": ps.committed(Path("tests/test_v6_reply_repeat.py")),
        "trainer": ps.committed(WORKER),
        "design": ps.committed(PLAN),
        "hardware": prior.hardware.profile("T4"),
        "files": {k: ps.digest(v) for k, v in payload.items()},
        "settings": settings,
    }


def launch(preview):
    from scripts import v6_reply_repeat_gpu as worker

    if not preview and RESULT.exists():
        raise FileExistsError("Trial already sealed")
    job = uuid.uuid4().hex
    payload, settings = material()
    plan = settings["protocol"]
    with tempfile.TemporaryDirectory() as tmp:
        upload = Path(tmp) / "upload"
        upload.mkdir()
        out = Path(tmp) / "local" if preview else directory(job)
        command = remote.stage(
            upload,
            out,
            "trainrepeat",
            job,
            WORKER,
            payload,
            source(payload, settings),
            plan["software"]["transformers"],
            plan["timeout"],
        )
        data, checked = worker.prepare(upload, ps.digest(out / "source.json"))
        if (
            len(data["train"]["pairs"]) != plan["train_pairs"]
            or checked != settings
            or len(data["val"]["pairs"]) != plan["val_pairs"]
        ):
            raise ValueError("Failed round trip")
        print(
            "training_repeat",
            job,
            len(payload),
            sum(p.stat().st_size for p in payload.values()),
            flush=True,
        )
        if not preview:
            execute(command)
            print("returned", job, round(results(job)["seconds"]), flush=True)


def results(job):
    from scripts import v6_reply_repeat_gpu as worker

    payload, settings = material()
    plan = settings["protocol"]
    root = directory(job)
    marker = root / "source.json"
    report = json.loads((root / "complete.json").read_bytes())
    keys = [f"rep_{i}.json" for i in range(plan["replicates"])]
    if (
        json.loads(marker.read_bytes()) != source(payload, settings)
        or report["job"] != job
        or report["source"] != ps.digest(marker)
        or set(report["outputs"]) != set(keys)
        or not 0 < report["seconds"] <= plan["timeout"]
    ):
        raise ValueError("Unexpected training replay receipt")
    records = []
    for k in keys:
        row = ps.checked(root / k, report["outputs"][k])
        if (
            row["software"] != plan["software"]
            or "T4" not in row["device"].split()
            or row["deterministic"] is not True
            or row["body"] != plan["body"]
            or row["workspace"] != plan["workspace"]
            or not 0 < row["bytes"] < 16 * 2**30
        ):
            raise ValueError("Changed replay environment")
        records.append(row)
    if report["comparisons"] != worker.compare(records, plan):
        raise ValueError("Changed comparison")
    return report | {"runs": records, "protocol": ps.committed(PLAN)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    run = cli.add_mutually_exclusive_group(required=True)
    run.add_argument("--preview", action="store_true")
    run.add_argument("--launch", action="store_true")
    run.add_argument("--seal")
    run.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if args.preview or args.launch:
        launch(args.preview)
    else:
        previous = ps.checked(RESULT, ps.committed(RESULT)) if args.verify else None
        info = results(previous["job"] if previous else args.seal)
        if args.verify:
            if info != previous:
                raise ValueError("Mismatched replay")
        else:
            ps.write_json(RESULT, info)
        print(info["comparisons"])
