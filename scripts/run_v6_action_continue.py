import argparse
import json
import tempfile
import uuid
from pathlib import Path

from scripts import run_v6_action as prior
from scripts import v6_action_data as data
from scripts import v6_frozen_job as remote
from scripts import v6_prosem as ps
from scripts.run_v6_action import blind
from scripts.run_v6_colab import verify_download
from scripts.v6_study_job import execute

TRAINER = Path("scripts/v6_action_continue_gpu.py")
PROTOCOL = ps.RESULTS / "action_continuation_plan.json"
FAILURE = ps.RESULTS / "action_isolation_failure.json"
LOCK = ps.RESULTS / "action_continuation_predictions.json"
ROOT = data.ROOT / "continuation"
PLAN = prior.PLAN
SPEC = ps.checked(PROTOCOL, ps.digest(PROTOCOL))


def destination(job):
    return ROOT / prior.destination(job).name


def failure():
    return ps.checked(FAILURE, ps.committed(FAILURE))


def validate_source(record, signature, protocol):
    history = record["ce_history"]
    if (
        protocol != ps.checked(PROTOCOL, ps.committed(PROTOCOL))
        or protocol["frozen_plan"] != ps.committed(data.PLAN)
        or protocol["failed_job"] != record["job"]
        or record["setup"] != signature
        or record["stress_references_read"] is not False
        or record["generations"] != 0
        or record["promotion"] is not False
        or protocol["promotion"] is not False
        or [row["epoch"] for row in history] != list(range(1, PLAN["training"]["epochs"] + 1))
        or protocol["fits"] != PLAN["generation"][2:]
        or set(record["assets"]) != {"ce.pt", "base_dev.npy", "source.json"}
    ):
        raise ValueError("Unrecognized continuation parent")
    return record["assets"]


def prepare(root):
    sources, original, manifest = prior.prepare(root)
    record = failure()
    previous = prior.destination(record["job"])
    assets = validate_source(record, original, SPEC)
    if json.loads((previous / "source.json").read_bytes()) != original or any(
        ps.digest(previous / item) != sha for item, sha in assets.items()
    ):
        raise ValueError("Incomplete failure archive")
    additions = {
        TRAINER.name: TRAINER,
        "v6_reply_reduction.py": Path("scripts/v6_reply_reduction.py"),
        "failure.json": FAILURE,
        "continuation.json": PROTOCOL,
    }
    files = original["files"] | {name: ps.committed(path) for name, path in additions.items()}
    sources.update(additions)
    for key in ("ce.pt", "base_dev.npy"):
        sources["recovered/" + key] = previous / key
        files["recovered/" + key] = assets[key]
    verification = original["checks"] | {
        key: ps.committed(Path("scripts") / (key + ".py"))
        for key in ("run_v6_action_continue", "v6_action_continuation")
    }
    return (
        sources,
        {
            "study": "action_continue",
            "trainer": files[TRAINER.name],
            "files": files,
            "checks": verification,
        },
        manifest,
    )


def outputs(job):
    root = destination(job)
    path = root / "source.json"
    with tempfile.TemporaryDirectory() as tmp:
        _, signature, manifest = prepare(Path(tmp))
    if json.loads(path.read_bytes()) != signature:
        raise ValueError("Changed action assets")
    verify_download(root, job)
    report = json.loads((root / "complete.json").read_bytes())
    expected = {"base_dev.npy", "legacy_dev.npy"}
    for arm in PLAN["arms"]:
        expected.update([arm + ".pt", arm + "_dev.npy"])
    expected.update(arm + ".npz" for arm in PLAN["generation"])
    if (
        ps.digest(path) != report["source"]
        or report["study"] != "action_continue"
        or report["workspace"] != ":4096:8"
        or report["parent"] != SPEC["failed_job"]
        or PLAN["accelerator"] not in report["device"]
        or report["transformers"] != PLAN["frozen"]["transformers"]
        or set(report["outputs"]) != expected
        or set(report["arms"]) != set(PLAN["arms"])
        or set(report["generated"]) != set(PLAN["generation"])
        or not 0 < report["load_seconds"] < report["seconds"] <= PLAN["wall_bound"]
        or report["design"] != ps.committed(data.PLAN)
    ):
        raise ValueError("Unregistered action run")
    return manifest, report


def launch(preview):
    job = uuid.uuid4().hex
    if not preview and (LOCK.exists() or any(ROOT.glob("*/source.json"))):
        raise FileExistsError(LOCK)
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        packed = tmp / "packed"
        packed.mkdir()
        sources, signature, manifest = prepare(packed)
        target = tmp / "preview" if preview else destination(job)
        staging = tmp / "staging"
        staging.mkdir()
        args = remote.stage(
            staging,
            target,
            "actdet",
            job,
            TRAINER,
            sources,
            signature,
            PLAN["frozen"]["transformers"],
            PLAN["wall_bound"],
        )
        print(job, len(sources), sum(p.stat().st_size for p in sources.values()), flush=True)
        print({k: v["sizes"] for k, v in manifest["panels"].items()}, flush=True)
        if preview:
            from scripts.v6_action_gpu import read

            for part in data.PANELS:
                read(staging, part, blind(manifest), PLAN)
            if any(row.endswith(".jsonl") for row in sources):
                raise ValueError("Refusing to send example metadata")
            return
        execute(args)
        outputs(job)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--launch", action="store_true")
    action.add_argument("--preview", action="store_true")
    launch(cli.parse_args().preview)
