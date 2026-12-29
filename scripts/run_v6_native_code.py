import argparse
import json
import re
import tempfile
import uuid
from pathlib import Path

from scripts import v6_decoder_device as hardware
from scripts import v6_frozen_job as remote
from scripts import v6_native_code_data as data
from scripts import v6_prosem as ps
from scripts import v6_reply_data as replies
from scripts.run_v6_colab import verify_download
from scripts.v6_study_job import execute

TRAINER = Path("scripts/v6_native_code_gpu.py")
RUNNER = Path("scripts/run_v6_native_code.py")
REPORT = Path("scripts/v6_native_code_report.py")
ALIGN = Path("scripts/v6_native_code_map.py")
STUDY = data.PLAN["study"]
PREDICTIONS = data.DESIGN.with_name("native_code_predictions.json")
RESULTS = data.DESIGN.with_name("native_code_test.json")
TIMEOUT = 7200
SOURCES = (
    "adaptive_s2s/audio_hnet.py",
    "adaptive_s2s/utterance_tokens.py",
    "inkling_duplex/qwen_audio_bridge.py",
    "inkling_duplex/acoustic_generation.py",
    "inkling_duplex/utterance_bridge.py",
    "inkling_duplex/timed_bridge.py",
    "inkling_duplex/affect_tokens.py",
)
PROGRAMS = (
    "v6_contrast_loss",
    "v6_decoder_device",
    "v6_prosem_qwen_gpu",
    "v6_reply_gpu",
    "v6_reply_reduction",
    "v6_translate_gpu",
    "v6_native_code_gpu",
)


def folder(job):
    if not isinstance(job, str) or not re.fullmatch("[a-f0-9]{32}", job):
        raise ValueError("Invalid study job")
    return data.ROOT / "jobs" / job


def settings():
    return {
        key: data.PLAN[key]
        for key in ("study", "labels", "training", "backbone", "decoding", "test_bank")
    }


def files(work):
    stamp = data.prepare()
    config = work / "settings.json"
    ps.write_json(config, settings())
    payload = {name: Path("src") / name for name in SOURCES}
    payload.update({name + ".py": Path("scripts") / (name + ".py") for name in PROGRAMS})
    for part in ("train", "val", "test"):
        item = stamp["files"][part]
        path = data.path(part)
        if (
            path.name != item["file"]
            or path.name != part + "_code.npz"
            or ps.digest(path) != item["sha"]
            or path.is_symlink()
            or path.name in payload
        ):
            raise ValueError("Unexpected training artifact")
        payload[path.name] = path
    return payload | {"inputs.json": data.INPUTS, "settings.json": config}


def signature(payload, *, locked):
    stamp = data.corpus.read("inputs")
    if stamp["tokenizer"] != replies.qd.vocabulary_pins() or {
        k for k in payload if not k.endswith(".py")
    } != {"train_code.npz", "val_code.npz", "test_code.npz", "inputs.json", "settings.json"}:
        raise ValueError("Unmatched tokenizer or reply payload")
    hashes = {}
    for name, path in payload.items():
        hashes[name] = ps.committed(path) if locked and name.endswith(".py") else ps.digest(path)
    checks = (
        {
            path.name: ps.committed(path)
            for path in (
                RUNNER,
                REPORT,
                ALIGN,
                Path("scripts/v6_frozen_job.py"),
                Path("scripts/run_v6_colab.py"),
            )
        }
        if locked
        else {}
    )
    return {
        "files": hashes,
        "trainer": hashes[TRAINER.name],
        "study": STUDY,
        "design": ps.committed(data.DESIGN),
        "hardware": hardware.profile("T4"),
        "tokenizer": {"config.json": stamp["tokenizer"]["config.json"]},
        "checks": checks,
    }


def validate_command(command):
    required = {"--account": "auto", "--gpu": "T4", "--study": STUDY, "--timeout": str(TIMEOUT)}
    if command[:6] != ["colab-pool", "run", "--account", "auto", "--gpu", "T4"] or any(
        command.count(k) != 1 or command[command.index(k) + 1 : command.index(k) + 2] != [v]
        for k, v in required.items()
    ):
        raise ValueError("Unexpected account, study, timeout or device")


def request(work, stage, target, job, *, locked=False):
    folder(job)
    payload = files(work)
    header = signature(payload, locked=locked)
    command = remote.stage(
        stage,
        target,
        "affectcodes",
        job,
        TRAINER,
        payload,
        header,
        data.PLAN["backbone"]["transformers"],
        TIMEOUT,
    )
    validate_command(command)
    return command


def launch(preview):
    if PREDICTIONS.exists() and not preview:
        raise FileExistsError("Test prediction bank sealed")
    job = uuid.uuid4().hex
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        root = work / "stage"
        root.mkdir()
        target = work / "preview" if preview else folder(job)
        command = request(work, root, target, job, locked=True)
        header = json.loads((target / "source.json").read_bytes())
        print(
            STUDY,
            job,
            command.count("--upload"),
            sum((root / k).stat().st_size for k in header["files"]),
            flush=True,
        )
        if preview:
            from scripts import v6_native_code_gpu as worker

            plan, stamp = worker.configuration(root, header, STUDY)
            cfg = worker.settings(plan, stamp)
            for part, item in stamp["files"].items():
                batch = worker.load(root, item, part, cfg)
                print(part, {k: list(v.shape) for k, v in batch.items()}, flush=True)
            return
        execute(command)
    print("returned", job, round(outputs(job)["seconds"]), flush=True)


def outputs(job):
    target = folder(job)
    marker = target / "source.json"
    with tempfile.TemporaryDirectory() as scratch:
        expected = signature(files(Path(scratch)), locked=True)
    from scripts import v6_native_seed_check as replay

    if job == replay.PLAN["run"]:
        expected = replay.bound_source(
            target, replay.PLAN, expected, replay.original_checks(expected)
        )
    if json.loads(marker.read_bytes()) != expected:
        raise ValueError("Changed registered reply trial")
    verify_download(target, job)
    record = json.loads((target / "complete.json").read_bytes())
    if (
        record["job"] != job
        or record["source"] != ps.digest(marker)
        or record["study"] != STUDY
        or record["plan"] != ps.committed(data.DESIGN)
        or record["inputs"] != ps.committed(data.INPUTS)
        or record["versions"]["transformers"] != data.PLAN["backbone"]["transformers"]
        or record["parameters"] != data.corpus.read("mechanism_predictions")["lm_parameters"]
        or hardware.matched(record) != "T4"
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
