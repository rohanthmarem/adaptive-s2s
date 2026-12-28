import argparse
import json
import tempfile
import uuid
from pathlib import Path

from scripts import run_v6_decoder_scale as earlier
from scripts import v6_decoder_device as hardware
from scripts import v6_decoder_late as late
from scripts import v6_decoder_scale as scale
from scripts import v6_frozen_job as remote
from scripts import v6_prosem as ps
from scripts.run_v6_colab import verify_download
from scripts.v6_study_job import execute

TRAINER = Path("scripts/v6_reply_lora_gpu.py")
DESIGN = ps.RESULTS / "reply_lora_plan.json"
PLAN = json.loads(DESIGN.read_bytes())
STUDIES = PLAN["studies"]
POLICY = ps.RESULTS / "reply_lora_runtime.json"
CLOCK = json.loads(POLICY.read_bytes())
EXTENSION = CLOCK["secondary"]
AUDIT = ps.RESULTS / "reply_lora_wiring.json"
STOPPED = ps.RESULTS / "reply_lora_interrupted.json"
GUARD = Path("scripts/v6_reply_reduction.py")


def result(study, job):
    if study not in STUDIES or uuid.UUID(hex=job).hex != job:
        raise ValueError("Invalid reply adapter job")
    return scale.ROOT / "adapters" / study / job


def receipt(study, suffix):
    if study not in STUDIES or suffix not in ("predictions", "test"):
        raise ValueError("Unexpected adapter receipt")
    return ps.RESULTS / f"reply_lora_{study}_{suffix}.json"


def read(study):
    path = receipt(study, "predictions")
    record = ps.checked(path, ps.committed(path))
    if record["design"] != ps.committed(DESIGN) or record["study"] != study:
        raise ValueError("Changed adapter design")
    return record


def files(stamp):
    return earlier.files(stamp) | {
        TRAINER.name: TRAINER,
        GUARD.name: GUARD,
        "adapters.json": DESIGN,
        "inkling_duplex/reply_lora.py": Path("src/inkling_duplex/reply_lora.py"),
    }


def baseline(study):
    default = ps.RESULTS / STUDIES[study]["base"]
    if study == "small":
        return default
    if late.FORECAST.exists() != late.SCORE.exists():
        raise ValueError("Unfinished secondary reference")
    if not late.FORECAST.exists():
        return default
    if default.exists() or scale.receipt("test").exists():
        raise ValueError("Conflicting primary and secondary evidence")
    return late.FORECAST


def budget(study):
    if baseline(study) == late.FORECAST:
        return EXTENSION["seconds"]
    return STUDIES[study]["timeout"]


def replay_secondary():
    record = late.frozen()
    if record["job"] != EXTENSION["require_job"] or record != late.capture():
        raise ValueError("Changed late reference")
    return record


def accelerator_for(study, preview=False):
    if study == "small":
        return STUDIES["small"]["device"]
    if study != "large":
        raise ValueError("Unregistered adapter size")
    path = baseline(study)
    if path == late.FORECAST:
        return hardware.matched(replay_secondary())
    if preview and not path.exists():
        return STUDIES["large"]["device"]
    return hardware.matched(scale.read("predictions"))


def reduction_sources():
    settings = ps.checked(AUDIT, ps.committed(AUDIT))
    failure = ps.checked(STOPPED, ps.committed(STOPPED))
    original = CLOCK["inputs"][str(TRAINER)]
    if (
        settings["original_worker"] != original
        or failure["trainer_sha256"] != original
        or settings["failed"] != ps.digest(STOPPED)
        or settings["prior_policy"] != ps.committed(POLICY)
        or failure["job"] != settings["failed_job"]
        or failure["completed_arms"] != 0
        or failure["held_evaluation"] is not False
        or settings["inputs"].keys()
        != {
            str(p)
            for p in (
                TRAINER,
                GUARD,
                Path("scripts/run_v6_reply_lora.py"),
                Path("scripts/v6_reply_lora_report.py"),
            )
        }
        or any(ps.committed(Path(k)) != v for k, v in settings["inputs"].items())
        or any(ps.committed(Path(k)) != v for k, v in CLOCK["inputs"].items() if k != str(TRAINER))
    ):
        raise ValueError("Changed correction or previous wiring receipt")
    return {"original_worker": original, "replay": ps.digest(AUDIT), "failure": ps.digest(STOPPED)}


def source(study, payload, accelerator):
    signature = earlier.source(payload, accelerator)
    checks = {
        name: ps.committed(Path("scripts") / name)
        for name in ("run_v6_decoder_scale.py", "v6_decoder_scale.py", "v6_reply_lora_report.py")
    }
    plan = ps.committed(POLICY)
    checks.update(reduction_sources())
    checks["clock"] = plan
    if baseline(study) == late.FORECAST:
        checks["reference"] = ps.committed(late.FORECAST)
        checks["score"] = ps.committed(late.SCORE)
    return signature | {
        "trainer": ps.committed(TRAINER),
        "study": study,
        "runner": ps.committed(Path("scripts/run_v6_reply_lora.py")),
        "checks": signature["checks"] | checks,
    }


def runtime(command, study, accelerator=None):
    target = STUDIES[study]
    accelerator = target["device"] if accelerator is None else accelerator
    if (
        command[command.index("--account") + 1] != "auto"
        or command[command.index("--gpu") + 1] != "T4"
        or command[command.index("--study") + 1] != study
    ):
        raise ValueError("Unexpected Colab request")
    args = earlier.runtime(command, accelerator) if study == "large" else list(command)
    if (
        args[args.index("--gpu") + 1] != accelerator
        or int(args[args.index("--timeout") + 1]) != budget(study)
        or (baseline(study) == late.FORECAST and accelerator != EXTENSION["require_device"])
    ):
        raise ValueError("Incompatible resource request")
    return args


def outputs(study, job, stamp):
    root = result(study, job)
    marker = root / "source.json"
    accelerator = accelerator_for(study)
    if json.loads(marker.read_bytes()) != source(study, files(stamp), accelerator):
        raise ValueError("Adapter inputs changed")
    verify_download(root, job)
    record = json.loads((root / "complete.json").read_bytes())
    runtime = STUDIES[study]
    libs = (
        scale.MODEL["libraries"]
        if study == "large"
        else {"transformers": scale.corpus.PLAN["frozen"]["transformers"]}
    )
    if (
        record["source"] != ps.digest(marker)
        or record["study"] != study
        or record["plan"] != ps.committed(DESIGN)
        or record["versions"] != libs
        or record["inputs"] != ps.committed(scale.corpus.receipt("inputs"))
        or hardware.matched(record) != accelerator
        or not 0 < record["load_seconds"] < record["seconds"] <= budget(study)
    ):
        raise ValueError("Adapter provenance or runtime mismatch")
    from scripts import v6_reply_reduction as audit

    audit.verify(record, scale.corpus.PLAN["training"]["wiring"]["pairs"])
    model = record["model"]
    if study == "large":
        expected = scale.MODEL["model_files"] | {
            k: scale.PINS[k] for k in ("config.json", "model.safetensors.index.json")
        }
        if (
            model["hashes"] != expected
            or model["four_bit_layers"] < runtime["blocks"]
            or model["bytes"] <= 0
        ):
            raise ValueError("Incorrect quantized backbone")
    elif model["parameters"] != scale.corpus.read("mechanism_predictions")["lm_parameters"]:
        raise ValueError("Changed small backbone")
    return record


def launch(study, preview):
    if receipt(study, "predictions").exists() and not preview:
        raise FileExistsError("Adapter comparison is locked")
    stamp = scale.base()
    payload = files(stamp)
    accelerator = accelerator_for(study, preview)
    signature = source(study, payload, accelerator)
    job = uuid.uuid4().hex
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        target = folder / "preview" if preview else result(study, job)
        command = runtime(
            remote.stage(
                folder,
                target,
                "replylora",
                job,
                TRAINER,
                payload,
                signature,
                scale.MODEL["libraries"]["transformers"],
                budget(study),
            ),
            study,
            accelerator,
        )
        print(
            "replylora",
            study,
            job,
            command.count("--upload"),
            sum(p.stat().st_size for p in payload.values()),
            flush=True,
        )
        if preview:
            from scripts import v6_reply_lora_gpu as worker

            settings = worker.configure(scale.corpus.PLAN, scale.PLAN, PLAN, study)
            for part in settings["cohort"]:
                arrays = worker.gpu.loaded(folder, part, study, stamp, settings)
                print(part, sorted(arrays), arrays["small"].shape, flush=True)
            return
        ps.committed(baseline(study))
        execute(command)
    print("verified", job, round(outputs(study, job, stamp)["seconds"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", choices=list(STUDIES))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--preview", action="store_true")
    group.add_argument("--launch", action="store_true")
    args = parser.parse_args()
    launch(args.study, args.preview)
