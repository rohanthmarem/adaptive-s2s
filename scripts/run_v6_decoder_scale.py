import argparse
import json
import tempfile
import uuid
from pathlib import Path

from scripts import run_v6_reply as previous
from scripts import v6_decoder_scale as scale
from scripts import v6_frozen_job as remote
from scripts import v6_prosem as ps
from scripts.run_v6_colab import verify_download
from scripts.v6_study_job import execute

TRAINER = Path("scripts/v6_decoder_scale_gpu.py")
STUDY = scale.PLAN["study"]


def result(job):
    if uuid.UUID(hex=job).hex != job:
        raise ValueError("Invalid job ID")
    return scale.ROOT / "runs" / job


def files(stamp):
    tokens = scale.read("tokens")
    if (
        tokens["metadata"] != scale.PINS
        or tokens["tokenizer"] != scale.MODEL["tokenizer_sha256"]
        or tokens["audit"] != ps.committed(Path("scripts/v6_decoder_scale.py"))
        or tokens["stops"] != stamp["stops"]
        or tokens["id_count"] != 443
    ):
        raise ValueError("Incompatible vocabulary evidence")
    sources = previous.files(stamp, "mechanism")
    data = {}
    for part in scale.corpus.PLAN["cohort"]:
        language = stamp["inputs"][part]["data"]["language"]
        if tokens["splits"][part]["sha256"] != language["sha"]:
            raise ValueError("Changed language arrays")
        for family in ("language", "small"):
            name = f"{part}_{family}.npz"
            data[name] = sources[name]
    modules = {name: path for name, path in sources.items() if path.suffix == ".py"}
    modules["v6_reply_gpu.py"] = Path("scripts/v6_reply_gpu.py")
    modules[TRAINER.name] = TRAINER
    return (
        data
        | modules
        | {
            "plan.json": scale.corpus.DESIGN,
            "inputs.json": scale.corpus.receipt("inputs"),
            "tokens.json": scale.receipt("tokens"),
            "scale.json": scale.DESIGN,
        }
    )


def source(payload):
    return {
        "trainer": ps.committed(TRAINER),
        "study": STUDY,
        "runner": ps.committed(Path("scripts/run_v6_decoder_scale.py")),
        "checks": {
            name: ps.committed(Path("scripts") / name)
            for name in (
                "run_v6_colab.py",
                "v6_frozen_job.py",
                "v6_study_job.py",
                "v6_decoder_scale_report.py",
                "v6_reply_report.py",
                "v6_reply_metrics.py",
                "v6_translate_metrics.py",
                "v6_translate_report.py",
                "run_v6_reply.py",
            )
        },
        "files": {
            k: ps.committed(p) if p.suffix != ".npz" else ps.digest(p) for k, p in payload.items()
        },
    }


def runtime(command):
    args = list(command)
    pos = args.index("--gpu") + 1
    packages = args.index("--pip") + 1
    if (
        args[pos] != "T4"
        or args[args.index("--account") + 1] != "auto"
        or args[packages] != "transformers==" + scale.MODEL["libraries"]["transformers"]
    ):
        raise ValueError("Changed launcher assumptions")
    args[pos] = scale.MODEL["device"]
    args[packages] = " ".join(
        name + "==" + version for name, version in scale.MODEL["libraries"].items()
    )
    return args


def outputs(job, stamp):
    root = result(job)
    marker = root / "source.json"
    if json.loads(marker.read_bytes()) != source(files(stamp)):
        raise ValueError("Decoder inputs changed")
    verify_download(root, job)
    record = json.loads((root / "complete.json").read_bytes())
    model = record["model"]
    target = scale.MODEL
    expected = target["model_files"] | {
        k: scale.PINS[k] for k in ("config.json", "model.safetensors.index.json")
    }
    if (
        record["source"] != ps.digest(marker)
        or record["study"] != STUDY
        or record["plan"] != ps.committed(scale.DESIGN)
        or record["versions"] != target["libraries"]
        or record["inputs"] != ps.committed(scale.corpus.receipt("inputs"))
        or target["device"] not in record["device"]
        or model["hashes"] != expected
        or model["four_bit_layers"] < target["blocks"]
        or model["bytes"] <= 0
        or not 0 < record["load_seconds"] < record["seconds"] <= scale.PLAN["deadline_seconds"]
    ):
        raise ValueError("Frozen model verification failed")
    return record


def launch(preview):
    if scale.receipt("predictions").exists() and not preview:
        raise FileExistsError("Decoder comparison is already locked")
    stamp = scale.base()
    payload = files(stamp)
    signature = source(payload)
    job = uuid.uuid4().hex
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        target = folder / "preview" if preview else result(job)
        command = runtime(
            remote.stage(
                folder,
                target,
                "decoder",
                job,
                TRAINER,
                payload,
                signature,
                scale.MODEL["libraries"]["transformers"],
                scale.PLAN["deadline_seconds"],
            )
        )
        print(
            "decoder",
            job,
            command.count("--upload"),
            sum(p.stat().st_size for p in payload.values()),
            flush=True,
        )
        if preview:
            from scripts import v6_decoder_scale_gpu as worker

            plan = worker.configure(scale.corpus.PLAN, scale.PLAN)
            for part in plan["cohort"]:
                arrays = worker.gpu.loaded(folder, part, STUDY, stamp, plan)
                print(part, sorted(arrays), arrays["small"].shape, flush=True)
            return
        execute(command)
    print("verified", job, round(outputs(job, stamp)["seconds"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--preview", action="store_true")
    group.add_argument("--launch", action="store_true")
    launch(parser.parse_args().preview)
