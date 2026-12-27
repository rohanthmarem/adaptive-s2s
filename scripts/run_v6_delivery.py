import argparse
import json
import tempfile
import uuid
from pathlib import Path

from scripts import v6_delivery_data as data
from scripts import v6_frozen_job as remote
from scripts import v6_prosem as ps
from scripts.run_v6_colab import verify_download
from scripts.v6_study_job import execute

TRAINER = Path("scripts/v6_delivery_fit.py")


def result(study, job):
    if study not in data.PLAN["studies"] or uuid.UUID(hex=job).hex != job:
        raise ValueError("Unknown delivery training job")
    return data.ROOT / "runs" / study / job


def files(record):
    if (
        record["dependencies"] != data.dependencies()
        or record["tokenizer"] != data.reply.qd.vocabulary_pins()
        or set(record["inputs"]) != set(data.PARTS)
    ):
        raise ValueError("Delivery training inputs changed")
    code = [
        "adaptive_s2s/audio_hnet.py",
        "adaptive_s2s/utterance_tokens.py",
        "inkling_duplex/qwen_audio_bridge.py",
        "inkling_duplex/acoustic_generation.py",
        "inkling_duplex/utterance_bridge.py",
        "inkling_duplex/timed_bridge.py",
        "inkling_duplex/delivery_tokens.py",
    ]
    modules = ["v6_reply_gpu.py", "v6_prosem_qwen_gpu.py", "v6_translate_gpu.py", TRAINER.name]
    payload = {
        "inputs.json": data.receipt("language"),
        "plan.json": data.DESIGN,
        **{name: Path("scripts") / name for name in modules},
        **{name: Path("src") / name for name in code},
    }
    for part in data.PARTS:
        name = part + ".npz"
        path = data.ROOT / "language" / name
        if ps.digest(path) != record["inputs"][part]["sha256"]:
            raise ValueError("Changed delivery supervision")
        payload[name] = path
    return payload


def source(study, payload):
    return {
        "study": study,
        "trainer": ps.committed(TRAINER),
        "runner": ps.committed(Path("scripts/run_v6_delivery.py")),
        "launcher": ps.committed(Path("scripts/v6_frozen_job.py")),
        "entry": ps.committed(Path("scripts/run_v6_colab.py")),
        "files": {
            k: ps.committed(p) if p.suffix == ".py" else ps.digest(p) for k, p in payload.items()
        },
    }


def outputs(study, job):
    target = result(study, job)
    recorded = target / "source.json"
    if json.loads(recorded.read_bytes()) != source(study, files(data.read("language"))):
        raise ValueError("Language training code changed")
    verify_download(target, job)
    record = json.loads((target / "complete.json").read_bytes())
    if (
        record["source"] != ps.digest(recorded)
        or record["study"] != study
        or record["plan"] != ps.committed(data.DESIGN)
        or record["inputs"] != ps.committed(data.receipt("language"))
        or "T4" not in record["device"]
        or record["transformers"] != data.FROZEN["transformers"]
        or set(record["outputs"]) != {"table.pt", "validation.npy"}
    ):
        raise ValueError("Delivery training protocol mismatch")
    return record


def launch(study, preview):
    manifest = data.read("language")
    inputs = files(manifest)
    signature = source(study, inputs)
    job = uuid.uuid4().hex
    print("upload", study, len(inputs), sum(x.stat().st_size for x in inputs.values()), flush=True)
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory) / "stage"
        folder.mkdir()
        target = Path(directory) / "preview" if preview else result(study, job)
        command = remote.stage(
            folder,
            target,
            "delivery",
            job,
            TRAINER,
            inputs,
            signature,
            data.FROZEN["transformers"],
            18600,
        )
        if preview:
            from scripts import v6_delivery_fit as gpu

            config = data.FROZEN | data.TRAINING | {"stops": manifest["stops"]}
            for part in data.PARTS:
                rows = gpu.loaded(folder, part, manifest, config)
                print(part, len(rows["pairs"]), rows["audio"].size(1), rows["target"].size(1))
            return
        print("study", study, job, flush=True)
        execute(command)
    record = outputs(study, job)
    print("verified", job, round(record["seconds"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", choices=data.PLAN["studies"])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--preview", action="store_true")
    group.add_argument("--launch", action="store_true")
    args = parser.parse_args()
    launch(args.study, args.preview)
