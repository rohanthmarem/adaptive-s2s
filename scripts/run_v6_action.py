import argparse
import json
import tempfile
import uuid
from pathlib import Path

from scripts import v6_action_data as data
from scripts import v6_frozen_job as remote
from scripts import v6_prosem as ps
from scripts.run_v6_colab import verify_download
from scripts.v6_study_job import execute

TRAINER = Path("scripts/v6_action_gpu.py")
LIBRARY = [
    "adaptive_s2s/utterance_tokens",
    "adaptive_s2s/audio_hnet",
    "inkling_duplex/qwen_audio_bridge",
    "inkling_duplex/utterance_bridge",
    "inkling_duplex/acoustic_generation",
    "inkling_duplex/reply_lora",
    "inkling_duplex/answer_contrast",
]
CHECKS = [
    "v6_action_data",
    "v6_action_report",
    "policy_action_pairs",
    "run_v6_action",
    "v6_frozen_job",
    "v6_study_job",
    "v6_prosem_qwen_data",
]
LOCK = ps.RESULTS / "action_predictions.json"
PLAN = data.SPEC


def destination(job):
    if uuid.UUID(hex=job).hex != job:
        raise ValueError("Invalid action job")
    return data.ROOT / job


def blind(local):
    return {
        "panels": {
            split: {"sha": item["sha"], "sizes": item["sizes"]}
            for split, item in local["panels"].items()
        },
        **{key: local[key] for key in ("stops", "tokenizer", "design")},
    }


def prepare(root):
    manifest = data.pack(root)
    ps.write_json(root / "inputs.json", blind(manifest))
    sources = {name + ".py": Path("src") / (name + ".py") for name in LIBRARY}
    prior = Path("scripts/v6_prosem_qwen_gpu.py")
    sources.update({prior.name: prior, TRAINER.name: TRAINER, "plan.json": data.PLAN})
    files = {key: ps.committed(path) for key, path in sources.items()}
    for key in ["inputs.json", *(s + ".npz" for s in data.PANELS)]:
        sources[key] = root / key
        files[key] = ps.digest(root / key)
    signature = {
        "study": "action",
        "trainer": files[TRAINER.name],
        "files": files,
        "checks": {key: ps.committed(Path("scripts") / (key + ".py")) for key in CHECKS},
    }
    return sources, signature, manifest


def outputs(job):
    root = destination(job)
    path = root / "source.json"
    with tempfile.TemporaryDirectory() as tmp:
        _, signature, manifest = prepare(Path(tmp))
    if json.loads(path.read_bytes()) != signature:
        raise ValueError("Changed action assets")
    verify_download(root, job)
    report = json.loads((root / "complete.json").read_bytes())
    expected = {"base_dev.npy"}
    for arm in PLAN["arms"]:
        expected.update([arm + ".pt", arm + "_dev.npy"])
    expected.update(arm + ".npz" for arm in PLAN["generation"])
    if (
        ps.digest(path) != report["source"]
        or report["study"] != "action"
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
    if not preview and LOCK.exists():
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
            "action",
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
