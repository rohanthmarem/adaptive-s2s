import argparse
import json
import tempfile
import uuid
from pathlib import Path

from scripts import run_v6_reply_lora as prior
from scripts import v6_frozen_job as remote
from scripts import v6_prosem as ps
from scripts import v6_reply_corpus as corpus
from scripts.v6_study_job import execute

ROOT = corpus.ROOT / "training_replay"
PLAN = prior.DESIGN.with_name("reply_replay_plan.json")
RESULT = PLAN.with_name("reply_replay_result.json")
WORKER = Path("scripts/v6_reply_replay_gpu.py")
PINNED_SOURCES = [
    "adaptive_s2s/audio_hnet.py",
    "adaptive_s2s/utterance_tokens.py",
    "inkling_duplex/acoustic_generation.py",
    "inkling_duplex/qwen_audio_bridge.py",
    "inkling_duplex/reply_lora.py",
    "inkling_duplex/timed_bridge.py",
    "inkling_duplex/utterance_bridge.py",
    "v6_decoder_device.py",
    "v6_decoder_scale_gpu.py",
    "v6_prosem_qwen_gpu.py",
    "v6_reply_gpu.py",
    "v6_reply_lora_gpu.py",
    "v6_reply_reduction.py",
    "v6_translate_gpu.py",
]


def directory(job):
    if uuid.UUID(hex=job).hex != job:
        raise ValueError("Invalid replay identity")
    return ROOT / job


def material():
    plan = json.loads(PLAN.read_bytes())
    before = prior.read("small")
    earlier = ps.checked(prior.result("small", before["job"]) / "source.json", before["source"])
    hashes = earlier["files"]
    config = ps.checked(corpus.DESIGN, hashes["plan.json"])
    options = ps.checked(prior.DESIGN, hashes["adapters.json"])["train"]
    inputs = ps.checked(corpus.receipt("inputs"), hashes["inputs.json"])
    if (
        plan["prior"][0] != before["job"]
        or before["body_after"] != plan["body"]
        or before["wiring"]["bridge"] != plan["bridge"]
        or plan["software"]
        != {
            "torch": before["torch"],
            "device": "T4",
            "transformers": before["versions"]["transformers"],
        }
        or plan["arm"] != "paired"
        or plan["partition"] != "train"
        or plan["steps"] != 6
        or plan["pairs"] != config["cohort"]["train"]["pairs"]
        or any(plan[k] != config["training"][k] for k in ("seed", "batch_pairs", "micro_pairs"))
        or plan["seed"] != options["seed"]
    ):
        raise ValueError("Replay protocol differs from reference")
    payload = {k: (Path("src") if "/" in k else Path("scripts")) / k for k in PINNED_SOURCES}
    for k, path in payload.items():
        if ps.committed(path) != hashes[k]:
            raise ValueError("Changed reference code")
    entries = inputs["inputs"]["train"]["data"]
    rows = {k: entries[k] for k in ("language", "small")}
    for key, row in rows.items():
        name = f"train_{key}.npz"
        path = corpus.ROOT / "inputs" / name
        if (
            row["file"] != name
            or row["sha"] != hashes[name]
            or ps.digest(path) != row["sha"]
            or path.is_symlink()
        ):
            raise ValueError("Unverified replay inputs")
        payload[name] = path
    cfg = config["frozen"] | config["training"] | config["decoding"] | {"stops": inputs["stops"]}
    return payload | {WORKER.name: WORKER}, {
        "protocol": plan,
        "rows": rows,
        "cfg": cfg,
        "reference": {"train": config["cohort"]["train"]},
        "options": options,
        "config": inputs["tokenizer"]["config.json"],
    }


def source(payload, settings):
    return {
        "study": "reply_replay",
        "runner": ps.committed(Path("scripts/run_v6_reply_replay.py")),
        "test": ps.committed(Path("tests/test_v6_reply_replay.py")),
        "trainer": ps.committed(WORKER),
        "design": ps.committed(PLAN),
        "hardware": prior.hardware.profile("T4"),
        "files": {k: ps.digest(v) for k, v in payload.items()},
        "settings": settings,
    }


def launch(preview):
    from scripts import v6_reply_replay_gpu as worker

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
            "trainreplay",
            job,
            WORKER,
            payload,
            source(payload, settings),
            plan["software"]["transformers"],
            plan["timeout"],
        )
        data, checked = worker.prepare(upload, ps.digest(out / "source.json"))
        if (
            len(data["pairs"]) != plan["pairs"]
            or checked != settings
            or len(worker.schedule(plan)) != 8
        ):
            raise ValueError("Failed round trip")
        print(
            "training_replay",
            job,
            len(payload),
            sum(p.stat().st_size for p in payload.values()),
            flush=True,
        )
        if not preview:
            execute(command)
            print("returned", job, round(results(job)["seconds"]), flush=True)


def results(job):
    from scripts import v6_reply_replay_gpu as worker

    payload, settings = material()
    plan = settings["protocol"]
    root = directory(job)
    marker = root / "source.json"
    report = json.loads((root / "complete.json").read_bytes())
    keys = [f"rep_{i}.json" for i in range(len(worker.schedule(plan)))]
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
        strict = row["recipe"] in ("strict", "math")
        if (
            row["software"] != plan["software"]
            or "T4" not in row["device"].split()
            or row["deterministic"] is not strict
            or strict
            and row["workspace"] != ":4096:8"
        ):
            raise ValueError("Changed replay environment")
        records.append(row)
    if report["comparisons"] != worker.summarize(records, plan):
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
