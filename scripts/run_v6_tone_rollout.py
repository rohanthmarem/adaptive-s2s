import argparse
import json
import math
import os
import re
import tempfile
import uuid
from pathlib import Path

from scripts import v6_decoder_device as hardware
from scripts import v6_frozen_job as remote
from scripts import v6_prosem as ps

STUDY = "tone_rollout"
ROOT = Path("out/encoder_v6/tone")
WORK = ROOT / "rollout"
PLAN = ps.RESULTS / "tone_rollout_plan.json"
BASE = PLAN.with_name("tone_readout_plan.json")
INPUTS = PLAN.with_name("tone_readout_inputs.json")
PRED = PLAN.with_name("tone_readout_predictions.json")
CFG = json.loads(PLAN.read_bytes())
TRAINER = Path("scripts/v6_tone_rollout_gpu.py")
HERE = Path("scripts/run_v6_tone_rollout.py")
PARTS = ("initial", "train")
PUBLIC = {"settings.json", "inputs.json", "context.pt", "train_tone.npz", "initial_tone.npz"}
EXTRA = {
    "inkling_duplex/tone_branch.py": Path("src/inkling_duplex/tone_branch.py"),
    TRAINER.name: TRAINER,
}
CHECKS = (
    BASE,
    INPUTS,
    PRED,
    HERE,
    PLAN.with_name("tone_branch_plan.json"),
    PLAN.with_name("tone_rollout_transport.json"),
    PLAN.with_name("tone_rollout_first_stop.json"),
    PLAN.with_name("tone_rollout_replay_plan.json"),
    Path("scripts/v6_cache.py"),
    Path("scripts/run_v6_colab.py"),
    Path("scripts/v6_frozen_job.py"),
    Path("scripts/v6_prosem.py"),
)
PARENT = ROOT / "jobs" / CFG["anchor"]["job"]
TIMEOUT = 7200


def folder(job):
    if not isinstance(job, str) or not re.fullmatch(r"[a-f0-9]{32}", job):
        raise ValueError("Invalid collection ID")
    return WORK / job


def excluded(vocab):
    added = vocab["added_tokens_decoder"]
    by_name = {a["content"]: int(k) for k, a in added.items()}
    names = set(vocab["additional_special_tokens"]) | set(vocab["extra_special_tokens"].values())
    names.update(
        vocab[k]
        for k in ("bos_token", "eos_token", "pad_token", "unk_token")
        if vocab[k] is not None
    )
    if not names.issubset(by_name) or len(added) != len(by_name):
        raise ValueError("Unknown or ambiguous special token")
    return sorted({by_name[k] for k in names} | {int(k) for k, a in added.items() if a["special"]})


def fields(base, receipt, exclude):
    if (
        receipt["cap"] != 192
        or receipt["stops"] != CFG["paths"]["stops"]
        or not set(receipt["stops"]).issubset(exclude)
    ):
        raise ValueError("Changed reply budget or stopping condition")
    plan = {
        k: base[k] for k in ("study", "backbone", "intervention", "training", "decoding", "checks")
    }
    plan["prompt"] = base["inputs"]["prompt"]
    return plan, {
        "cap": receipt["cap"],
        "stops": receipt["stops"],
        "files": {p: receipt["files"][p] for p in PARTS},
        "ordinary_exclusions": exclude,
    }


def exact(path, digest):
    if (
        path.resolve() != (Path.cwd() / path).parent.resolve() / path.name
        or path.is_symlink()
        or ps.digest(path) != digest
    ):
        raise ValueError(f"Unmatched dependency {path.name}")
    return path


def signature(work, locked=True):
    spec = CFG["anchor"]
    checks = {p.name: ps.committed(p) for p in CHECKS if locked or p != HERE}
    record = json.loads(PRED.read_bytes())["training_receipt"]
    source = json.loads(exact(PARENT / "source.json", record["source"]).read_bytes())
    if (
        record["job"] != spec["job"]
        or source["design"] != checks[BASE.name]
        or source["design"] != spec["plan"]
        or record["outputs"]["context.pt"] != spec["state"]
        or record["model_sha"] != spec["model_sha"]
        or record["unchanged"] is not True
        or source["study"] != "tone_readout"
        or record["greedy_replay"] is not True
    ):
        raise ValueError("Unmatched parent checkpoint")
    receipt = json.loads(INPUTS.read_bytes())
    tokenizer = Path("out/encoder_v6/qwen/0.8B") / CFG["hardware"]["model"]["revision"]
    for name, sha in receipt["tokenizer"].items():
        exact(tokenizer / name, sha)
    excluded_ids = excluded(json.loads((tokenizer / "tokenizer_config.json").read_bytes()))
    plan, meta = fields(json.loads(BASE.read_bytes()), receipt, excluded_ids)
    ps.write_json(work / "settings.json", plan)
    ps.write_json(work / "inputs.json", meta)
    files = {
        "inputs.json": work / "inputs.json",
        "settings.json": exact(work / "settings.json", source["files"]["settings.json"]),
        "context.pt": exact(PARENT / "context.pt", spec["state"]),
    }
    for name, item in meta["files"].items():
        if item["file"] != name + "_tone.npz" or item["sha"] != source["files"][item["file"]]:
            raise ValueError("Unexpected numeric training asset")
        files[item["file"]] = exact(ROOT / item["file"], item["sha"])
    if set(files) != PUBLIC or PUBLIC != set(CFG["public_artifacts"]):
        raise ValueError("Unexpected public artifacts")
    hashes = {k: ps.digest(p) for k, p in files.items()}
    for k, v in source["files"].items():
        if not k.endswith(".py"):
            continue
        path = (Path("src") if "/" in k else Path("scripts")) / k
        if ps.committed(path) != v:
            raise ValueError("Parent implementation drift")
        files[k] = path
        hashes[k] = v
    for k, p in EXTRA.items():
        files[k] = p
        hashes[k] = ps.committed(p)
    if len(hashes) != 17 or any(
        p.is_symlink() or p.stat().st_size > 25_000_000 for p in files.values()
    ):
        raise ValueError("Unregistered source list")
    return files, {
        "files": hashes,
        "trainer": hashes[TRAINER.name],
        "study": STUDY,
        "design": ps.committed(PLAN),
        "hardware": hardware.profile("T4"),
        "tokenizer": source["tokenizer"],
        "checks": checks,
    }


def request(work, target, job):
    folder(job)
    stage = work / "stage"
    stage.mkdir()
    files, header = signature(work)
    cmd = remote.stage(
        stage,
        target,
        "toneroll",
        job,
        TRAINER,
        files,
        header,
        CFG["hardware"]["model"]["transformers"],
        TIMEOUT,
    )
    expected = [
        "colab-pool",
        "run",
        "--account",
        "auto",
        "--gpu",
        "T4",
        "--session",
        "toneroll-" + job[:8],
        "--pip",
        "transformers==5.27.1",
    ]
    uploads = {Path(k).parts[0] for k in header["files"]} | {"source.json"}
    for name in sorted(uploads):
        expected += ["--upload", f"{stage / name}:/content/{name}"]
    expected += [
        "--download",
        f"/content/results:{target}",
        "--download-on-fail",
        "--timeout",
        str(TIMEOUT),
        str(stage / "colab_entry.py"),
        "--",
        "--job",
        job,
        "--study",
        STUDY,
        "--source",
        ps.digest(target / "source.json"),
    ]
    if cmd != expected:
        raise ValueError("Unexpected launch, transfer or hardware")
    return cmd


def attest(record, header, job, source, root):
    r = record["rollouts"]
    t = record["teacher"]
    diagnostics = t.get("projection_replay", {})
    if (
        set(diagnostics) != {"original", "alternate_head", "alternate_readout", "both"}
        or any(
            type(x) not in (int, float) or not math.isfinite(x) or x < 0
            for x in diagnostics.values()
        )
        or diagnostics["original"] != t["selected_gold_error"]
        or not 0 <= diagnostics["original"] <= 1e-4
    ):
        raise ValueError("Unmatched dense replay")
    if (
        record["source"] != source
        or record["job"] != job
        or record["study"] != STUDY
        or record["plan"] != header["design"]
        or record["inputs"] != header["files"]["inputs.json"]
        or record["parameters"] != 752393024
        or record["versions"]["transformers"] != "5.27.1"
        or record["hardware"] != header["hardware"]
        or record["hardware"] != hardware.profile("T4")
        or "T4" not in record["device"].split()
        or record["context_sha"] != CFG["anchor"]["state"]
        or record["model_sha"] != CFG["anchor"]["model_sha"]
        or record["unchanged"] is not True
        or record["greedy_replay"] is not True
        or not 0 < record["peak_bytes"] < 16 * 1024**3
        or not 0 < record["load_seconds"] < record["seconds"] <= TIMEOUT
        or not 0 <= t["max_error"] <= 1e-4
        or not 0 <= t["selected_gold_error"] <= 1e-4
        or record["fidelity"]["first_token_match"] is not True
        or not all(0 <= record["fidelity"][key] <= 0.02 for key in ("incremental", "suffix"))
        or not t["queries"] == r["queries"] == r["replayed"] == 271
        or t["tokens"] != 122203
        or not 4336 <= t["positions_checked"] <= 8 * 4336
        or not 0 <= t["opportunities"] <= 4336
        or not 1084 <= r["paths"] <= 4336
        or r["altered"] != r["paths"] - 1084
        or not 0 <= r["opportunities"] <= 1084
        or not r["opportunities"] <= r["altered"] <= 3 * r["opportunities"]
        or not r["paths"] <= r["generated_tokens"] <= 192 * r["paths"]
        or not 0 <= r["empty"] <= r["paths"] - r["at_cap"] <= r["paths"]
        or set(record["outputs"]) != {"teacher.npz", "paths.npz"}
    ):
        raise ValueError("Unexpected training path record")
    for k, v in record["outputs"].items():
        exact(root / k, v)


def outputs(job):
    root = folder(job)
    with tempfile.TemporaryDirectory() as work:
        _, expected = signature(Path(work))
    marker = root / "source.json"
    if json.loads(marker.read_bytes()) != expected:
        raise ValueError("Changed source manifest")
    record = json.loads((root / "complete.json").read_bytes())
    attest(record, expected, job, ps.digest(marker), root)
    return record


def launch(preview):
    job = uuid.uuid4().hex
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch) if preview else WORK / ("stage_" + job)
        if not preview:
            work.mkdir(parents=True)
        target = work / "preview" if preview else folder(job)
        command = request(work, target, job)
        print(STUDY, job, command.count("--upload"), ps.digest(target / "source.json"), flush=True)
        if not preview:
            os.execvpe(
                command[0],
                command,
                os.environ
                | {
                    "PYTHONUNBUFFERED": "1",
                    "COLAB_CLI_REQUEST_TIMEOUT": "120",
                    "COLAB_CLI_ASSIGN_RETRIES": "0",
                },
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--preview", action="store_true")
    group.add_argument("--launch", action="store_true")
    group.add_argument("--audit")
    args = parser.parse_args()
    if args.audit:
        print(outputs(args.audit)["rollouts"])
    else:
        launch(args.preview)
