import argparse
import json
import re
import tempfile
import uuid
from pathlib import Path

import numpy as np
import torch

from scripts import run_v6_direction as direction
from scripts import run_v6_native_code as parent
from scripts import run_v6_reply_lora as base
from scripts import v6_speech_centroids_data as centroids
from scripts import v6_speech_prompt_gpu as gpu

ps = parent.ps
data = parent.data
hardware = parent.hardware
remote = parent.remote
TRAINER = Path("scripts/v6_speech_prompt_gpu.py")
RUNNER = Path("scripts/run_v6_speech_prompt.py")
REPORT = Path("scripts/v6_speech_prompt_report.py")
DESIGN = ps.RESULTS / "speech_prompt_plan.json"
PLAN = json.loads(DESIGN.read_bytes())
STUDY = gpu.STUDY
PREDICTIONS = DESIGN.with_name("speech_prompt_predictions.json")
RESULTS = DESIGN.with_name("speech_prompt_test.json")
TIMEOUT = parent.TIMEOUT
ADDITIONS = (
    "speech_centroids",
    "speech_direction",
    "speech_prompt",
    "reply_lora",
    "context_bridge",
)
PROGRAMS = (
    "v6_reply_lora_gpu",
    "v6_decoder_scale_gpu",
    "v6_context_reply_gpu",
    "v6_speech_prompt_gpu",
)


def folder(job):
    if not isinstance(job, str) or not re.fullmatch("[a-f0-9]{32}", job):
        raise ValueError("Invalid speech prompt trial")
    return data.ROOT / "transfer" / job


def extras():
    return {
        **{
            f"inkling_duplex/{name}.py": Path(f"src/inkling_duplex/{name}.py") for name in ADDITIONS
        },
        **{f"{name}.py": Path(f"scripts/{name}.py") for name in PROGRAMS},
        "transfer.json": DESIGN,
        "centroids_inputs.json": centroids.INPUTS,
        "centroids.npy": centroids.TABLE,
        "adapters.json": base.DESIGN,
        "frozen.pt": direction.checkpoint(),
    }


def files(work):
    centroids.prepare()
    return parent.files(work) | extras()


def signature(payload, *, locked=False):
    additions = extras()
    previous = {
        **{name: Path("src") / name for name in parent.SOURCES},
        **{f"{name}.py": Path(f"scripts/{name}.py") for name in parent.PROGRAMS},
        **{part + "_code.npz": data.path(part) for part in ("train", "val", "test")},
        "inputs.json": data.INPUTS,
    }
    expected = previous | additions
    settings = (
        json.dumps(parent.settings(), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    )
    if (
        set(payload) != set(expected) | {"settings.json"}
        or any(payload[k] != p for k, p in expected.items())
        or any(path.is_symlink() or not path.is_file() for path in payload.values())
        or payload["settings.json"].name != "settings.json"
        or payload["settings.json"].read_bytes() != settings.encode("utf-8")
        or PLAN["study"] != STUDY
        or PLAN != ps.checked(DESIGN, ps.committed(DESIGN))
    ):
        raise ValueError("Unexpected transfer inputs")
    if locked and any(ps.committed(Path(p)) != sha for p, sha in PLAN["pins"].items()):
        raise ValueError("Frozen source files changed")
    signature = parent.signature(
        previous | {"settings.json": payload["settings.json"]}, locked=locked
    )
    inherited = signature["files"]
    hashes = inherited | {
        k: ps.committed(p) if locked and k.endswith(".py") else ps.digest(p)
        for k, p in additions.items()
    }
    stamps = ps.checked(data.INPUTS, ps.committed(data.INPUTS))
    table = ps.checked(centroids.INPUTS, ps.committed(centroids.INPUTS))
    if (
        hashes["centroids.npy"] != table["table"]["sha"]
        or hashes["frozen.pt"] != PLAN["ancestor_sha"]
        or any(
            hashes[part + "_code.npz"] != stamps["files"][part]["sha"]
            for part in ("train", "val", "test")
        )
        or any(
            hashes[k] != PLAN["pins"][str(p)] for k, p in expected.items() if str(p) in PLAN["pins"]
        )
    ):
        raise ValueError("Changed frozen parent or numerical inputs")
    if locked:
        signature["checks"].update({p.name: ps.committed(p) for p in (RUNNER, REPORT)})
    return signature | {
        "files": hashes,
        "study": STUDY,
        "trainer": hashes[TRAINER.name],
        "design": hashes["transfer.json"],
    }


def validate_command(command):
    required = {"--account": "auto", "--gpu": "T4", "--study": STUDY, "--timeout": str(TIMEOUT)}
    if (
        command[:6] != ["colab-pool", "run", "--account", "auto", "--gpu", "T4"]
        or command.count("--download") != 1
        or any(
            command.count(k) != 1 or command[command.index(k) + 1 : command.index(k) + 2] != [v]
            for k, v in required.items()
        )
    ):
        raise ValueError("Unexpected account, study, timeout or device")


def request(work, stage, target, job, *, locked=False):
    folder(job)
    payload = files(work)
    header = signature(payload, locked=locked)
    command = remote.stage(
        stage,
        target,
        "speechprompt",
        job,
        TRAINER,
        payload,
        header,
        data.PLAN["backbone"]["transformers"],
        TIMEOUT,
    )
    validate_command(command)
    return command


def preview(root, header):
    _, _, manifest, cfg = gpu.configuration(root, header, STUDY)
    for part, item in manifest["files"].items():
        batch = gpu.native.load(root, item, part, cfg)
        print(part, {k: list(v.shape) for k, v in batch.items()}, flush=True)
    gpu.acoustic.check(torch.from_numpy(np.load(root / "centroids.npy", allow_pickle=False)))
    weights = torch.load(root / "frozen.pt", map_location="cpu", weights_only=True)
    if len(weights["adapters"]["names"]) != 96:
        raise ValueError("Mismatched adapter count")


def launch(dry):
    if PREDICTIONS.exists() and not dry:
        raise FileExistsError("Test prediction bank sealed")
    job = uuid.uuid4().hex
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        root = work / "stage"
        root.mkdir()
        target = work / "preview" if dry else folder(job)
        command = request(work, root, target, job, locked=True)
        header = json.loads((target / "source.json").read_bytes())
        print(
            STUDY,
            job,
            command.count("--upload"),
            sum((root / k).stat().st_size for k in header["files"]),
            flush=True,
        )
        if dry:
            preview(root, header)
            return
        parent.execute(command)
    print("returned", job, round(outputs(job)["seconds"]), flush=True)


def outputs(job):
    target = folder(job)
    marker = target / "source.json"
    with tempfile.TemporaryDirectory() as scratch:
        expected = signature(files(Path(scratch)), locked=True)
    if json.loads(marker.read_bytes()) != expected:
        raise ValueError("Changed registered reply trial")
    parent.verify_download(target, job)
    record = json.loads((target / "complete.json").read_bytes())
    if (
        record["job"] != job
        or record["source"] != ps.digest(marker)
        or record["study"] != STUDY
        or record["plan"] != ps.committed(DESIGN)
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
