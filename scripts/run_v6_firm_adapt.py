import argparse
import json
import math
import shutil
import tempfile
import uuid
from pathlib import Path

import torch

from scripts import v6_firm_adapt as fit
from scripts import v6_firm_data as data
from scripts import v6_prosem as ps
from scripts import v6_study_job as dispatch
from scripts.run_v6_colab import MAX_PART, verify_download

ENTRY = "v6_firm_adapt.py"
LIMIT = 3600
SOURCES = (
    "adaptive_s2s/utterance_tokens.py",
    "adaptive_s2s/audio_hnet.py",
    "inkling_duplex/qwen_audio_bridge.py",
    "inkling_duplex/acoustic_generation.py",
    "inkling_duplex/utterance_bridge.py",
    "inkling_duplex/timed_bridge.py",
    "inkling_duplex/delivery_tokens.py",
    "inkling_duplex/certainty_tokens.py",
)


def directory(job):
    if uuid.UUID(hex=job).hex != job:
        raise ValueError("Unknown adaptation run")
    return data.ROOT / "runs" / job


def prepare(job):
    stamp, paths = data.originals()
    expected = ps.checked(data.INPUTS, ps.committed(data.INPUTS))
    if expected != data.metadata(stamp, paths):
        raise ValueError("Changed public training features")
    code = {k: Path("src") / k for k in SOURCES}
    code.update(
        {
            k: Path("scripts") / k
            for k in (ENTRY, "v6_prosem_qwen_gpu.py", "v6_reply_gpu.py", "v6_translate_gpu.py")
        }
    )
    files = (
        code
        | paths
        | {
            "inputs.json": data.INPUTS,
            "plan.json": data.DESIGN,
            "crema.json": data.corpus.DESIGN,
            "training.npz": data.TRAINING,
        }
    )
    if (
        set(paths) != {"wide.pt", "small.pt"}
        or len(files) != 18
        or any(
            p.is_symlink() or not p.is_file() or p.stat().st_size > MAX_PART for p in files.values()
        )
    ):
        raise ValueError("Unexpected upload file")
    manifest = {
        "job": job,
        "study": "firm_adapt",
        "files": {k: ps.committed(p) if k in code else ps.digest(p) for k, p in files.items()},
        "runner": ps.committed(Path("scripts/run_v6_firm_adapt.py")),
        "launcher": ps.committed(Path("scripts/v6_study_job.py")),
        "loader": ps.committed(Path("scripts/run_v6_colab.py")),
    }
    return files, manifest


def check_stats(arm, stats, model, cfg):
    swaps = 12 if arm.endswith("_shuffled") else 0
    epochs = cfg["epochs"]
    if (
        stats["paired"] != 24
        or stats["overrides"] != 6
        or len(stats["losses"]) != epochs
        or not all(math.isfinite(x) and x >= 0 for x in stats["losses"])
        or stats["updates"] != epochs * cfg["updates_per_epoch"]
        or stats["swaps"] != [swaps] * epochs
        or not 0 <= stats["replay_error"] <= 0.005
        or not 0 < stats["delta"] < math.inf
        or sum(p.numel() for p in model.parameters()) != stats["trainable"]
        or model.cfg.embedding != cfg["embedding_dimension"]
        or model.cfg.pad != cfg["audio_start_pad_end"][1]
    ):
        raise ValueError("Invalid fit statistics or token dimensions")


def verified(job):
    folder = directory(job)
    files, manifest = prepare(job)
    if json.loads((folder / "request.json").read_bytes()) != manifest:
        raise ValueError("Payload changed during adaptation")
    verify_download(folder, job)
    record = json.loads((folder / "complete.json").read_bytes())
    frozen = data.corpus.PLAN["frozen"]
    if (
        record["spec"] != ps.digest(folder / "request.json")
        or "T4" not in record["device"]
        or record["transformers"] != frozen["transformers"]
        or record["parameters"] != 752393024
        or not 0 < record["seconds"] <= LIMIT
        or not 0 < record["peak"] <= 16 * 1024**3
        or set(record["train"]) != set(fit.ARMS)
        or set(record["outputs"]) != {k + ".pt" for k in fit.ARMS}
    ):
        raise ValueError("Unexpected run environment or training inventory")
    cfg = fit.settings(data.SPEC, data.corpus.PLAN)
    for arm, stats in record["train"].items():
        saved = torch.load(folder / (arm + ".pt"), map_location="cpu", weights_only=True)
        model = fit.decode(arm, saved)
        check_stats(arm, stats, model, cfg)
        if not arm.startswith("codebook"):
            name = arm.split("_")[0]
            base = fit.decode(
                name, torch.load(files[name + ".pt"], map_location="cpu", weights_only=True)
            )
            if model.cfg != base.cfg or any(
                not torch.equal(a, b) for a, b in zip(model.buffers(), base.buffers(), strict=True)
            ):
                raise ValueError("Input normalization drift")
            delta = max(
                (a - b).abs().max().item()
                for a, b in zip(model.parameters(), base.parameters(), strict=True)
            )
            if not math.isclose(delta, stats["delta"], abs_tol=1e-7):
                raise ValueError("Bridge weights do not match recorded update")
    return folder, record


def lock():
    sealed = ps.checked(data.SEALED, ps.committed(data.SEALED))
    folder, record = verified(sealed["job"])
    if record != sealed:
        raise ValueError("Unsealed adaptation")
    return folder, record


def launch(preview):
    if data.SEALED.exists() and not preview:
        raise FileExistsError("Already fitted")
    job = uuid.uuid4().hex
    files, manifest = prepare(job)
    with tempfile.TemporaryDirectory() as td:
        temp = Path(td)
        target = temp / "preview" if preview else directory(job)
        cmd = dispatch.assemble(
            temp,
            target,
            "certainty",
            ENTRY,
            files,
            manifest,
            timeout=LIMIT,
            packages=["transformers==" + data.corpus.PLAN["frozen"]["transformers"]],
        )
        if preview:
            for name, path in files.items():
                dest = target / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, dest)
            _, _, fields, _ = fit.bundle(target, job)
            print(
                "checked",
                len(files),
                len(fields["target"]),
                len(fields["pairs"]),
                sum(p.stat().st_size for p in files.values()),
            )
            return
        print("study firm_adapt", job, flush=True)
        dispatch.execute(cmd)
    print("verified", verified(job)[1]["seconds"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--launch", action="store_true")
    modes.add_argument("--preview", action="store_true")
    modes.add_argument("--freeze", metavar="JOB")
    opts = parser.parse_args()
    if opts.freeze:
        _, record = verified(opts.freeze)
        ps.write_json(data.SEALED, record)
        print("sealed", len(record["train"]), record["seconds"])
    else:
        launch(opts.preview)
