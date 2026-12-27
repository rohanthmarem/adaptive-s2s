import argparse
import json
import tempfile
import uuid
from pathlib import Path

from scripts import run_v6_attribute_transfer as transfer
from scripts import v6_nv_extended as expanded
from scripts import v6_study_job as remote
from scripts.v6_cache import digest
from scripts.v6_nv_precision import ACCELERATORS, resources

DESIGN = expanded.DESIGN.with_name("nv_width.json")
SPEC = json.loads(DESIGN.read_bytes())
RUNS = expanded.OUTPUT / "width"
PROGRAM = "v6_nv_width_gpu.py"


def prepare(job, gpu="L4"):
    resources(gpu, DESIGN)
    previous = expanded.OUTPUT / "previous.npy"
    table = expanded.OUTPUT / "expanded.npy"
    if (
        digest(previous) != SPEC["previous"]
        or digest(table) != expanded.CONFIG["blind_index"]
        or digest(expanded.DESIGN) != SPEC["source"]
        or digest(transfer.selection.RESULT) != SPEC["parent_selection"]
        or json.loads(transfer.selection.RESULT.read_bytes())["selected"]
        != SPEC["parent"]
    ):
        raise ValueError("Input or parent selection has changed")
    keep = {"scale232.pt", "partial12.pt", "fit_joint.pt"}
    files = {
        k: p
        for k, p in transfer.common_sources().items()
        if k in keep or k.endswith((".py", ".json"))
    }
    if files.keys() & keep != keep:
        raise ValueError("Missing required checkpoint")
    files.update(
        {
            name: transfer.ROOT / "scripts" / name
            for name in (
                PROGRAM,
                "v6_nv_storage.py",
                "v6_nv_archive.py",
                "v6_nv_precision.py",
            )
        }
    )
    files.update(
        {
            "adaptive_s2s/wider_affect.py": transfer.ROOT
            / "src/adaptive_s2s/wider_affect.py",
            DESIGN.name: DESIGN,
            "nv_width_audio.json": DESIGN.with_name("nv_width_audio.json"),
            expanded.DESIGN.name: expanded.DESIGN,
            previous.name: previous,
            table.name: table,
        }
    )
    if gpu == "T4":
        recover = DESIGN.with_name("nv_width_fallback.json")
        files[recover.name] = recover
    request = {
        "accelerator": gpu,
        "job": job,
        "driver": digest(Path(__file__)),
        "files": {k: digest(p) for k, p in files.items()},
    }
    return files, request


def verify(target, request):
    receipt = json.loads((target / "complete.json").read_bytes())
    if (
        request != json.loads((target / "request.json").read_bytes())
        or request["job"] != receipt["job"]
        or receipt["execution"] != resources(request["accelerator"], DESIGN)
        or receipt["request"] != digest(target / "request.json")
    ):
        raise ValueError("Wrong run")
    sources = receipt["archives"]
    if (
        sources.keys() != expanded.CONFIG["archives"].keys()
        or any(
            v["source"] != expanded.CONFIG["archives"][k]["sha"]
            for k, v in sources.items()
        )
        or sum(v["kept"] for v in sources.values())
        != sum(pair[0] for pair in expanded.CONFIG["new"].values())
    ):
        raise ValueError("Missing source coverage")
    arms = SPEC["models"]
    files = {"ledger.npy"}
    files.update(f"{k}.{s}" for k in arms[1:] for s in ("json", "pt"))
    files.update(f"{k}_{s}.npz" for k in arms for s in ("dev", "hold"))
    if receipt["outputs"] != {k: digest(target / k) for k in files}:
        raise ValueError("Missing or altered output")
    return receipt


def launch(folder, preview, gpu="L4"):
    if gpu not in ACCELERATORS:
        raise ValueError("Unsupported width accelerator")
    job = uuid.uuid4().hex
    files, request = prepare(job, gpu)
    path = folder / "check" if preview else RUNS / job
    cmd = remote.assemble(
        folder,
        path,
        "broader",
        PROGRAM,
        files,
        request,
        gpu=gpu,
        timeout=39600,
        packages=["praat-parselmouth==0.4.7", "soundfile==0.13.1", "soxr==1.0.0"],
    )
    print(
        "prepared",
        job,
        cmd.count("--upload"),
        round(sum(p.stat().st_size for p in files.values()) / 2**20, 1),
        flush=True,
    )
    if not preview:
        remote.execute(cmd)
        print("verified", job, len(verify(path, request)["outputs"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--gpu", choices=ACCELERATORS, default="L4")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as root:
        launch(Path(root), args.preview, args.gpu)
