from __future__ import annotations

import argparse
import copy
import math
import pickletools
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from scripts import v6_crosswave_assignment as remote
from scripts import v6_crosswave_gpu as gpu
from scripts.v6_cache import digest
from scripts.v6_study_job import assemble

PLAN = Path("experiments/encoder_v6/crosswave_plan.json")
CHECK = PLAN.with_name("crosswave_check.json")
INPUTS = PLAN.with_name("crosswave_inputs.json")
FIT = PLAN.with_name("crosswave_adapters.json")
ADAPTED = PLAN.with_name("crosswave_adapted_check.json")
ROOT = Path("out/encoder_v6/crosswave")
WF = PLAN.with_name("wf_inputs.json")
ASSETS = {
    gpu.PROGRAM: Path("scripts") / gpu.PROGRAM,
    **{k: Path("src", k) if k.startswith("adaptive_s2s/") else Path(k) for k in gpu.PINS},
}
PINS = (
    PLAN,
    CHECK,
    INPUTS,
    WF,
    Path("scripts/run_v6_crosswave.py"),
    Path("scripts/v6_crosswave_assignment.py"),
    Path("scripts/v6_crosswave_features.py"),
    Path("scripts/v6_study_job.py"),
    Path("scripts/run_v6_colab.py"),
    Path("scripts/v6_cache.py"),
    Path("src/adaptive_s2s/crosswave_hf.py"),
)


def committed(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or linked file {path}")
    blob = subprocess.check_output(["git", "show", f"HEAD:{path.as_posix()}"])
    if blob != path.read_bytes():
        raise ValueError(f"Uncommitted P65 source or evidence {path}")
    return digest(path)


def design():
    if committed(PLAN) != gpu.PLAN_SHA:
        raise ValueError("Changed XLS-R protocol")
    plan = gpu.load(PLAN)
    train = plan["training"]
    base = plan["base"]
    if (
        plan["study"] != "P65"
        or gpu.encoded({k: train[k] for k in gpu.SETTINGS}) != gpu.encoded(gpu.SETTINGS)
        or train["account"] != "auto"
        or train["gpu"] != "T4_or_larger"
        or base["revision"] != gpu.REVISION
        or base["repo"] != gpu.REPO
        or base["sha"] != gpu.BASE_SHA
        or base["config_sha"] != gpu.CONFIG_SHA
        or plan["data"]["n"] != gpu.N
        or plan["data"]["frames"] != gpu.FRAMES
        or plan["context"]["taps"] != [8, 12, 15, 18]
        or plan["pins"][WF.name] != committed(WF)
    ):
        raise ValueError("Unregistered XLS-R training protocol")
    return plan


def request(proof, assets, job, device, inputs, parity):
    gpu.require_keys(proof, ("n", "frames", "dtype", "width", "packs", "pins", "split"))
    gpu.require_keys(assets, ASSETS)
    gpu.require_keys(proof["packs"], gpu.SHARDS)
    if (
        proof["width"] != 512
        or proof["dtype"] != "float16"
        or list(proof["packs"]) != list(gpu.SHARDS)
        or not gpu.identifier(proof["split"])
        or len(set(proof["packs"].values())) != len(gpu.SHARDS)
    ):
        raise ValueError("Unexpected XLS-R feature manifest")
    spec = {
        "job": job,
        "gpu": device,
        "n": proof["n"],
        "frames": proof["frames"],
        "plan": gpu.PLAN_SHA,
        "inputs": inputs,
        "parity": copy.deepcopy(parity),
        "training": copy.deepcopy(gpu.SETTINGS),
        "shards": list(gpu.SHARDS),
        "files": assets | proof["packs"],
    }
    gpu.validate_request(spec, job)
    return spec


def anonymous(path):
    import numpy as np

    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= 44_000_000:
        raise ValueError("Invalid XLS-R upload file")
    with ZipFile(path) as archive:
        if (
            sorted(archive.namelist()) != ["frames.npy", "lengths.npy"]
            or archive.comment
            or min(i.header_offset for i in archive.infolist()) != 0
            or any(i.comment or i.compress_type != ZIP_STORED for i in archive.infolist())
        ):
            raise ValueError("Only anonymous frames and lengths may be uploaded")
        with archive.open("lengths.npy") as member:
            if np.lib.format.read_magic(member) != (1, 0):
                raise ValueError("Expected the frozen NPZ length format")
            shape, _, dtype = np.lib.format.read_array_header_1_0(member)
            if (
                len(shape) != 1
                or not 0 < shape[0] <= gpu.N
                or dtype != np.int64
                or archive.getinfo("lengths.npy").file_size != member.tell() + shape[0] * 8
            ):
                raise ValueError("Invalid XLS-R length layout")
            n = np.frombuffer(member.read(), dtype=dtype)
            if not ((n >= 4) & (n <= 256) & (n % 4 == 0)).all():
                raise ValueError("Invalid XLS-R frame counts")
        with archive.open("frames.npy") as member:
            if np.lib.format.read_magic(member) != (1, 0):
                raise ValueError("Expected the frozen NPZ frame format")
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(member)
            if (
                dtype != np.float16
                or shape != (int(n.sum()), 512)
                or fortran
                or archive.getinfo("frames.npy").file_size != member.tell() + math.prod(shape) * 2
            ):
                raise ValueError("Unexpected XLS-R frame layout")
            while block := member.read(2**20):
                if not np.isfinite(np.frombuffer(block, dtype=dtype)).all():
                    raise ValueError("Nonfinite XLS-R training frames")
    return len(n), int(n.sum())


def bundle(job, device):
    from scripts import v6_crosswave_features as bank

    design()
    if (bank.PLAN, bank.CHECK, bank.INPUTS, bank.ROOT) != (PLAN, CHECK, INPUTS, ROOT):
        raise ValueError("Unexpected XLS-R evidence paths")
    lineage = {str(path): committed(path) for path in PINS}
    parity = gpu.load(CHECK)
    gpu.validate_parity(parity)
    proof = bank.frozen()
    if (
        gpu.encoded(proof) != gpu.encoded(gpu.load(INPUTS))
        or proof["split"] != gpu.load(WF)["split"]
        or any(proof["pins"].get(str(k)) != lineage[str(k)] for k in (PLAN, CHECK))
    ):
        raise ValueError("Changed XLS-R extraction evidence")
    sources = {name: committed(path) for name, path in ASSETS.items()}
    req = request(proof, sources, job, device, lineage[str(INPUTS)], parity)
    packets = {name: bank.packet(name) for name in gpu.SHARDS}
    rows = frames = 0
    for name, path in packets.items():
        if path.name != name or digest(path) != req["files"][name]:
            raise ValueError("Invalid or changed XLS-R packet")
        count, length = anonymous(path)
        rows += count
        frames += length
    if (rows, frames) != (gpu.N, gpu.FRAMES):
        raise ValueError("Wrong XLS-R feature totals")
    return req, ASSETS | packets, lineage


def tensor_metadata(blob, shapes):
    accepted = {
        "PROTO", "EMPTY_DICT", "BINPUT", "LONG_BINPUT", "MARK", "BINUNICODE", "GLOBAL",
        "BINGET", "LONG_BINGET", "TUPLE", "TUPLE1", "TUPLE2", "TUPLE3", "BINPERSID",
        "BININT", "BININT1", "BININT2", "NEWFALSE", "EMPTY_TUPLE", "REDUCE", "SETITEMS",
        "SETITEM", "STOP",
    }
    expected = []
    for size in shapes.values():
        strides = [math.prod(size[i + 1 :]) for i in range(len(size))]
        expected.extend((math.prod(size), 0, *size, *strides))
    numbers, keys, storage = [], [], []
    records = 0
    globals_seen = set()
    end = None
    for op, value, pos in pickletools.genops(blob):
        if op.name not in accepted or (op.name == "PROTO" and value != 2):
            raise ValueError("Unexpected adapter serialization")
        if op.name == "GLOBAL":
            globals_seen.add(value)
        elif op.name == "BINUNICODE":
            if value.isdecimal():
                storage.append(value)
            elif value not in ("storage", "cpu"):
                keys.append(value)
        elif op.name.startswith("BININT"):
            numbers.append(value)
        elif op.name == "BINPERSID":
            records += 1
        elif op.name == "STOP":
            end = pos + 1
    if (
        end != len(blob)
        or keys != list(shapes)
        or storage != [str(i) for i in range(len(shapes))]
        or records != len(shapes)
        or numbers != expected
        or globals_seen != {
            "torch._utils _rebuild_tensor_v2", "torch FloatStorage", "collections OrderedDict"
        }
    ):
        raise ValueError("Unexpected adapter names, storage type, dimensions or strides")


def check_adapter(path, sha, shapes):
    import numpy as np

    total = 4 * sum(math.prod(size) for size in shapes.values())
    if (
        path.is_symlink()
        or not path.is_file()
        or not total <= path.stat().st_size <= total + 2**20
        or digest(path) != sha
    ):
        raise ValueError("Changed or incomplete XLS-R adapter")
    with ZipFile(path) as archive:
        names = set(archive.namelist())
        tensors = {f"archive/data/{i}" for i in range(len(shapes))}
        mandatory = {"archive/data.pkl", "archive/version", "archive/byteorder"}
        optional = {
            "archive/.format_version", "archive/.storage_alignment", "archive/.data/serialization_id"
        }
        if (
            len(names) != len(archive.infolist())
            or not (tensors | mandatory) <= names <= (tensors | mandatory | optional)
            or any(i.compress_type != ZIP_STORED for i in archive.infolist())
            or archive.getinfo("archive/data.pkl").file_size > 2**20
            or archive.read("archive/byteorder") != b"little"
        ):
            raise ValueError("Incompatible XLS-R adapter archive")
        tensor_metadata(archive.read("archive/data.pkl"), shapes)
        for i, (key, size) in enumerate(shapes.items()):
            info = archive.getinfo(f"archive/data/{i}")
            if info.file_size != 4 * math.prod(size):
                raise ValueError(f"Wrong storage length for {key}")
            nonzero = False
            with archive.open(info) as data:
                while block := data.read(2**20):
                    values = np.frombuffer(block, dtype="<f4")
                    if not np.isfinite(values).all():
                        raise ValueError(f"Nonfinite adapter data for {key}")
                    nonzero = nonzero or bool(np.any(values))
            if key.endswith(".up.weight") and not nonzero:
                raise ValueError(f"Missing adapter update for {key}")


def parts(folder, hashes):
    gpu.require_keys(hashes, gpu.PARTS)
    for name in gpu.PARTS:
        path = folder / name
        if (
            path.is_symlink()
            or not path.is_file()
            or not 0 < path.stat().st_size <= gpu.PART_BYTES
            or (name != gpu.PARTS[-1] and path.stat().st_size != gpu.PART_BYTES)
            or digest(path) != hashes[name]
        ):
            raise ValueError("Invalid XLS-R adapter part")
        yield path


def reassemble(folder, receipt):
    if "parts" not in receipt:
        raise ValueError("Missing transfer receipt or failed XLS-R job")
    packets = list(parts(folder, receipt["parts"]))
    path = folder / "adapter.pt"
    with path.open("xb") as target:
        for packet in packets:
            with packet.open("rb") as source:
                shutil.copyfileobj(source, target, length=2**20)
    if digest(path) != receipt["adapter"]:
        raise ValueError("Reassembled adapter digest mismatch")


def validate(receipt, req, folder):
    gpu.require_keys(
        receipt,
        (
            "job", "request", "adapter", "parts", "base", "config", "device", "capacity", "peak",
            "torch", "replay", "training", "seconds",
        ),
    )
    gpu.validate_device(req["gpu"], receipt["device"], receipt["capacity"])
    fit = receipt["training"]
    gpu.require_keys(fit, ("parameters", "position", "full"))
    if (
        receipt["job"] != req["job"]
        or receipt["request"] != digest(folder / "request.json")
        or not gpu.identifier(receipt["adapter"])
        or receipt["base"] != gpu.BASE_SHA
        or receipt["config"] != gpu.CONFIG_SHA
        or not gpu.version(receipt["torch"])
        or receipt["replay"] != "all_taps_equal"
        or not gpu.bounded(receipt["seconds"], 0, gpu.TIMEOUT)
        or not 0 < receipt["seconds"] < gpu.TIMEOUT
        or type(receipt["peak"]) is not int
        or not 367960064 * 4 <= receipt["peak"] <= receipt["capacity"]
        or type(fit["parameters"]) is not int
        or fit["parameters"] != gpu.COUNTS["trainable"]
    ):
        raise ValueError("Invalid XLS-R training receipt")
    for stage, key in (("position", "position_epochs"), ("full", "epochs")):
        gpu.check_phase(
            fit[stage], gpu.N, gpu.SETTINGS[key], gpu.SETTINGS["batch"], stage == "position"
        )
    shapes = gpu.shapes()
    if sum(math.prod(s) for s in shapes.values()) != fit["parameters"]:
        raise ValueError("Inconsistent adapter parameter count")
    list(parts(folder, receipt["parts"]))
    check_adapter(folder / "adapter.pt", receipt["adapter"], shapes)


def reservation(folder):
    return {
        "job": folder.name,
        "request": digest(folder / "request.json"),
        "lineage": digest(folder / "lineage.json"),
    }


def record(job):
    if not gpu.identifier(job, 32):
        raise ValueError("Invalid XLS-R job identifier")
    folder = ROOT / job
    if (
        folder.is_symlink()
        or any(p.is_symlink() or not p.is_file() for p in folder.iterdir())
        or {p.name for p in folder.iterdir()}
        != {"request.json", "lineage.json", "adapter.pt", "receipt.json", *gpu.PARTS}
        or gpu.load(ROOT / "training_attempt.json") != reservation(folder)
    ):
        raise ValueError("Unrecognized or incomplete XLS-R job")
    saved = gpu.load(folder / "request.json")
    gpu.validate_request(saved, job)
    req, _, lineage = bundle(job, saved["gpu"])
    if (
        gpu.encoded(req) != gpu.encoded(saved)
        or gpu.load(folder / "lineage.json") != lineage
    ):
        raise ValueError("Changed XLS-R job or source lineage")
    receipt = gpu.load(folder / "receipt.json")
    validate(receipt, req, folder)
    return {
        "inputs": lineage[str(INPUTS)],
        "parity": lineage[str(CHECK)],
        "pins": lineage,
        "training": receipt,
    }


def trained():
    committed(FIT)
    evidence = gpu.load(FIT)
    job = evidence["training"]["job"]
    if gpu.encoded(evidence) != gpu.encoded(record(job)):
        raise ValueError("Changed XLS-R training evidence")
    return ROOT / job / "adapter.pt"


def frozen():
    from scripts import v6_crosswave_check as proof

    if proof.ADAPTED != ADAPTED:
        raise ValueError("Unexpected adapted XLS-R check path")
    proof.verify(ADAPTED)
    committed(ADAPTED)
    fit = gpu.load(FIT)["training"]
    if not gpu.identifier(fit["job"], 32):
        raise ValueError("Invalid adapted XLS-R job")
    path = ROOT / fit["job"] / "adapter.pt"
    if digest(path) != fit["adapter"]:
        raise ValueError("Changed adapter after parity")
    gpu.validate_parity(gpu.load(ADAPTED), fit["adapter"])
    return path


def command(temp, target, req, files):
    device = req["gpu"]
    cmd = assemble(
        temp, target, "crosswave", gpu.PROGRAM, files, req, gpu=device, timeout=gpu.TIMEOUT
    )
    start = cmd.index("--download")
    if (
        cmd[:6] != ["colab-pool", "run", "--account", "auto", "--gpu", device]
        or cmd[start + 1 : start + 3] != [f"/content/results:{target}", "--download-on-fail"]
        or "--keep" in cmd
    ):
        raise ValueError("Unexpected XLS-R execution command")
    cmd[start : start + 2] = [
        word
        for name in ("receipt.json", *gpu.PARTS)
        for word in ("--download", f"/content/results/{name}:{target / name}")
    ]
    return cmd


def launch(preview, device="T4"):
    marker = ROOT / "training_attempt.json"
    if not preview and any(path.exists() for path in (marker, FIT, ADAPTED)):
        raise ValueError("XLS-R training already attempted or frozen")
    job = uuid.uuid4().hex
    req, files, lineage = bundle(job, device)
    with tempfile.TemporaryDirectory() as work:
        temp = Path(work)
        target = temp / "preview" if preview else ROOT / job
        cmd = command(temp, target, req, files)
        gpu.store(target / "lineage.json", lineage)
        print(
            "crosswave",
            job,
            device,
            cmd.count("--upload"),
            sum(p.stat().st_size for p in files.values()),
            flush=True,
        )
        if not preview:
            gpu.store(marker, reservation(target))
            try:
                remote.execute(cmd)
                info = gpu.load(target / "receipt.json")
                reassemble(target, info)
                validate(info, req, target)
            except remote.NoCapacity as error:
                untouched = {p.name for p in target.iterdir()} == {
                    "request.json",
                    "lineage.json",
                } and gpu.load(marker) == reservation(target)
                gpu.store(
                    target / "abort.json",
                    {"error": "NoCapacity", "assignment": str(error)},
                )
                if untouched:
                    marker.rename(target / "unassigned.json")
                raise
            except BaseException as error:
                gpu.store(target / "abort.json", {"error": type(error).__name__})
                raise
            print("returned", job, info["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    task = cli.add_mutually_exclusive_group(required=True)
    task.add_argument("--preview", action="store_true")
    task.add_argument("--launch", action="store_true")
    task.add_argument("--freeze", metavar="JOB")
    task.add_argument("--verify-trained", action="store_true")
    task.add_argument("--verify", action="store_true")
    cli.add_argument("--gpu", choices=tuple(gpu.DEVICES), default="T4")
    args = cli.parse_args()
    if args.freeze is not None:
        result = record(args.freeze)
        gpu.store(FIT, result)
        print(result["training"]["training"])
    elif args.verify_trained:
        print(digest(trained()))
    elif args.verify:
        print(digest(frozen()))
    else:
        launch(args.preview, args.gpu)
