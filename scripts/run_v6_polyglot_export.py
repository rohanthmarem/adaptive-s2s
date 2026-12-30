import argparse
import hashlib
import json
import os
import re
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np

ROOT = Path("out/encoder_v6/polyglot")
OUTPUT = ROOT / "exports"
HERE = Path("scripts/run_v6_polyglot_export.py")
PLAN = Path("experiments/encoder_v6/polyglot_export_plan.json")
PROTOCOL = "9e63210bbf168083ca4795479e1a69057b0602f4a8471f3827bd534b3cda667f"
PARITY = "94a6eb482a61c547d7991253f95afe085da7d4ace1d2e9827cdf3daf25e2ad15"
STUDY = "polyglot_export"
CALIBRATION = "calibration"
DEV = "development"
SPLITS = (CALIBRATION, DEV, "cremad", "ravdess", "italian")
KEYS = tuple(f"{branch}{tap}" for branch in ("raw", "poly") for tap in (4, 8, 12))
TICKS = [16, 9, 16, 8, 13, 4, 1, 14]
SEEDS = ("296109", "296110")
VERSION = "5.27.1"
PRIOR_HARDWARE = PLAN.with_name("polyglot_export_hardware.json")
HARDWARE = PLAN.with_name("polyglot_export_t4.json")
DEVICE_PIN = "a96e213d786fadd4234df37ad4216cad29bcfa0ab81d14732edb560571303eb5"
GPU = "T4"
DEVICE = "Tesla T4"
CAPABILITY = (7, 5)
BUDGET = 18000
MODULES = (
    "scripts/v6_cache.py",
    "scripts/v6_chunk_gpu.py",
    *(
        f"scripts/v6_polyglot_{k}.py"
        for k in (
            "accelerated",
            "gpu",
            "inputs",
            "parity",
            "pool",
            "precision",
            "export",
        )
    ),
    *(
        f"src/adaptive_s2s/{k}.py"
        for k in ("chunk_teacher", "listener_reference", "polyglot", "polyglot_mel")
    ),
)


def regular(path):
    if path.resolve() != path.absolute() or not path.is_file():
        raise ValueError(f"Unexpected file at {path}")
    return path


def sha(path):
    with regular(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def receipt(split):
    if split not in SPLITS:
        raise ValueError("Unregistered speech split")
    return PLAN.with_name(f"polyglot_export_{split}.json")


def folder(run):
    if not re.fullmatch(r"[0-9a-f]{32}", run):
        raise ValueError("Invalid job identifier")
    return OUTPUT / run


def arrays(rows, data):
    if set(data) != set(KEYS) or any(
        not isinstance(x, np.ndarray)
        or x.dtype != np.float32
        or x.shape != (rows, 1536)
        or not np.isfinite(x).all()
        for x in data.values()
    ):
        raise ValueError("Invalid multilingual moments")


def stream(rows):
    previous = 0
    for i, r in enumerate(rows):
        lo, hi = r["lo"], r["hi"]
        if not (
            type(lo) is int
            and type(hi) is int
            and previous == lo
            and lo < hi <= lo + 64
            and type(r["ticks"]) is int
            and hi - lo <= r["ticks"] <= (hi - lo) * 256
        ):
            raise ValueError("Invalid block sequence")
        yield i, lo, hi, r
        previous = hi


def target(i, lo):
    return Path(f"features_{i // 16:02d}") / f"{lo:05d}.npz"


def extract(engine, rows, root, out):
    result = []
    start = time.perf_counter()
    for i, lo, hi, row in stream(rows):
        path = root / row["path"]
        if not path.resolve().is_relative_to(root.resolve()) or sha(path) != row["sha"]:
            raise ValueError("Changed acoustic packet")
        with np.load(path, allow_pickle=False) as z:
            if len(z.files) != 2 or set(z.files) != {"mel", "ticks"}:
                raise ValueError("Only anonymous acoustic inputs allowed")
            pkt = dict(z)
        ticks = pkt["ticks"]
        if (
            ticks.shape != (hi - lo,)
            or ticks.dtype != np.int64
            or ticks.min() < 1
            or ticks.max() > 256
            or ticks.sum() != row["ticks"]
            or pkt["mel"].dtype != np.float16
            or pkt["mel"].shape != (row["ticks"] * 8, 80)
            or not np.isfinite(pkt["mel"]).all()
        ):
            raise ValueError("Unexpected input support")
        values = engine.encode(pkt)
        arrays(hi - lo, values)
        if i == 0:
            repeated = engine.encode(pkt)
            arrays(hi - lo, repeated)
            if any(v.tobytes() != repeated[k].tobytes() for k, v in values.items()):
                raise ValueError("First block replay changed")
        file = out / target(i, lo)
        file.parent.mkdir(exist_ok=True)
        with file.open("xb") as f:
            np.savez(f, **values)
        result.append({"lo": lo, "hi": hi, "sha": sha(file)})
        if not i % 10 or i == len(rows) - 1:
            print(
                "features",
                i + 1,
                len(rows),
                hi,
                round(time.perf_counter() - start, 3),
                flush=True,
            )
    return result


def blocks(rows, records, root):
    if len(rows) != len(records):
        raise ValueError("Incomplete export")
    result = []
    for i, lo, hi, _ in stream(rows):
        path = root / target(i, lo)
        digest = sha(path)
        if (
            records[i] != {"lo": lo, "hi": hi, "sha": digest}
            or path.stat().st_size > 2_500_000
        ):
            raise ValueError("Changed export block")
        with np.load(path, allow_pickle=False) as data:
            if len(data.files) != len(KEYS):
                raise ValueError("Duplicate or missing taps")
            arrays(hi - lo, dict(data))
        result.append((lo, hi, path, digest))
    return result


def matches(device):
    return device == DEVICE


def hardware():
    return {
        "hardware": DEVICE_PIN,
        "gpu": GPU,
        "device": DEVICE,
        "compute_capability": list(CAPABILITY),
        "deadline_s": BUDGET,
    }


def pinned(row):
    return (
        all(row.get(k) == v for k, v in hardware().items())
        and type(row["deadline_s"]) is int
        and all(type(x) is int for x in row["compute_capability"])
    )


def public_specs():
    from scripts.v6_prosem import committed

    if committed(PLAN) != PROTOCOL or committed(HARDWARE) != DEVICE_PIN:
        raise ValueError("Unexpected export protocol")
    registration = json.loads(HARDWARE.read_bytes())
    if (
        committed(PRIOR_HARDWARE) != registration["previous_hardware"]
        or committed(Path("scripts/v6_crosswave_assignment.py")) != registration["assignment_classifier"]
        or registration["protocol"] != PROTOCOL
        or registration["device"] != GPU
        or registration["device_name"] != DEVICE
        or registration["compute_capability"] != list(CAPABILITY)
        or registration["deadline_s"] != BUDGET
        or registration["applies_to"] != list(SPLITS)
    ):
        raise ValueError("Unexpected T4 amendment")
    pins = json.loads(PLAN.read_bytes())["pins"]
    for path, key in pins.items():
        if committed(regular(Path(path))) != key:
            raise ValueError(f"Changed P64 dependency {path}")
    if committed(Path("scripts/v6_polyglot_export.py")) != PARITY:
        raise ValueError("Changed comparison code")

    def prior(name):
        return json.loads(PLAN.with_name("polyglot_" + name + ".json").read_bytes())

    plan = prior("plan")
    proof = prior("precision_plan")
    adapter = prior("adapters")["training"]
    if adapter["adapter"] != proof["lineage"]["training"]:
        raise ValueError("Mismatch with registered student")
    return (
        {"backbone": plan["backbone"], "parity": plan["parity"]},
        {
            "study": proof["study"],
            "extra_seed": proof["extra_seed"],
            "lineage": {k: proof["lineage"][k] for k in ("settings", "training")},
        },
        adapter,
    )


def inputs(split):
    from scripts.v6_prosem import committed

    receipt(split)
    plan, protocol, adapter = public_specs()
    sources = {k.removeprefix("src/"): Path(k) for k in MODULES}
    sources[HERE.name] = HERE
    sources["adapter.pt"] = ROOT / adapter["job"] / "adapter.pt"
    for name in ("config.json", "preprocessor_config.json"):
        sources[name] = ROOT / "base" / name
        if sha(sources[name]) != plan["backbone"]["files"][name]["sha256"]:
            raise ValueError("Public model configuration mismatch")
    if sha(sources["adapter.pt"]) != adapter["adapter"]:
        raise ValueError("Invalid student checkpoint")
    rows = []
    lineage = {}
    if split != CALIBRATION:
        from scripts import v6_polyglot_portable as portable

        cal = receipt(CALIBRATION)
        lineage["calibration"] = committed(cal)
        previous = json.loads(cal.read_bytes())
        if (
            not pinned(previous["record"])
            or previous["protocol"] != PROTOCOL
            or previous["hardware"] != DEVICE_PIN
        ):
            raise ValueError("Device differs from the successful calibration")
        if split != DEV:
            lineage["fit"] = committed(portable.FIT)
            lineage["development"] = committed(receipt(DEV))
        seal = portable.frozen(split)
        lineage["inputs"] = committed(portable.receipt(split))
        group = 0
        size = 0
        for part in seal["blocks"]:
            lo = part["lo"]
            path = portable.packet(portable.directory(split), lo)
            nbytes = regular(path).stat().st_size
            if size + nbytes > 40_000_000:
                size = 0
                group += 1
            key = f"mel_{group:02d}/{lo:05d}.npz"
            sources[key] = path
            rows.append(
                {k: part[k] for k in ("lo", "hi", "ticks", "sha")} | {"path": key}
            )
            size += nbytes
        if (
            not rows
            or rows[-1]["hi"] != seal["rows"]
            or sum(r["ticks"] for r in rows) != seal["ticks"]
        ):
            raise ValueError("Incomplete portable rows")
    files = {
        k: committed(regular(p)) if k.endswith(".py") else sha(p)
        for k, p in sources.items()
    }
    meta = {
        "study": STUDY,
        "split": split,
        "trainer": files[HERE.name],
        "files": files,
        "protocol": PROTOCOL,
        "settings": protocol,
        "geometry": plan,
        "packets": rows,
        "lineage": lineage,
        **hardware(),
    }
    structure(meta)
    return sources, meta


def structure(meta):
    receipt(meta["split"])
    files = meta["files"]
    want = {k.removeprefix("src/") for k in MODULES} | {
        HERE.name,
        "adapter.pt",
        "preprocessor_config.json",
        "config.json",
    }
    rows = meta["packets"]
    if (
        meta["protocol"] != PROTOCOL
        or meta["study"] != STUDY
        or not pinned(meta)
        or meta["trainer"] != files[HERE.name]
        or files["scripts/v6_polyglot_export.py"] != PARITY
        or (not rows) != (meta["split"] == CALIBRATION)
        or files["adapter.pt"] != meta["settings"]["lineage"]["training"]
        or set(files) != want | {r["path"] for r in rows}
        or any(not re.fullmatch("[0-9a-f]{64}", s) for s in files.values())
    ):
        raise ValueError("Unexpected notebook payload")
    for _, lo, _, row in stream(rows):
        if (
            set(row) != {"lo", "hi", "path", "sha", "ticks"}
            or files[row["path"]] != row["sha"]
            or not re.fullmatch(rf"mel_[0-9]{{2}}/{lo:05d}\.npz", row["path"])
        ):
            raise ValueError("Packet digest or layout mismatch")


def verify_inputs(root, source):
    path = root / "source.json"
    if sha(path) != source:
        raise ValueError("Source metadata mismatch")
    meta = json.loads(path.read_bytes())
    structure(meta)
    for k, digest in meta["files"].items():
        if sha(root / k) != digest:
            raise ValueError(f"Staged file changed {k}")
    return meta


def attempt(split):
    receipt(split)
    return OUTPUT / f"attempt_{split}.json"


def reservation(run, split, source):
    folder(run)
    receipt(split)
    return dump({
        "job": run, "split": split, "source": source, "protocol": PROTOCOL, **hardware(),
    })


def submit(cmd):
    import subprocess
    import sys

    from scripts import v6_crosswave_assignment as remote

    env = os.environ | {
        "PYTHONUNBUFFERED": "1",
        "COLAB_CLI_ASSIGN_RETRIES": "0",
        "COLAB_CLI_REQUEST_TIMEOUT": "120",
    }
    trace = bytearray()
    with subprocess.Popen(
        cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    ) as child:
        while block := child.stdout.read1(16384):
            if len(trace) <= 16384:
                trace.extend(block)
            sys.stdout.buffer.write(block)
            sys.stdout.buffer.flush()
    if child.returncode == 0:
        return None
    if (
        child.returncode == 1 and 0 < len(trace) <= 16384
        and remote.refused(bytes(trace), cmd[cmd.index("--session") + 1], GPU)
    ):
        return bytes(trace)
    raise subprocess.CalledProcessError(child.returncode, cmd)


def dispatch(cmd, run, split, source):
    from scripts.v6_crosswave_assignment import NoCapacity

    target_dir = folder(run)
    marker = attempt(split)
    bound = reservation(run, split, source)
    if receipt(split).exists() or sha(target_dir / "source.json") != source:
        raise ValueError("Frozen split or changed dispatch source")
    with marker.open("xb") as f:
        f.write(bound)
    refusal = submit(cmd)
    if refusal is not None:
        log = target_dir / "preassignment.log"
        with open(log, "xb", opener=lambda path, flags: os.open(path, flags, 0o600)) as f:
            f.write(refusal)
        digest = hashlib.sha256(refusal).hexdigest()
        if (
            {p.name for p in target_dir.iterdir()} != {"source.json", log.name}
            or sha(target_dir / "source.json") != source
            or sha(log) != digest or regular(marker).read_bytes() != bound
        ):
            raise ValueError("Ambiguous preassignment state, retaining reservation")
        with (target_dir / "abort.json").open("xb") as f:
            f.write(dump({"error": "NoCapacity", "assignment": digest}))
        marker.rename(target_dir / "unassigned.json")
        raise NoCapacity(digest)
    record = json.loads(regular(target_dir / "complete.json").read_bytes())
    if record["job"] != run or record["source"] != source or not pinned(record):
        raise ValueError("Incomplete export receipt")


def launch(split, preview):
    from scripts.v6_frozen_job import stage

    if not preview and (receipt(split).exists() or attempt(split).exists()):
        raise FileExistsError("This export is already attempted or frozen")
    run = uuid.uuid4().hex
    sources, meta = inputs(split)
    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp).resolve()
        target_dir = staging / "preview" if preview else folder(run)
        work = staging / "files"
        work.mkdir()
        cmd = stage(
            work, target_dir, "polyexport", run, HERE, sources, meta, VERSION, BUDGET
        )
        if (
            cmd[:8] != [
                "colab-pool", "run", "--account", "auto", "--gpu", GPU,
                "--session", "polyexport-" + run[:8],
            ]
            or any(cmd.count(k) != 1 for k in ("--account", "--gpu", "--session", "--timeout"))
            or cmd[cmd.index("--timeout") + 1] != str(BUDGET)
        ):
            raise ValueError("Unrecognized device, session or deadline")
        source = sha(target_dir / "source.json")
        if verify_inputs(work.resolve(), source) != meta:
            raise ValueError("Unexpected staging request")
        actual = [cmd[i + 1] for i, v in enumerate(cmd) if v == "--upload"]
        names = sorted({Path(k).parts[0] for k in sources} | {"source.json"})
        if (
            actual != [f"{work / k}:/content/{k}" for k in names]
            or cmd[-6:] != ["--job", run, "--study", STUDY, "--source", source]
            or cmd[cmd.index("--download") + 1] != f"/content/results:{target_dir}"
        ):
            raise ValueError("Unexpected transfer")
        if {str(p.relative_to(work)) for p in work.rglob("*") if p.is_file()} != set(
            sources
        ) | {"source.json", "colab_entry.py"}:
            raise ValueError("Non-registered local payload")
        print(
            "preview" if preview else "launch",
            split,
            run,
            source,
            len(meta["packets"]),
            flush=True,
        )
        if not preview:
            if meta["packets"]:
                i = cmd.index("--download")
                paths = [
                    "complete.json",
                    *sorted(
                        {
                            target(j, r["lo"]).parent.name
                            for j, r in enumerate(meta["packets"])
                        }
                    ),
                ]
                cmd[i : i + 2] = [
                    word
                    for k in paths
                    for word in ("--download", f"/content/results/{k}:{target_dir / k}")
                ]
            dispatch(cmd, run, split, source)


def worker(run, study, source, root, out):
    if study != STUDY:
        raise ValueError("Wrong notebook")
    folder(run)
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        TOKENIZERS_PARALLELISM="false",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    start = time.perf_counter()
    meta = verify_inputs(root, source)
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Nonempty cloud output")
    import torch
    import transformers

    from scripts import v6_polyglot_accelerated as fast
    from scripts import v6_polyglot_export as export
    from scripts import v6_polyglot_gpu as gpu
    from scripts import v6_polyglot_inputs as inputs
    from scripts import v6_polyglot_parity as prior

    prior.native_cpu()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.cuda.get_device_name()
    capability = torch.cuda.get_device_capability()
    if (
        not matches(device)
        or capability != CAPABILITY
        or transformers.__version__ != VERSION
        or torch.is_autocast_enabled("cuda")
    ):
        raise ValueError(f"Unexpected device or packages {device} {capability}")
    print("calibrate", run, device, flush=True)
    smoke = fast.self_test("cuda")
    geometry = meta["geometry"]
    backbone = geometry["backbone"]
    frontend = inputs.frontend(root / inputs.MEL, backbone["files"][inputs.MEL])
    teacher = gpu.pretrained(backbone)
    values = torch.load(root / "adapter.pt", map_location="cpu", weights_only=True)
    config = json.loads((root / "config.json").read_bytes())
    comparison, engine = export.compare_devices(
        teacher, values, config, frontend, geometry, meta["settings"]
    )
    torch.cuda.synchronize()
    calibrated = time.perf_counter() - start
    print("validated", round(calibrated, 2), comparison["gpu"], flush=True)
    del teacher, values
    reports = extract(engine, meta["packets"], root, out)
    torch.cuda.synchronize()
    if verify_inputs(root, source) != meta:
        raise ValueError("Changed upload")
    record = {
        "job": run,
        "source": source,
        "split": meta["split"],
        "study": STUDY,
        "calibration": comparison,
        "smoke": smoke,
        "blocks": reports,
        "first_block_repeated": bool(reports),
        **hardware(),
        "device": device,
        "compute_capability": list(capability),
        "seconds": time.perf_counter() - start,
        "calibration_s": calibrated,
        "peak_bytes": torch.cuda.max_memory_allocated(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
    }
    audit(meta, record)
    with (out / "complete.json").open("xb") as f:
        f.write(dump(record))
    print("complete", run, len(reports), round(record["seconds"], 2), flush=True)


def audit(meta, record):
    proof = record["calibration"]
    cpu = proof["cpu"]
    smoke = record["smoke"]
    if (
        record["study"] != STUDY
        or record["split"] != meta["split"]
        or not pinned(meta)
        or not pinned(record)
        or record["transformers"] != VERSION
        or cpu["transformers"] != VERSION
        or record["torch"] != cpu["torch"]
        or not 0 < record["calibration_s"] <= record["seconds"] <= BUDGET
        or not 0 < record["peak_bytes"] < 40 * 2**30
        or record["first_block_repeated"] is not bool(meta["packets"])
        or cpu["dispatch"] != "float64_with_float32_taps"
        or cpu["mkldnn"] is not False
        or cpu["cpu_threads"] != 1
        or cpu["ticks"] != 16
        or cpu["signals"] != 2
        or set(cpu["panels"]) != set(SEEDS)
        or proof["ticks"] != TICKS
        or any(proof[k] is not True for k in ("replay", "future", "reload"))
        or set(proof["gpu"]) != set(SEEDS)
        or set(proof["digests"]) != set(SEEDS)
        or any(not re.fullmatch("[a-f0-9]{64}", x) for x in proof["digests"].values())
        or smoke["device"] != "cuda:0"
        or smoke["future"] != 0
        or smoke["reset"] != 0
    ):
        raise ValueError("Incomplete device validation")
    limits = {"internal": 1.0e-7, "interface": 0.003, "pooled": 0.003}
    for series in (smoke["taps"], *proof["gpu"].values()):
        keys = (
            {f"{name}{k}" for name in ("raw", "poly") for k in (1, 2, 3)}
            if series is smoke["taps"]
            else set(KEYS)
        )
        if set(series) != keys or any(
            set(row) != set(limits)
            or any(
                type(row[k]) not in (float, int) or not 0 <= row[k] <= v
                for k, v in limits.items()
            )
            for row in series.values()
        ):
            raise ValueError("Missing or drifting CPU/CUDA checks")
    for panel in cpu["panels"].values():

        def taps(xs, limit):
            if (
                type(xs) is not list
                or len(xs) != 3
                or any(type(x) not in (float, int) or not 0 <= x <= limit for x in xs)
            ):
                raise ValueError("CPU comparison failed")

        frontend = panel["frontend"]
        if set(frontend) != {"future", "reset", "reference", "online"} or any(
            type(x) not in (float, int)
            or not 0 <= x <= (0 if k in ("future", "reset") else 1e-4)
            for k, x in frontend.items()
        ):
            raise ValueError("Frontend verification failed")
        for k in ("teacher", "teacher_padding"):
            taps(panel[k], 1.0e-7)
        exact = {"future", "reset", "reload"}
        for arm in ("raw", "adapted"):
            for metric in ("internal", "interface"):
                values = panel[arm][metric]
                if set(values) != exact | {
                    "prefix",
                    "merged",
                    "padding",
                    "online",
                    "split",
                }:
                    raise ValueError("Missing CPU comparison")
                for k, x in values.items():
                    taps(x, 0 if k in exact else limits[metric])
    dump(record)


def verified(run):
    folder_path = folder(run)
    name = regular(folder_path / "source.json")
    report = regular(folder_path / "complete.json")
    source = json.loads(name.read_bytes())
    split = source["split"]
    if regular(attempt(split)).read_bytes() != reservation(run, split, sha(name)):
        raise ValueError("Mismatched P64 attempt reservation")
    _, expected = inputs(split)
    if source != expected:
        raise ValueError("Unexpected export inputs")
    record = json.loads(report.read_bytes())
    if record["job"] != run or record["source"] != sha(name):
        raise ValueError("Unexpected result binding")
    audit(source, record)
    paths = blocks(source["packets"], record["blocks"], folder_path)
    files = {name, report} | {path for _, _, path, _ in paths}
    tree = set(folder_path.rglob("*"))
    if tree != files | {p.parent for p in files if p.parent != folder_path} or any(
        p.is_symlink() for p in tree
    ):
        raise ValueError("Unexpected files in export")
    if split != CALIBRATION:
        registered = json.loads(receipt(CALIBRATION).read_bytes())
        if any(
            registered["record"][key] != record[key]
            for key in (*hardware(), "torch", "transformers")
        ):
            raise ValueError("Changed calibration environment")
        if (
            registered["record"]["calibration"]["digests"]
            != record["calibration"]["digests"]
        ):
            raise ValueError("Calibrated states changed")
    return {
        "job": run,
        "protocol": PROTOCOL,
        "hardware": DEVICE_PIN,
        "split": split,
        "complete_sha": sha(report),
        "rows": sum(hi - lo for lo, hi, _, _ in paths),
        "ticks": sum(r["ticks"] for r in source["packets"]),
        "lineage": source["lineage"],
        "record": record,
    }, paths


def freeze(run):
    from scripts.v6_rav_ratings_data import write_once

    proof, _ = verified(run)
    output = receipt(proof["split"])
    if output.exists():
        raise FileExistsError("An export has already been frozen")
    write_once(output, proof)
    print("sealed", proof["split"], proof["rows"], proof["ticks"], sha(output))


def frozen(split):
    from scripts.v6_prosem import committed

    name = receipt(split)
    digest = committed(regular(name))
    saved = json.loads(name.read_bytes())
    proof, paths = verified(saved["job"])
    if saved != proof or proof["split"] != split or digest != sha(name):
        raise ValueError("Export changed after freeze")
    return {"receipt": digest, "blocks": paths}


def main():
    cli = argparse.ArgumentParser()
    if not __package__:
        for name in ("job", "study", "source"):
            cli.add_argument("--" + name, required=True)
        args = cli.parse_args()
        worker(
            args.job,
            args.study,
            args.source,
            Path("/content"),
            Path("/content/results"),
        )
        return
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preview", choices=SPLITS)
    mode.add_argument("--launch", choices=SPLITS)
    mode.add_argument("--freeze")
    mode.add_argument("--verify", choices=SPLITS)
    args = cli.parse_args()
    if args.freeze:
        freeze(args.freeze)
    elif args.verify:
        data = frozen(args.verify)
        print("verified", args.verify, len(data["blocks"]), data["receipt"])
    else:
        launch(args.preview or args.launch, args.preview is not None)


if __name__ == "__main__":
    main()
