from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from scripts import v6_crosswave_export as export
from scripts import v6_crosswave_pool as pool

ROOT = Path("out/encoder_v6/crosswave")
OUTPUT = ROOT / "numeric"
HERE = Path("scripts/run_v6_crosswave_export.py")
PLAN = Path("experiments/encoder_v6/crosswave_numeric_plan.json")
PROTOCOL = "12242cf034dff3838975b538c186d1dd33018564183ef20c86aacbe91ffbaaa2"
STUDY = "crosswave_numeric"
CALIBRATION = "calibration"
DEV = "development"
GROUPS = {CALIBRATION: (), DEV: (7106, 5568), "cremad": (1476,), "ravdess": (300,), "italian": (1334,)}
SPLITS = tuple(GROUPS)
LIMITS = dict(zip(SPLITS, (3600, 28800, 7200, 5400, 7200), strict=True))
VERSION = "5.27.1"
KEYS = pool.KEYS
PARTS = tuple(f"adapter_{i:03}.part" for i in range(4))
PART_BYTES = 16 * 2**20
ADAPTER_BYTES = 13385984 * 4
MAX_TRANSFER = 44_000_000
REPO = "facebook/wav2vec2-xls-r-1b"
REVISION = "35eaea9a0ed0f97592277d79208e40ab8917d1e3"
CONFIG = "36668778db09d5c64090b62d6afb66ba63057304fe456a45388066ff7dabb997"
PINS = {
    "scripts/v6_crosswave_export.py": "e3c11c60f998fc0ec57db6f913bf283e1945ed6000d25c43be0aea1ea121aa6b",
    "scripts/v6_crosswave_precision.py": "8bb9f02dbe332480aafc976314615be11d11a0b4a3baae4490b2ed83f328c095",
    "scripts/v6_crosswave_pool.py": "eec1f48ad520e546da5947e49e2082ddf1cf7dfed28aa773ea39c2032c352e04",
    **{f"adaptive_s2s/{name}": sha for name, sha in export.PINS.items()},
}
LOCAL = {
    "scripts/run_v6_crosswave.py": "e489c892c17312c6821c67a552768ed1ad4a6657f389bca298d2122c740c1ad0",
    "scripts/v6_crosswave_gpu.py": "dd825b8bfb65e7289742f22ffc8310d575a61d69b6de60ed81ed7485ce6ff2fa",
    "scripts/v6_crosswave_assignment.py": "75565257133e250512d7f9f2d33a67f47a2b09d7d83d182fc78c4fa07d6e7b31",
    "scripts/v6_crosswave_apple.py": "9cbe580a98af4eb3b5d4858d1dffbc235097d7bbfed62ec560580e53aa2bb555",
    "scripts/v6_crosswave_portable.py": "96ee90e0e8d3f90b04383221a3ca7ab751d366bd5f6a355011b788f96d15f320",
    "scripts/v6_frozen_job.py": "a9b8fa53a9095b2df73262dbba3b1ad4aaa6ea684f58f8dda45454f15936d400",
    "scripts/run_v6_colab.py": "5e56b046ba5f7c3f020c73fa71edf85cfbd6458332ca25ed78fcc2d275307b52",
}
SOURCE_KEYS = ("training", "adapted", "proof", "apple")


def regular(path):
    if path.resolve() != path.absolute() or not path.is_file():
        raise ValueError(f"Expected a local file at {path}")
    return path


def sha(path):
    with regular(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def committed(path):
    from scripts.v6_prosem import committed as pin

    return pin(regular(path))


def read(path):
    def distinct(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate P66 receipt key")
        return result

    result = json.loads(regular(path).read_bytes(), object_pairs_hook=distinct)
    json.dumps(result, allow_nan=False)
    return result


def write(path, obj):
    data = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))
    with path.open("x") as file:
        file.write(data + "\n")


def receipt(split):
    if split not in SPLITS:
        raise ValueError("Unknown P66 export panel")
    return PLAN.with_name(f"crosswave_export_{split}.json")


def folder(run):
    if type(run) is not str or not re.fullmatch("[0-9a-f]{32}", run):
        raise ValueError("Invalid P66 job")
    return OUTPUT / run


def attempt(split):
    receipt(split)
    return OUTPUT / f"attempt_{split}.json"


def layout(split):
    offset = 0
    for size in GROUPS[split]:
        for start in range(0, size, 64):
            yield offset + start, offset + min(start + 64, size)
        offset += size


def target(i, lo):
    return Path(f"features_{i // 8:03d}") / f"{lo:05d}.npz"


def archive(path, names, limit):
    import numpy as np

    if not 22 <= regular(path).stat().st_size <= limit:
        raise ValueError("Unexpected crosswave archive size")
    with path.open("rb") as stream:
        stream.seek(-22, 2)
        end = stream.read(22)
    with ZipFile(path) as file:
        members = file.infolist()
        if (
            not end.startswith(b"PK\x05\x06") or file.comment
            or file.namelist() != [k + ".npy" for k in names]
            or members[0].header_offset != 0
            or any(m.comment or m.compress_type != ZIP_STORED for m in members)
            or sum(m.file_size for m in members) > limit
        ):
            raise ValueError("Unexpected P66 members, compression or metadata")
        values = {}
        for key, member in zip(names, members, strict=True):
            with file.open(member) as data:
                if np.lib.format.read_magic(data) != (1, 0):
                    raise ValueError("Unknown P66 array format")
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(data)
                required = np.float16 if key == "frames" else np.int64 if key == "lengths" else np.float32
                if (
                    fortran or dtype != required or any(n < 1 for n in shape)
                    or member.file_size != data.tell() + math.prod(shape) * dtype.itemsize
                ):
                    raise ValueError("Noncanonical P66 array")
                values[key] = np.frombuffer(data.read(), dtype=dtype).reshape(shape)
    return values


def load_packet(path, row):
    if sha(path) != row["sha"]:
        raise ValueError("Changed portable XLS-R block")
    data = archive(path, ("frames", "lengths"), MAX_TRANSFER)
    lengths = pool.check_packet(data)
    if len(lengths) != row["hi"] - row["lo"] or int(lengths.sum()) != 4 * row["ticks"]:
        raise ValueError("Changed input block coverage")
    return data


def stream(rows):
    end = 0
    for i, row in enumerate(rows):
        pool._structure(row, ("path", "lo", "hi", "ticks", "sha"))
        lo, hi, ticks = row["lo"], row["hi"], row["ticks"]
        if (
            any(type(v) is not int for v in (lo, hi, ticks))
            or lo != end or not lo < hi <= lo + 64 or not hi - lo <= ticks <= 256 * (hi - lo)
            or not pool.identifier(row["sha"])
            or not re.fullmatch(rf"frames_[0-9]{{3}}/{lo:05d}\.npz", row["path"])
        ):
            raise ValueError("Invalid P66 block order, bounds or file")
        yield i, lo, hi, row
        end = hi


def packets(segments):
    files, rows = {}, []
    group = size = 0
    for path, part in segments:
        row = {k: part[k] for k in ("lo", "hi", "ticks", "sha")}
        load_packet(path, row)
        length = path.stat().st_size
        if size and size + length > 40_000_000:
            group += 1
            size = 0
        key = f"frames_{group:03d}/{row['lo']:05d}.npz"
        files[key] = path
        rows.append(row | {"path": key})
        size += length
    if not rows or len(files) != len(list(stream(rows))):
        raise ValueError("Incomplete portable inputs")
    return files, rows


def extract(engine, rows, root, out):
    import numpy as np

    records = []
    start = time.monotonic()
    for i, lo, hi, row in stream(rows):
        packet = load_packet(root / row["path"], row)
        values, proof = engine.encode(packet)
        pool.verify(proof, hi - lo, row["ticks"] * 4, values, packet)
        path = out / target(i, lo)
        path.parent.mkdir(exist_ok=True)
        with path.open("xb") as file:
            np.savez(file, **{k: values[k] for k in KEYS})
        records.append({"lo": lo, "hi": hi, "sha": sha(path), "evidence": proof})
        if not i % 10 or i == len(rows) - 1:
            print("export", i + 1, len(rows), hi, round(time.monotonic() - start, 2), flush=True)
    return records


def block_proof(row, record):
    pool._structure(record, ("lo", "hi", "sha", "evidence"))
    if (
        any(type(record[k]) is not int or record[k] != row[k] for k in ("lo", "hi"))
        or not pool.identifier(record["sha"])
    ):
        raise ValueError("Wrong output block or digest")
    return record["evidence"]


def blocks(rows, records, files, out):
    if len(records) != len(rows):
        raise ValueError("Missing or excess P66 output blocks")
    result = []
    for i, lo, hi, row in stream(rows):
        proof = block_proof(row, records[i])
        path = out / target(i, lo)
        digest = sha(path)
        if records[i]["sha"] != digest:
            raise ValueError("Changed P66 pooled archive")
        values = archive(path, KEYS, (hi - lo) * 7 * 2560 * 4 + 4096)
        packet = load_packet(files[row["path"]], row)
        pool.verify(proof, hi - lo, row["ticks"] * 4, values, packet)
        result.append((lo, hi, path, digest))
    return result


def lineage_keys(split):
    keys = set(SOURCE_KEYS)
    if split != CALIBRATION:
        keys.update(("portable", "calibration"))
    if split not in (CALIBRATION, DEV):
        keys.add("fit")
        keys.update(SPLITS[1:SPLITS.index(split)])
    return keys


def header(split, files, adapter, lineage, rows, reference=None):
    meta = {
        "study": STUDY, "split": split, "protocol": PROTOCOL, "trainer": files[HERE.name],
        "gpu": "T4", "adapter": adapter, "lineage": lineage, "packets": rows,
        "files": files, "reference": reference,
    }
    structure(meta)
    return meta


def structure(meta):
    pool._structure(meta, (
        "study", "split", "protocol", "trainer", "gpu", "adapter", "lineage", "packets",
        "files", "reference",
    ))
    split = meta["split"]
    receipt(split)
    rows, files, history = meta["packets"], meta["files"], meta["lineage"]
    pool._structure(history, lineage_keys(split))
    if (
        meta["study"] != STUDY or meta["protocol"] != PROTOCOL or meta["gpu"] != "T4"
        or type(rows) is not list or len(rows) != len(list(layout(split)))
        or (meta["reference"] is None) != (split == CALIBRATION)
        or not all(pool.identifier(x) for x in (*history.values(), meta["adapter"]))
    ):
        raise ValueError("Changed export identity, parameters or calibration")
    if [(a, b) for _, a, b, _ in stream(rows)] != list(layout(split)):
        raise ValueError("Different portable block boundaries")
    if split == DEV and sum(row["ticks"] for row in rows) != 468136:
        raise ValueError("Changed development tick count")
    pool._structure(files, {*PINS, *PARTS, HERE.name, *(row["path"] for row in rows)})
    if (
        files[HERE.name] != meta["trainer"]
        or any(files[name] != digest for name, digest in PINS.items())
        or any(files[r["path"]] != r["sha"] for r in rows)
        or not all(map(pool.identifier, files.values()))
    ):
        raise ValueError("Unexpected P66 source or anonymous assets")
    if split != CALIBRATION:
        export.verify(meta["reference"], meta["adapter"])


def registered_protocol():
    if committed(PLAN) != PROTOCOL or export.NUMERIC_SHA != PROTOCOL:
        raise ValueError("Changed P66 precision registration")
    numeric = read(PLAN)
    original = PLAN.with_name("crosswave_export_plan.json")
    stop = PLAN.with_name("crosswave_export_stop.json")
    if (
        committed(original) != export.PLAN_SHA
        or export.PLAN_SHA != numeric["history"]["original_export"]
        or committed(stop) != numeric["history"]["frozen_FP32_stop"]
        or committed(PLAN.with_name("crosswave_plan.json")) != numeric["history"]["base_evaluation"]
        or list(LIMITS.values()) != numeric["flight"]["deadlines_seconds"]
        or str(OUTPUT) != numeric["flight"]["root"]
        or numeric["retain"]["taps"] != list(KEYS)
    ):
        raise ValueError("Changed P65 lineage or P66 hardware budget")
    halted=read(stop)
    previous=ROOT / "exports"
    directory=previous / halted["assignment"]
    proofs = {
        previous/"attempt_calibration.json":halted["attempt"],
        directory/"source.json":halted["source"],
        directory/"abort.json":halted["abort"],
        ROOT.parent/"cal65A.log":halted["log"],
        ROOT.parent/"diag65E.log":halted["diagnostic"]["log"],
    }
    if any(sha(path)!=digest for path,digest in proofs.items()):
        raise ValueError("The failed P65 export was changed")
    return numeric["history"]


def controls():
    from scripts import run_v6_crosswave as train
    from scripts import v6_crosswave_apple as apple

    registration = registered_protocol()
    if (
        committed(train.FIT) != registration["adapters"]
        or committed(PLAN.with_name("crosswave_adapted_proof.json")) != registration["adapter_proof"]
        or any(committed(Path(k)) != v for k, v in LOCAL.items())
        or train.gpu.PARTS != PARTS or train.gpu.PART_BYTES != PART_BYTES
        or train.gpu.BASE_SHA != export.BASE_SHA
        or train.gpu.CONFIG_SHA != CONFIG or train.gpu.REVISION != REVISION or train.gpu.REPO != REPO
        or committed(apple.REPORT) != registration["M5"]
    ):
        raise ValueError("Changed training, transfer or calibration protocol")
    apple.design()
    train.design()
    adapter = regular(train.frozen())
    proof = read(train.FIT)["training"]
    if adapter != ROOT / proof["job"] / "adapter.pt" or sha(adapter) != proof["adapter"]:
        raise ValueError("Adapter differs from post-training parity")
    sources = {k: Path("src", k) if k.startswith("adaptive_s2s/") else Path(k) for k in PINS}
    sources[HERE.name] = HERE
    sources.update({p.name: p for p in train.parts(adapter.parent, proof["parts"])})
    history = {
        "training": committed(train.FIT), "adapted": committed(train.ADAPTED),
        "proof": committed(PLAN.with_name("crosswave_adapted_proof.json")),
        "apple": committed(apple.REPORT),
    }
    return sources, proof["adapter"], history


def inputs(split):
    receipt(split)
    sources, adapter, history = controls()
    rows, reference = [], None
    if split != CALIBRATION:
        from scripts import v6_crosswave_portable as portable

        history["calibration"] = committed(receipt(CALIBRATION))
        prior = read(receipt(CALIBRATION))
        reference = prior["record"]["calibration"]
        if (
            prior["split"] != CALIBRATION or prior["protocol"] != PROTOCOL
            or any(prior["lineage"][k] != history[k] for k in SOURCE_KEYS)
        ):
            raise ValueError("Changed calibration lineage")
        if split != DEV:
            history["fit"] = committed(portable.FIT)
            for name in SPLITS[1:SPLITS.index(split)]:
                history[name] = committed(receipt(name))
                earlier = read(receipt(name))
                if (
                    earlier["split"] != name or earlier["protocol"] != PROTOCOL
                    or earlier["lineage"]["calibration"] != history["calibration"]
                    or name != DEV and earlier["lineage"]["fit"] != history["fit"]
                ):
                    raise ValueError("Out-of-order P66 export")
        segments = portable.segments(split)
        history["portable"] = committed(portable.receipt(split))
        files, rows = packets(segments)
        sources.update(files)
    hashes = {
        key: committed(path) if key.endswith(".py") else sha(path)
        for key, path in sources.items()
    }
    return sources, header(split, hashes, adapter, history, rows, reference)


def verify_inputs(root, source):
    path = root / "source.json"
    if sha(path) != source:
        raise ValueError("Changed export request")
    meta = read(path)
    structure(meta)
    sizes = {}
    for name, digest in meta["files"].items():
        path = root / name
        if sha(path) != digest:
            raise ValueError(f"Changed staged P66 file {name}")
        part = Path(name).parts[0]
        sizes[part] = sizes.get(part, 0) + path.stat().st_size
    if max(sizes.values()) > MAX_TRANSFER:
        raise ValueError("Oversize P66 transfer group")
    return meta


def reassemble(root, dest, expected):
    digest = hashlib.sha256()
    with dest.open("xb") as target_file:
        for name in PARTS:
            path = regular(root / name)
            size = path.stat().st_size
            if not 0 < size <= PART_BYTES or name != PARTS[-1] and size != PART_BYTES:
                raise ValueError("Wrong adapter part size")
            with path.open("rb") as part:
                while chunk := part.read(2**20):
                    digest.update(chunk)
                    target_file.write(chunk)
    if (
        not ADAPTER_BYTES <= dest.stat().st_size <= ADAPTER_BYTES + 2**20
        or digest.hexdigest() != expected or sha(dest) != expected
    ):
        raise ValueError("Wrong reassembled adapter digest or size")


def calibrated(meta, calibration):
    export.verify(calibration, meta["adapter"], prior=meta["reference"])


def audit(meta, record, run, source):
    structure(meta)
    folder(run)
    fixed = {
        "study": STUDY, "job": run, "source": source, "split": meta["split"],
        "transformers": VERSION,
    }
    pool._structure(record, {
        *fixed, "calibration", "seconds", "calibration_s", "capacity", "peak_bytes", "blocks",
    })
    if (
        any(record[k] != v for k, v in fixed.items()) or not pool.identifier(source)
        or any(type(record[k]) not in (float, int) for k in ("seconds", "calibration_s"))
        or not 0 < record["calibration_s"] <= record["seconds"] <= LIMITS[meta["split"]]
        or any(type(record[k]) is not int for k in ("peak_bytes", "capacity"))
        or not 14 * 2**30 <= record["capacity"] <= 17 * 2**30
        or not 2 * 361508864 * 4 <= record["peak_bytes"] <= record["capacity"]
        or type(record["blocks"]) is not list or len(record["blocks"]) != len(meta["packets"])
    ):
        raise ValueError("Invalid P66 runtime, coverage or timings")
    calibrated(meta, record["calibration"])
    for row, info in zip(meta["packets"], record["blocks"], strict=True):
        pool.verify(block_proof(row, info), row["hi"] - row["lo"], 4 * row["ticks"])


def checkpoint(directory):
    from huggingface_hub import hf_hub_download

    from adaptive_s2s import crosswave_weights as weights

    expected = {"config.json": (1570, CONFIG), "pytorch_model.bin": (3862391172, export.BASE_SHA)}
    if weights.REVISION != REVISION or weights.FILES != expected:
        raise ValueError("Changed XLS-R backbone")
    directory.mkdir()
    for filename, checks in expected.items():
        downloaded = hf_hub_download(
            repo_id=REPO, filename=filename, revision=REVISION, token=False, local_dir=str(directory)
        )
        path = regular(directory / filename)
        if Path(downloaded).resolve() != path.resolve():
            raise ValueError("Different XLS-R file location")
        weights.verify_file(path, *checks)
        if filename == weights.CONFIG:
            weights.validate_config(read(path))


def worker(run, study, source, root, out):
    start = time.monotonic()
    folder(run)
    if study != STUDY:
        raise ValueError("Wrong export study")
    export._environment()
    meta = verify_inputs(root, source)
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Nonempty P66 results directory")
    import torch
    import transformers

    if transformers.__version__ != VERSION:
        raise ValueError("Unexpected Transformers build")
    export._configure()
    device = export._runtime()
    from scripts.v6_crosswave_precision import self_test

    print("packed", self_test(torch.device("cuda:0")), flush=True)
    if meta["reference"] is not None and device != meta["reference"]["runtime"]:
        raise ValueError("Runtime differs from calibration")
    print("calibrate", run, device, flush=True)
    with tempfile.TemporaryDirectory(prefix="xlsr-") as tmp:
        base = Path(tmp) / "base"
        path = Path(tmp) / "adapter.pt"
        reassemble(root, path, meta["adapter"])
        checkpoint(base)
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        calibration, engine = export.prepare(base, path, meta["adapter"])
        calibrated(meta, calibration)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        print("calibrated", run, round(elapsed, 2), flush=True)
        records = extract(engine, meta["packets"], root, out)
        torch.cuda.synchronize()
        export._guard()
        if export._runtime() != device or verify_inputs(root, source) != meta:
            raise ValueError("Changed export runtime or inputs")
    record = {
        "job": run, "study": study, "split": meta["split"], "source": source,
        "calibration": calibration, "blocks": records, "seconds": time.monotonic() - start,
        "calibration_s": elapsed, "peak_bytes": torch.cuda.max_memory_allocated(),
        "capacity": torch.cuda.get_device_properties(0).total_memory,
        "transformers": transformers.__version__,
    }
    audit(meta, record, run, source)
    write(out / "complete.json", record)
    print("complete", run, len(records), round(record["seconds"], 2), flush=True)


def isolated(run, study, source):
    folder(run)
    root = Path("/content")
    if study != STUDY or not pool.identifier(source):
        raise ValueError("Unexpected P66 launch")
    env = (
        os.environ
        | export.ENV
        | {
            "PYTHONPATH": str(root),
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "OPENBLAS_NUM_THREADS": "1",
        }
    )
    process = subprocess.run(
        [
            sys.executable,
            "-B",
            "-u",
            str(root / HERE.name),
            "--worker",
            "--job",
            run,
            "--study",
            study,
            "--source",
            source,
        ],
        env=env,
        stdin=subprocess.DEVNULL,
        cwd=root,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    lines = process.stdout.splitlines()
    safe = re.sub(
        r"(?i)https?://\S+|hf_[a-zA-Z0-9]{12,}|Bearer \S+",
        "[redacted]",
        "\n".join(lines[-60:]),
    )
    print(safe[-4400:], flush=True)
    process.check_returncode()


def transfer(work, cmd, meta):
    groups = {"code": [*PINS, HERE.name, "source.json"]}
    for row in meta["packets"]:
        name = row["path"]
        groups.setdefault(Path(name).parts[0], []).append(name)
    archives = {}
    for group, names in groups.items():
        path = work / f"{group}.zip"
        with ZipFile(path, "x", compression=ZIP_STORED) as bundle:
            for key in sorted(names):
                bundle.write(work / key, arcname=key)
        if path.stat().st_size > MAX_TRANSFER:
            raise ValueError("Oversized P66 upload")
        archives[path.name] = sha(path)
    entry = work / "colab_entry.py"
    unpack = (
        "import hashlib,zipfile\n"
        "from pathlib import Path\n"
        f"for name, expected in {archives!r}.items():\n"
        "    path = Path(name)\n"
        "    with path.open('rb') as stream:\n"
        "        if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:\n"
        "            raise ValueError('Changed P66 upload')\n"
        "    with zipfile.ZipFile(path) as bundle:\n"
        "        bundle.extractall('.')\n"
    )
    entry.write_text(unpack + entry.read_text())
    cmd[cmd.index("--upload") : cmd.index("--download")] = [
        token
        for name in (*PARTS, *archives)
        for token in ("--upload", f"{work / name}:/content/{name}")
    ]


def command(work, destination, run, sources, meta):
    from scripts.v6_frozen_job import stage

    split = meta["split"]
    cmd = stage(
        work, destination, "crossexport", run, HERE, sources, meta, VERSION, LIMITS[split]
    )
    pin = sha(destination / "source.json")
    names = sorted({Path(k).parts[0] for k in sources} | {"source.json"})
    uploads = [v for k in names for v in ("--upload", f"{work / k}:/content/{k}")]
    expected = [
        "colab-pool", "run", "--account", "auto", "--gpu", "T4", "--session",
        "crossexport-" + run[:8], "--pip", "transformers==" + VERSION, *uploads,
        "--download", f"/content/results:{destination}", "--download-on-fail",
        "--timeout", str(LIMITS[split]), str(work / "colab_entry.py"), "--",
        "--job", run, "--study", STUDY, "--source", pin,
    ]
    files = {str(p.relative_to(work)) for p in work.rglob("*") if p.is_file()}
    if (
        cmd != expected or verify_inputs(work, pin) != meta
        or files != {*sources, "source.json", "colab_entry.py"}
        or any(p.is_symlink() for p in work.rglob("*"))
    ):
        raise ValueError("Unregistered P66 transfer or device selection")
    transfer(work, cmd, meta)
    paths = ["complete.json", *sorted({
        target(i, row["lo"]).parent.name for i, row in enumerate(meta["packets"])
    })]
    pos = cmd.index("--download")
    cmd[pos : pos + 2] = [
        word for name in paths for word in ("--download", f"/content/results/{name}:{destination / name}")
    ]
    return cmd, pin


def reservation(run, split, source):
    folder(run)
    receipt(split)
    return {"job": run, "split": split, "source": source, "protocol": PROTOCOL}


def dispatch(cmd, run, split, source):
    from scripts import v6_crosswave_assignment as remote

    root = folder(run)
    marker = attempt(split)
    reserved = reservation(run, split, source)
    write(marker, reserved)
    try:
        remote.execute(cmd)
        audit(read(root / "source.json"), read(root / "complete.json"), run, source)
    except remote.NoCapacity as exc:
        untouched = (
            {p.name for p in root.iterdir()} == {"source.json"}
            and pool.identifier(str(exc)) and read(marker) == reserved
            and sha(root / "source.json") == source
        )
        write(root / "abort.json", {"error": "NoCapacity", "assignment": str(exc)})
        if untouched:
            marker.rename(root / "unassigned.json")
        raise
    except BaseException as exc:
        write(root / "abort.json", {"error": type(exc).__name__})
        raise


def may_start(split):
    if (
        receipt(split).exists() or attempt(split).exists()
        or PLAN.with_name("crosswave_predictions.json").exists()
        or split in (CALIBRATION, DEV) and PLAN.with_name("crosswave_fit.json").exists()
    ):
        raise FileExistsError("Previous P66 attempt, export, fit or predictions")


def launch(split, preview):
    if not preview:
        may_start(split)
    run = uuid.uuid4().hex
    sources, meta = inputs(split)
    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp).resolve()
        work = staging / "files"
        work.mkdir()
        destination = staging / "preview" if preview else folder(run)
        cmd, pin = command(work, destination, run, sources, meta)
        print(
            "preview" if preview else "launch", split, run, pin, len(meta["packets"]),
            cmd.count("--upload"), cmd.count("--download"), flush=True,
        )
        if not preview:
            may_start(split)
            dispatch(cmd, run, split, pin)


def verified(run, expected_split):
    root = folder(run)
    source = regular(root / "source.json")
    complete = regular(root / "complete.json")
    meta = read(source)
    split = meta["split"]
    if split != expected_split:
        raise ValueError("Export job does not match the requested split")
    pin = sha(source)
    if read(attempt(split)) != reservation(run, split, pin):
        raise ValueError("Unregistered XLS-R export attempt")
    sources, expected = inputs(split)
    if meta != expected:
        raise ValueError("Export source changed after submission")
    record = read(complete)
    audit(expected, record, run, pin)
    paths = blocks(expected["packets"], record["blocks"], sources, root)
    files = {source, complete, *(path for _, _, path, _ in paths)}
    tree = set(root.rglob("*"))
    if (
        tree != files | {p.parent for p in files if p.parent != root}
        or any(p.is_symlink() for p in tree)
    ):
        raise ValueError("Unexpected P66 output tree")
    return {
        "job": run, "split": split, "protocol": PROTOCOL, "complete_sha": sha(complete),
        "rows": sum(hi - lo for lo, hi, _, _ in paths),
        "ticks": sum(r["ticks"] for r in expected["packets"]),
        "lineage": expected["lineage"], "record": record,
    }, paths


def freeze(run):
    split = read(folder(run) / "source.json")["split"]
    path = receipt(split)
    if path.exists() or PLAN.with_name("crosswave_predictions.json").exists():
        raise FileExistsError("P66 export already frozen or scored")
    proof, _ = verified(run, split)
    write(path, proof)
    print("sealed", split, proof["rows"], proof["ticks"], sha(path))


def frozen(split):
    path = receipt(split)
    digest = committed(path)
    saved = read(path)
    proof, paths = verified(saved["job"], split)
    if proof != saved or sha(path) != digest:
        raise ValueError("P66 export changed after freeze")
    return {"receipt": digest, "blocks": paths}


def verify_calibration():
    return frozen(CALIBRATION)


def main():
    cli = argparse.ArgumentParser()
    if not __package__:
        for key in ("job", "study", "source"):
            cli.add_argument("--" + key, required=True)
        cli.add_argument("--worker", action="store_true")
        args = cli.parse_args()
        if args.worker:
            root = Path("/content")
            worker(args.job, args.study, args.source, root, root / "results")
        else:
            isolated(args.job, args.study, args.source)
        return
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preview", choices=SPLITS)
    mode.add_argument("--launch", choices=SPLITS)
    mode.add_argument("--freeze", metavar="JOB")
    mode.add_argument("--verify", choices=SPLITS)
    args = cli.parse_args()
    if args.freeze is not None:
        freeze(args.freeze)
    elif args.verify:
        data = frozen(args.verify)
        print("verified", args.verify, len(data["blocks"]), data["receipt"])
    else:
        launch(args.preview or args.launch, args.preview is not None)


if __name__ == "__main__":
    main()
