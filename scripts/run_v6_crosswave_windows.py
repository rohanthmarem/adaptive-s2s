from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

from scripts import run_v6_crosswave_export as old
from scripts import v6_crosswave_export as export
from scripts import v6_crosswave_pool as pool
from scripts.run_v6_crosswave_export import (
    CALIBRATION,
    DEV,
    VERSION,
    committed,
    read,
    sha,
    write,
)

if __package__:
    from scripts import run_v6_crosswave_aligned as a
else:
    import run_v6_crosswave_aligned as a

KEYS = old.KEYS
EDGES = {
    DEV: [0, 56, 112, 156, 199],
    "cremad": [0, 24],
    "ravdess": [0, 5],
    "italian": [0, 21],
}
LIMITS = {DEV: [10800] * 4, "cremad": [8100], "ravdess": [4500], "italian": [8100]}
SPLITS = tuple(EDGES)
OUTPUT = old.ROOT / "windows"
REPORTS = old.PLAN.parent
PLAN = REPORTS / "crosswave_window_plan.json"
LOCK = REPORTS / "crosswave_window_sources.json"
BANK = Path("scripts/v6_crosswave_bank.py")
TEST = Path("tests/test_v6_crosswave_windows.py")
HERE = Path("scripts/run_v6_crosswave_windows.py")
PROTOCOL = "2c8d695b30e040e8fc207d75c7925081fe37e80ac1550a13134ffe9f479afffb"
STUDY = "crosswave_windows"


def bounds(split, part):
    if (
        split not in EDGES
        or type(part) is not int
        or not 0 <= part < len(EDGES[split]) - 1
    ):
        raise ValueError("Unknown packet window")
    return EDGES[split][part], EDGES[split][part + 1]


def receipt(split, part=None):
    bounds(split, 0 if part is None else part)
    suffix = "" if part is None else f"_{part}"
    return REPORTS / f"crosswave_windows_{split}{suffix}.json"


def attempt(split, part):
    bounds(split, part)
    return OUTPUT / f"attempt_{split}_{part}.json"


def folder(run):
    return OUTPUT / old.folder(run).name


def selected(full, part):
    start, stop = bounds(full["split"], part)
    return full["packets"][start:stop]


def window(full, part, trainer, sources, previous):
    a.structure(full)
    split = full["split"]
    rows = selected(full, part)
    if (
        type(previous) is not list
        or len(previous) != part
        or not all(pool.identifier(h) for h in [trainer, sources, *previous])
    ):
        raise ValueError("Invalid earlier receipts or code pins")
    offset = rows[0]["lo"]
    local = []
    files = {name: full["files"][name] for name in (*a.CODE, *old.PARTS, a.HERE.name)}
    files[HERE.name] = trainer
    for row in rows:
        lo = row["lo"] - offset
        key = str(Path(row["path"]).with_name(f"{lo:05d}.npz"))
        local.append(row | {"lo": lo, "hi": row["hi"] - offset, "path": key})
        files[key] = row["sha"]
    return {
        "study": STUDY,
        "split": split,
        "part": part,
        "protocol": PROTOCOL,
        "seconds": LIMITS[split][part],
        "trainer": trainer,
        "sources": sources,
        "previous": previous,
        "adapter": full["adapter"],
        "aligned": full,
        "packets": local,
        "files": files,
    }


def identical(actual, expected):
    if json.dumps(actual, sort_keys=True, allow_nan=False) != json.dumps(
        expected, sort_keys=True, allow_nan=False
    ):
        raise ValueError("Changed window metadata or evidence")


def structure(meta):
    pool._structure(
        meta,
        (
            "study",
            "split",
            "part",
            "protocol",
            "seconds",
            "trainer",
            "sources",
            "previous",
            "adapter",
            "aligned",
            "packets",
            "files",
        ),
    )
    expected = window(
        meta["aligned"],
        meta["part"],
        meta["trainer"],
        meta["sources"],
        meta["previous"],
    )
    identical(meta, expected)


def restore(meta, paths):
    rows = selected(meta["aligned"], meta["part"])
    offset = rows[0]["lo"]
    result = []
    for row, (lo, hi, path, digest) in zip(rows, paths, strict=True):
        if (lo + offset, hi + offset) != (row["lo"], row["hi"]):
            raise ValueError("Window boundaries shifted")
        result.append((lo + offset, hi + offset, path, digest))
    return result


def coverage(full, paths):
    a.structure(full)
    seen = set()
    for row, (lo, hi, path, digest) in zip(full["packets"], paths, strict=True):
        if (
            (lo, hi) != (row["lo"], row["hi"])
            or path in seen
            or not pool.identifier(digest)
        ):
            raise ValueError("Incomplete or repeated packet")
        seen.add(path)


def history():
    if committed(PLAN) != PROTOCOL:
        raise ValueError("Changed window study")
    cfg = read(PLAN)
    pins = cfg["pins"]
    spec = cfg["transport"]
    bank = (
        BANK.read_text()
        .replace(
            "from scripts import run_v6_crosswave_windows as export",
            "from scripts import run_v6_crosswave_aligned as export",
        )
        .replace('        "run_v6_crosswave_windows",\n', "")
    )
    if (
        hashlib.sha256(bank.encode()).hexdigest() != pins[str(BANK)]
        or any(committed(Path(k)) != v for k, v in pins.items() if k != str(BANK))
        or cfg["packet_boundaries"] != EDGES
        or spec["seconds"] != [t for v in LIMITS.values() for t in v]
        or spec["root"] != str(OUTPUT)
        or spec["maximum_transfer_bytes"] != old.MAX_TRANSFER
    ):
        raise ValueError("Changed frozen dependency or deadline")
    lock = committed(LOCK)
    identical(
        read(LOCK),
        {
            "study": "P109",
            "pins": {str(p): committed(p) for p in (PLAN, HERE, BANK, TEST)},
        },
    )
    stop = read(REPORTS / "crosswave_aligned_stop.json")
    root = a.folder(stop["job"])
    prior = root / "source.json"
    if (
        sha(prior) != stop["source_sha256"]
        or sha(root / "abort.json") != stop["abort_sha256"]
        or sha(a.attempt(DEV)) != stop["attempt_sha256"]
        or sha(old.ROOT.parent / "dev69A.log") != stop["log_sha256"]
        or set(root.iterdir()) != {prior, root / "abort.json"}
        or a.receipt(DEV).exists()
        or a.frozen(CALIBRATION)["receipt"] != stop["calibration_sha256"]
    ):
        raise ValueError("Missing P69 failure or calibration evidence")
    original = read(prior)
    a.structure(original)
    return lock, original


def manifest(split):
    bounds(split, 0)
    lock, original = history()
    if split == DEV:
        paths, full = a.inputs(split)
        identical(full, original)
    else:
        from scripts import v6_crosswave_portable as portable

        fit = committed(portable.FIT)
        paths, full = a.inputs(CALIBRATION)
        full["split"] = split
        lineage = full["lineage"]
        lineage.update(fit=fit, calibration=committed(a.receipt(CALIBRATION)))
        for prior in SPLITS[: SPLITS.index(split)]:
            path = receipt(prior)
            lineage[prior] = committed(path)
            proof = read(path)
            if (
                proof["split"] != prior
                or proof["protocol"] != PROTOCOL
                or proof["sources"] != lock
                or proof["adapter"] != original["adapter"]
                or prior != DEV
                and proof["lineage"]["fit"] != fit
            ):
                raise ValueError("Mismatched prior split")
        files, rows = old.packets(portable.segments(split))
        lineage["portable"] = committed(portable.receipt(split))
        paths.update(files)
        full["packets"] = rows
        full["files"].update({r["path"]: r["sha"] for r in rows})
        a.structure(full)
    if (
        full["adapter"] != original["adapter"]
        or full["reference"] != original["reference"]
    ):
        raise ValueError("Changed frozen model")
    return paths, full, lock, committed(HERE)


def inputs(base, part, previous):
    files, full, lock, trainer = base
    meta = window(full, part, trainer, lock, previous)
    sources = {key: files[key] for key in (*a.CODE, *old.PARTS, a.HERE.name)}
    sources[HERE.name] = HERE
    for row, local in zip(selected(full, part), meta["packets"], strict=True):
        sources[local["path"]] = files[row["path"]]
    return sources, meta


def verify_files(root, source):
    path = root / "source.json"
    if sha(path) != source:
        raise ValueError("Changed export request")
    meta = read(path)
    structure(meta)
    for key, digest in meta["files"].items():
        if sha(root / key) != digest:
            raise ValueError(f"Changed staged file {key}")
    return meta


def audit(meta, record, run, source):
    structure(meta)
    folder(run)
    split = meta["split"]
    identity = {
        "study": STUDY,
        "job": run,
        "source": source,
        "split": split,
        "part": meta["part"],
        "transformers": VERSION,
    }
    pool._structure(
        record,
        {
            *identity,
            "calibration",
            "seconds",
            "calibration_s",
            "capacity",
            "peak_bytes",
            "blocks",
        },
    )
    if (
        any(record[k] != v for k, v in identity.items())
        or type(record["part"]) is not int
        or not pool.identifier(source)
        or any(
            type(record[k]) not in (float, int) for k in ("seconds", "calibration_s")
        )
        or not 0 < record["calibration_s"] <= record["seconds"] <= meta["seconds"]
        or any(type(record[k]) is not int for k in ("peak_bytes", "capacity"))
        or not 14 * 2**30 <= record["capacity"] <= 17 * 2**30
        or not 2 * 361508864 * 4 <= record["peak_bytes"] <= record["capacity"]
        or type(record["blocks"]) is not list
        or len(record["blocks"]) != len(meta["packets"])
    ):
        raise ValueError("Invalid aligned runtime, coverage or timings")
    old.calibrated(meta["aligned"], record["calibration"])
    for row, info in zip(meta["packets"], record["blocks"], strict=True):
        pool.verify(old.block_proof(row, info), row["hi"] - row["lo"], 4 * row["ticks"])


def worker(run, study, source, root, out):
    start = time.monotonic()
    folder(run)
    if study != STUDY:
        raise ValueError("Wrong export study")
    export._environment()
    meta = verify_files(root, source)
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Nonempty P109 results directory")
    import torch
    import transformers

    if transformers.__version__ != VERSION:
        raise ValueError("Unexpected Transformers build")
    export._configure()
    device = export._runtime()
    from scripts import v6_crosswave_aligned as aligned

    if device != meta["aligned"]["reference"]["runtime"]:
        raise ValueError("Runtime differs from calibration")
    print("calibrate", run, device, flush=True)
    with tempfile.TemporaryDirectory(prefix="xlsr-") as tmp:
        base = Path(tmp) / "base"
        path = Path(tmp) / "adapter.pt"
        old.reassemble(root, path, meta["adapter"])
        old.checkpoint(base)
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        calibration, engine = aligned.prepare(
            base, path, meta["adapter"], meta["aligned"]["reference"]
        )
        old.calibrated(meta["aligned"], calibration)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        print("calibrated", run, round(elapsed, 2), flush=True)
        records = old.extract(
            a.Progress(engine, torch.cuda.max_memory_allocated),
            meta["packets"],
            root,
            out,
        )
        torch.cuda.synchronize()
        export._guard()
        if export._runtime() != device or verify_files(root, source) != meta:
            raise ValueError("Changed export runtime or inputs")
    record = {
        "job": run,
        "study": study,
        "split": meta["split"],
        "part": meta["part"],
        "source": source,
        "calibration": calibration,
        "blocks": records,
        "seconds": time.monotonic() - start,
        "calibration_s": elapsed,
        "peak_bytes": torch.cuda.max_memory_allocated(),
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
        raise ValueError("Unexpected P109 launch")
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
    cmd = [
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
    ]
    with subprocess.Popen(
        cmd,
        env=env,
        stdin=subprocess.DEVNULL,
        cwd=root,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as process:
        for line in process.stdout:
            print(
                re.sub(
                    r"(?i)https?://\S+|hf_[a-zA-Z0-9]{12,}|Bearer \S+",
                    "[redacted]",
                    line.rstrip(),
                )[:600],
                flush=True,
            )
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, cmd)


def command(work, destination, run, sources, meta):
    from scripts.v6_frozen_job import stage

    cmd = stage(
        work,
        destination,
        "crosswindows",
        run,
        HERE,
        sources,
        meta,
        VERSION,
        meta["seconds"],
    )
    pin = sha(destination / "source.json")
    names = sorted({Path(k).parts[0] for k in sources} | {"source.json"})
    uploads = [v for k in names for v in ("--upload", f"{work / k}:/content/{k}")]
    expected = [
        "colab-pool",
        "run",
        "--account",
        "auto",
        "--gpu",
        "T4",
        "--session",
        "crosswindows-" + run[:8],
        "--pip",
        "transformers==" + VERSION,
        *uploads,
        "--download",
        f"/content/results:{destination}",
        "--download-on-fail",
        "--timeout",
        str(meta["seconds"]),
        str(work / "colab_entry.py"),
        "--",
        "--job",
        run,
        "--study",
        STUDY,
        "--source",
        pin,
    ]
    files = {str(p.relative_to(work)) for p in work.rglob("*") if p.is_file()}
    if (
        cmd != expected
        or verify_files(work, pin) != meta
        or files != {*sources, "source.json", "colab_entry.py"}
        or any(p.is_symlink() for p in work.rglob("*"))
    ):
        raise ValueError("Unregistered P109 transfer or device selection")
    a.transfer(work, cmd, meta)
    i = cmd.index("--download")
    cmd[i:i] = ["--upload", f"{work / HERE.name}:/content/{HERE.name}"]
    if any(
        (work / name).stat().st_size > old.MAX_TRANSFER
        for name in (*old.PARTS, HERE.name, "colab_entry.py")
    ):
        raise ValueError("Oversized payload")
    paths = [
        "complete.json",
        *sorted(
            {
                old.target(i, row["lo"]).parent.name
                for i, row in enumerate(meta["packets"])
            }
        ),
    ]
    pos = cmd.index("--download")
    cmd[pos : pos + 2] = [
        word
        for name in paths
        for word in ("--download", f"/content/results/{name}:{destination / name}")
    ]
    return cmd, pin


def reservation(run, split, part, source):
    folder(run)
    bounds(split, part)
    if not pool.identifier(source):
        raise ValueError("Missing source digest")
    return {
        "job": run,
        "split": split,
        "part": part,
        "source": source,
        "protocol": PROTOCOL,
    }


def dispatch(cmd, run, split, part, source):
    from scripts import v6_crosswave_assignment as remote

    root = folder(run)
    marker = attempt(split, part)
    reserved = reservation(run, split, part, source)
    write(marker, reserved)
    try:
        remote.execute(cmd)
        audit(read(root / "source.json"), read(root / "complete.json"), run, source)
    except remote.NoCapacity as exc:
        untouched = (
            {p.name for p in root.iterdir()} == {"source.json"}
            and pool.identifier(str(exc))
            and read(marker) == reserved
            and sha(root / "source.json") == source
        )
        write(root / "abort.json", {"error": "NoCapacity", "assignment": str(exc)})
        if untouched:
            marker.rename(root / "unassigned.json")
        raise
    except BaseException as exc:
        write(root / "abort.json", {"error": type(exc).__name__})
        raise


def may_start(split, part):
    if (
        receipt(split).exists()
        or receipt(split, part).exists()
        or attempt(split, part).exists()
        or (REPORTS / "crosswave_predictions.json").exists()
        or split == DEV
        and (REPORTS / "crosswave_fit.json").exists()
    ):
        raise FileExistsError("Previous P109 attempt, export, fit or predictions")


def verified(base, part, previous, run):
    sources, expected = inputs(base, part, previous)
    root = folder(run)
    split = expected["split"]
    source = old.regular(root / "source.json")
    complete = old.regular(root / "complete.json")
    identical(read(source), expected)
    pin = sha(source)
    identical(read(attempt(split, part)), reservation(run, split, part, pin))
    record = read(complete)
    audit(expected, record, run, pin)
    local = old.blocks(expected["packets"], record["blocks"], sources, root)
    paths = restore(expected, local)
    files = {source, complete, *(p for _, _, p, _ in paths)}
    tree = set(root.rglob("*"))
    if tree != files | {p.parent for p in files if p.parent != root} or any(
        p.is_symlink() for p in tree
    ):
        raise ValueError("Unexpected window output tree")
    return {
        "job": run,
        "split": split,
        "part": part,
        "protocol": PROTOCOL,
        "complete_sha": sha(complete),
        "source": pin,
        "sources": expected["sources"],
        "previous": previous.copy(),
        "trainer": expected["trainer"],
        "adapter": expected["adapter"],
        "record": record,
        "first": paths[0][0],
        "end": paths[-1][1],
        "rows": sum(hi - lo for lo, hi, _, _ in paths),
        "ticks": sum(r["ticks"] for r in expected["packets"]),
    }, paths


def chain(base, count):
    split = base[1]["split"]
    previous = []
    paths = []
    runs = set()
    for part in range(count):
        path = receipt(split, part)
        digest = committed(path)
        saved = read(path)
        proof, blocks = verified(base, part, previous, saved["job"])
        identical(saved, proof)
        if sha(path) != digest or saved["job"] in runs:
            raise ValueError("Window receipt changed or repeated")
        paths.extend(blocks)
        previous.append(digest)
        runs.add(saved["job"])
    return previous, paths


def combined(split):
    base = manifest(split)
    _, full, lock, trainer = base
    previous, paths = chain(base, len(EDGES[split]) - 1)
    coverage(full, paths)
    return {
        "study": STUDY,
        "split": split,
        "protocol": PROTOCOL,
        "sources": lock,
        "trainer": trainer,
        "adapter": full["adapter"],
        "lineage": full["lineage"],
        "windows": previous,
        "rows": paths[-1][1],
        "ticks": sum(r["ticks"] for r in full["packets"]),
        "blocks": [
            {"lo": lo, "hi": hi, "sha": digest, "input": row["sha"]}
            for (lo, hi, _, digest), row in zip(paths, full["packets"], strict=True)
        ],
    }, paths


def freeze(run):
    source = read(folder(run) / "source.json")
    split, part = source["split"], source["part"]
    bounds(split, part)
    path = receipt(split, part)
    if (
        path.exists()
        or receipt(split).exists()
        or (REPORTS / "crosswave_predictions.json").exists()
    ):
        raise FileExistsError("Already frozen")
    base = manifest(split)
    previous, _ = chain(base, part)
    proof, _ = verified(base, part, previous, run)
    write(path, proof)
    print("frozen", split, part, proof["rows"], proof["ticks"], sha(path))


def seal(split):
    path = receipt(split)
    if path.exists() or (REPORTS / "crosswave_predictions.json").exists():
        raise FileExistsError("Already sealed")
    proof, _ = combined(split)
    write(path, proof)
    print("sealed", split, proof["rows"], proof["ticks"], sha(path))


def frozen(split):
    path = receipt(split)
    digest = committed(path)
    proof, paths = combined(split)
    identical(read(path), proof)
    if sha(path) != digest:
        raise ValueError("Windowed export changed during verification")
    return {"receipt": digest, "blocks": paths}


def launch(split, part, preview):
    bounds(split, part)
    if not preview:
        may_start(split, part)
    base = manifest(split)
    previous, _ = chain(base, part)
    sources, meta = inputs(base, part, previous)
    run = uuid.uuid4().hex
    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp).resolve()
        work = staging / "files"
        work.mkdir()
        destination = staging / "preview" if preview else folder(run)
        cmd, pin = command(work, destination, run, sources, meta)
        print(
            "preview" if preview else "launch",
            split,
            part,
            run,
            pin,
            len(meta["packets"]),
            cmd.count("--upload"),
            cmd.count("--download"),
            flush=True,
        )
        if not preview:
            may_start(split, part)
            dispatch(cmd, run, split, part, pin)


def main():
    cli = argparse.ArgumentParser(allow_abbrev=False)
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
    mode.add_argument("--seal", choices=SPLITS)
    cli.add_argument("--part", type=int)
    args = cli.parse_args()
    if bool(args.preview or args.launch) != (args.part is not None):
        cli.error("Specify --part with --preview or --launch only")
    if args.seal:
        seal(args.seal)
    elif args.freeze is not None:
        freeze(args.freeze)
    elif args.verify:
        data = frozen(args.verify)
        print("verified", args.verify, len(data["blocks"]), data["receipt"])
    else:
        launch(args.preview or args.launch, args.part, args.preview is not None)


if __name__ == "__main__":
    main()
