from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from zipfile import ZipFile

from scripts import run_v6_crosswave_export as old
from scripts import v6_crosswave_export as export
from scripts import v6_crosswave_pool as pool
from scripts.run_v6_crosswave_export import (
    CALIBRATION,
    DEV,
    SPLITS,
    VERSION,
    committed,
    read,
    sha,
    write,
)

KEYS = old.KEYS
OUTPUT = old.ROOT / "aligned"
REPORTS = old.PLAN.parent
PLAN = REPORTS / "crosswave_aligned_plan.json"
HERE = Path("scripts/run_v6_crosswave_aligned.py")
PROTOCOL = "d5317e2ed2f75164ac68703862d50a419c4654ce3d0577ca631a618ce72db8aa"
STUDY = "crosswave_aligned"
LIMITS = dict(zip(SPLITS, (3600, 37800, 9000, 5400, 9000), strict=True))
ALIGNED = "scripts/v6_crosswave_aligned.py"
CODE = old.PINS | {
    str(old.HERE): "37c869dd7c6119a06f1d1008f53b6a6a6b40c6484a9ba489632e5fd6e40ca199",
    ALIGNED: "f1ef0eb144307fa86d3db7808934549055dc7999d1df68d8281e2935a002420c",
}
GATE = "crosswave_aligned_preflight.json"
ORACLES = {"preflight", "reference", "stop"}


def receipt(split):
    old.receipt(split)
    return REPORTS / f"crosswave_aligned_{split}.json"


def attempt(split):
    receipt(split)
    return OUTPUT / f"attempt_{split}.json"


def folder(run):
    return OUTPUT / old.folder(run).name


def history():
    if committed(PLAN) != PROTOCOL:
        raise ValueError("Changed P69 registration")
    plan = read(PLAN)
    if plan["flight"]["deadlines_seconds"] != list(LIMITS.values()) or any(
        committed(Path(k)) != v for k, v in plan["pins"].items()
    ):
        raise ValueError("Changed P69 inputs or budget")
    stop_path = old.PLAN.with_name("crosswave_numeric_stop.json")
    stop = read(stop_path)
    prior = old.folder(stop["job"])
    if (
        {p.name for p in prior.iterdir()} != {"source.json", "abort.json"}
        or sha(prior / "abort.json") != stop["abort_sha256"]
        or sha(prior / "source.json") != stop["source_sha256"]
        or sha(old.ROOT.parent / "dev66A.log") != stop["log_sha256"]
        or read(old.attempt(DEV))
        != old.reservation(stop["job"], DEV, stop["source_sha256"])
        or old.receipt(DEV).exists()
    ):
        raise ValueError("Missing P66 failure evidence")
    return {
        "stop": committed(stop_path),
        "reference": old.verify_calibration()["receipt"],
    }


def registered():
    from scripts import v6_crosswave_sweep as sweep

    gate = REPORTS / GATE
    pin = committed(gate)
    proof = read(gate)
    if proof != sweep.proof(proof["run"]):
        raise ValueError("T4 admission checks not satisfied")
    prior = proof["history"] | {"preflight": pin}
    sources, adapter, lineage = old.controls()
    reference = read(old.receipt(CALIBRATION))["record"]["calibration"]
    return sources, adapter, lineage | prior, reference


def structure(meta):
    pool._structure(
        meta,
        (
            "study",
            "split",
            "protocol",
            "trainer",
            "gpu",
            "adapter",
            "lineage",
            "packets",
            "files",
            "reference",
        ),
    )
    split = meta["split"]
    receipt(split)
    ledger, rows, files = meta["lineage"], meta["packets"], meta["files"]
    pool._structure(ledger, old.lineage_keys(split) | ORACLES)
    if (
        meta["study"] != STUDY
        or meta["protocol"] != PROTOCOL
        or meta["gpu"] != "T4"
        or type(rows) is not list
        or not all(pool.identifier(v) for v in (*ledger.values(), meta["adapter"]))
        or [(lo, hi) for _, lo, hi, _ in old.stream(rows)] != list(old.layout(split))
        or split == DEV
        and sum(row["ticks"] for row in rows) != 468136
    ):
        raise ValueError("Changed P69 source or packet boundaries")
    pool._structure(
        files, {*CODE, *old.PARTS, HERE.name, *(row["path"] for row in rows)}
    )
    if (
        files[HERE.name] != meta["trainer"]
        or any(files[key] != digest for key, digest in CODE.items())
        or any(files[row["path"]] != row["sha"] for row in rows)
        or not all(map(pool.identifier, files.values()))
    ):
        raise ValueError("Unexpected payload or source")
    export.verify(meta["reference"], meta["adapter"])


def inputs(split):
    receipt(split)
    sources, adapter, lineage, reference = registered()
    sources[str(old.HERE)] = sources.pop(old.HERE.name)
    sources[HERE.name] = HERE
    sources[ALIGNED] = Path(ALIGNED)
    trainer = committed(HERE)
    rows = []
    if split != CALIBRATION:
        from scripts import v6_crosswave_portable as portable

        if split != DEV:
            lineage["fit"] = committed(portable.FIT)
        for earlier in SPLITS[: SPLITS.index(split)]:
            path = receipt(earlier)
            digest = committed(path)
            prior = read(path)
            inherited = (old.lineage_keys(earlier) | ORACLES) - {"portable"}
            if (
                prior["split"] != earlier
                or prior["protocol"] != PROTOCOL
                or prior["trainer"] != trainer
                or any(prior["lineage"][k] != lineage[k] for k in inherited)
            ):
                raise ValueError("Out of order aligned export")
            export.verify(prior["record"]["calibration"], adapter, prior=reference)
            lineage[earlier] = digest
        files, rows = old.packets(portable.segments(split))
        lineage["portable"] = committed(portable.receipt(split))
        sources.update(files)
    meta = {
        "study": STUDY,
        "split": split,
        "protocol": PROTOCOL,
        "trainer": trainer,
        "gpu": "T4",
        "adapter": adapter,
        "lineage": lineage,
        "packets": rows,
        "files": {
            key: committed(path) if key.endswith(".py") else sha(path)
            for key, path in sources.items()
        },
        "reference": reference,
    }
    structure(meta)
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
        or not pool.identifier(source)
        or any(
            type(record[k]) not in (float, int) for k in ("seconds", "calibration_s")
        )
        or not 0 < record["calibration_s"] <= record["seconds"] <= LIMITS[split]
        or any(type(record[k]) is not int for k in ("peak_bytes", "capacity"))
        or not 14 * 2**30 <= record["capacity"] <= 17 * 2**30
        or not 2 * 361508864 * 4 <= record["peak_bytes"] <= record["capacity"]
        or type(record["blocks"]) is not list
        or len(record["blocks"]) != len(meta["packets"])
    ):
        raise ValueError("Invalid aligned runtime, coverage or timings")
    old.calibrated(meta, record["calibration"])
    for row, info in zip(meta["packets"], record["blocks"], strict=True):
        pool.verify(old.block_proof(row, info), row["hi"] - row["lo"], 4 * row["ticks"])


class Progress:
    def __init__(self, engine, peak):
        self.engine = engine
        self.peak = peak
        self.start = time.monotonic()
        self.count = 0

    def encode(self, packet):
        result = self.engine.encode(packet)
        self.count += 1
        print(
            "packet",
            self.count,
            round(time.monotonic() - self.start, 2),
            self.peak(),
            flush=True,
        )
        return result


def worker(run, study, source, root, out):
    start = time.monotonic()
    folder(run)
    if study != STUDY:
        raise ValueError("Wrong export study")
    export._environment()
    meta = verify_files(root, source)
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Nonempty P69 results directory")
    import torch
    import transformers

    if transformers.__version__ != VERSION:
        raise ValueError("Unexpected Transformers build")
    export._configure()
    device = export._runtime()
    from scripts import v6_crosswave_aligned as aligned

    if device != meta["reference"]["runtime"]:
        raise ValueError("Runtime differs from calibration")
    print("calibrate", run, device, flush=True)
    with tempfile.TemporaryDirectory(prefix="xlsr-") as tmp:
        base = Path(tmp) / "base"
        path = Path(tmp) / "adapter.pt"
        old.reassemble(root, path, meta["adapter"])
        old.checkpoint(base)
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        calibration, engine = aligned.prepare(
            base, path, meta["adapter"], meta["reference"]
        )
        old.calibrated(meta, calibration)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        print("calibrated", run, round(elapsed, 2), flush=True)
        records = old.extract(
            Progress(engine, torch.cuda.max_memory_allocated),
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
        raise ValueError("Unexpected P69 launch")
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


def transfer(work, cmd, meta):
    groups = {"code": [*CODE, HERE.name, "source.json"]}
    for row in meta["packets"]:
        name = row["path"]
        groups.setdefault(Path(name).parts[0], []).append(name)
    archives = {}
    for group, names in groups.items():
        path = work / f"{group}.zip"
        with ZipFile(
            path,
            "x",
        ) as bundle:
            for key in sorted(names):
                bundle.write(work / key, arcname=key)
        if path.stat().st_size > old.MAX_TRANSFER:
            raise ValueError("Oversized P69 upload")
        archives[path.name] = sha(path)
    entry = work / "colab_entry.py"
    unpack = (
        "import hashlib,zipfile\n"
        "from pathlib import Path\n"
        f"for name, expected in {archives!r}.items():\n"
        "    path = Path(name)\n"
        "    with path.open('rb') as stream:\n"
        "        if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:\n"
        "            raise ValueError('Changed P69 upload')\n"
        "    with zipfile.ZipFile(path) as bundle:\n"
        "        bundle.extractall('.')\n"
    )
    entry.write_text(unpack + entry.read_text())
    cmd[cmd.index("--upload") : cmd.index("--download")] = [
        token
        for name in (*old.PARTS, *archives)
        for token in ("--upload", f"{work / name}:/content/{name}")
    ]


def command(work, destination, run, sources, meta):
    from scripts.v6_frozen_job import stage

    split = meta["split"]
    cmd = stage(
        work,
        destination,
        "crossaligned",
        run,
        HERE,
        sources,
        meta,
        VERSION,
        LIMITS[split],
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
        "crossaligned-" + run[:8],
        "--pip",
        "transformers==" + VERSION,
        *uploads,
        "--download",
        f"/content/results:{destination}",
        "--download-on-fail",
        "--timeout",
        str(LIMITS[split]),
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
        raise ValueError("Unregistered P69 transfer or device selection")
    transfer(work, cmd, meta)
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


def reservation(run, split, source):
    folder(run)
    receipt(split)
    if not pool.identifier(source):
        raise ValueError("Missing source digest")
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


def may_start(split):
    if (
        receipt(split).exists()
        or attempt(split).exists()
        or PLAN.with_name("crosswave_predictions.json").exists()
        or split in (CALIBRATION, DEV)
        and PLAN.with_name("crosswave_fit.json").exists()
    ):
        raise FileExistsError("Previous P69 attempt, export, fit or predictions")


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
            "preview" if preview else "launch",
            split,
            run,
            pin,
            len(meta["packets"]),
            cmd.count("--upload"),
            cmd.count("--download"),
            flush=True,
        )
        if not preview:
            may_start(split)
            dispatch(cmd, run, split, pin)


def verified(run, expected_split):
    root = folder(run)
    source = old.regular(root / "source.json")
    complete = old.regular(root / "complete.json")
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
    paths = old.blocks(expected["packets"], record["blocks"], sources, root)
    files = {source, complete, *(path for _, _, path, _ in paths)}
    tree = set(root.rglob("*"))
    if tree != files | {p.parent for p in files if p.parent != root} or any(
        p.is_symlink() for p in tree
    ):
        raise ValueError("Unexpected P69 output tree")
    return {
        "job": run,
        "split": split,
        "protocol": PROTOCOL,
        "complete_sha": sha(complete),
        "rows": sum(hi - lo for lo, hi, _, _ in paths),
        "ticks": sum(r["ticks"] for r in expected["packets"]),
        "lineage": expected["lineage"],
        "trainer": expected["trainer"],
        "record": record,
    }, paths


def freeze(run):
    split = read(folder(run) / "source.json")["split"]
    path = receipt(split)
    if path.exists() or PLAN.with_name("crosswave_predictions.json").exists():
        raise FileExistsError("P69 export already frozen or scored")
    proof, _ = verified(run, split)
    write(path, proof)
    print("sealed", split, proof["rows"], proof["ticks"], sha(path))


def frozen(split):
    path = receipt(split)
    digest = committed(path)
    saved = read(path)
    proof, paths = verified(saved["job"], split)
    if proof != saved or sha(path) != digest:
        raise ValueError("P69 export changed after freeze")
    return {"receipt": digest, "blocks": paths}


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
