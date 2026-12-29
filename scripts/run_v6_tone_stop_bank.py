import argparse
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import tempfile
import time
import uuid
import zipfile
from pathlib import Path


HERE = Path("scripts/run_v6_tone_stop_bank.py")
BANK = Path("scripts/v6_tone_stop_bank.py")
PLAN = Path("experiments/encoder_v6/tone_stop_bank_plan.json")
TRANSPORT = PLAN.with_name("tone_stop_bank_transport.json")
TRACE = PLAN.with_name("tone_stop_trace.json")
STUDY = "tone_stop_bank"
WORK = Path("out/encoder_v6/tone/stop_bank")
VERSION = "5.27.1"
TIMEOUT = 1800
DEVICE = {"requested": "T4", "compute": "float16"}
QUERIES, PATHS, TOKENS = 271, 1084, 122203
CACHE_BYTES = TOKENS * (1024 * 2 + 4096 * 2 + 3 * 4 + 8) + PATHS * 192 * 8
SCHEMA = {
    "lengths": ("<i8", (QUERIES, 4)),
    "hidden": ("<f2", (TOKENS, 1024)),
    "stop_id": ("<i8", (TOKENS,)),
    "nonstop_id": ("<i8", (TOKENS,)),
    "stop_logit": ("<f4", (TOKENS,)),
    "nonstop_logit": ("<f4", (TOKENS,)),
    "d": ("<f4", (TOKENS,)),
}
TRANSFER = {
    "study": STUDY,
    "split": "train",
    "account": "auto",
    "session": "tonestopbank",
    "hardware": DEVICE,
    "transformers": VERSION,
    "timeout": TIMEOUT,
    "attempts": 1,
    "download_on_fail": True,
    "outputs": ["bank.npz", "complete.json"],
}

if __package__:
    from scripts import run_v6_tone_rollout as roll
    from scripts import v6_prosem as ps

    LOCAL = (
        *roll.CHECKS,
        roll.PLAN,
        PLAN,
        TRACE,
        TRACE.with_name("tone_stop_trace_plan.json"),
        PLAN.with_name("tone_stop_plan.json"),
        Path("scripts/run_v6_tone_trace.py"),
        Path("tests/test_run_v6_tone_stop_bank.py"),
    )


def _encode(obj):
    raw = json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
    return (raw + "\n").encode()


def _digest(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular file")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def folder(job):
    if not isinstance(job, str) or not re.fullmatch("[a-f0-9]{32}", job):
        raise ValueError("Invalid stop bank job")
    return WORK / job


def extend(parent, pins, job):
    folder(job)
    files = pins["files"]
    extra = {HERE.name, BANK.name}
    assets = {k for k in files if not k.endswith(".py")}
    if (
        pins["transfer"] != TRANSFER
        or set(parent) != {"study", "files", "trainer", "design", "tokenizer", "hardware", "checks"}
        or parent["study"] != "tone_rollout"
        or parent["hardware"] != DEVICE
        or parent["checks"] != pins["parent_checks"]
        or parent["tokenizer"] != {"config.json": pins["config_sha"]}
        or parent["trainer"] != files["v6_tone_rollout_gpu.py"]
        or parent["design"] != pins["local"]["experiments/encoder_v6/tone_rollout_plan.json"]
        or parent["files"] != {k: v for k, v in files.items() if k not in extra}
        or len(files) != 19
        or not extra <= files.keys()
        or assets != {
            "settings.json", "inputs.json", "context.pt", "initial_tone.npz", "train_tone.npz"
        }
        or any(not re.fullmatch("[a-f0-9]{64}", v) for v in files.values())
        or any(
            Path(k).is_absolute() or ".." in Path(k).parts or Path(k).as_posix() != k
            for k in files
        )
    ):
        raise ValueError("Unexpected stop bank transfer")
    return parent | {
        "job": job,
        "study": STUDY,
        "files": files,
        "trainer": files[HERE.name],
        "design": pins["local"][str(PLAN)],
        "parent": parent,
        "transport": hashlib.sha256(_encode(pins)).hexdigest(),
        "pins": pins,
    }


def signature(work, job):
    pins = json.loads(TRANSPORT.read_bytes())
    if (
        ps.committed(TRANSPORT) != hashlib.sha256(_encode(pins)).hexdigest()
        or pins["local"] != {str(p): ps.committed(p) for p in LOCAL}
        or any(ps.committed(path) != pins["files"][path.name] for path in (HERE, BANK))
    ):
        raise ValueError("Changed transport, dependency or plan")
    report = json.loads(TRACE.read_bytes())
    population = json.loads(PLAN.read_bytes())["population"]
    if (
        report["job"] != pins["trace_job"]
        or report["study"] != "tone_stop_trace"
        or report["plan"] != pins["local"][str(TRACE.with_name("tone_stop_trace_plan.json"))]
        or report["hardware"] != DEVICE
        or report["unchanged"] is not True
        or report["audit"]["passed"] is not True
        or report["context_parameters"] != pins["context_parameters"]
        or report["model_sha"] != population["model_sha256"]
        or report["model_sha"] != pins["model_sha"]
        or report["inputs"] != pins["files"]["inputs.json"]
        or report["context_sha"] != pins["files"]["context.pt"]
        or population["split"] != "train"
        or population["queries"] != QUERIES
        or population["paths"] != PATHS
        or population["tokens"] != TOKENS
        or population["final_stop_positions"] != PATHS
        or population["nonstop_positions"] != TOKENS - PATHS
        or any(
            population[k] is not False
            for k in ("validation_access", "held_access", "raw_text_export", "reference_id_export")
        )
        or any(
            population[field + "_sha256"] != pins["files"][name]
            for field, name in (
                ("context", "context.pt"), ("settings", "settings.json"),
                ("initial", "initial_tone.npz"), ("train", "train_tone.npz"),
            )
        )
    ):
        raise ValueError("Unmatched frozen training bank or prefix diagnostic")
    files, parent = roll.signature(work)
    return files | {HERE.name: HERE, BANK.name: BANK}, extend(parent, pins, job)


def validate(audit):
    fixed = {
        "tokens": TOKENS,
        "queries": QUERIES,
        "cache_bytes": CACHE_BYTES,
        "paths": PATHS,
        "stop_positions": PATHS,
        "nonstop_positions": TOKENS - PATHS,
        "positions_checked": TOKENS,
        "projection_groups": 68,
        "head_chunks": 955,
        "support_aligned": True,
        "passed": True,
        "unchanged": True,
    }
    measured = {"seconds", "all_seconds", "max_error", "selected_gold_error"}
    lengths = {"min_length", "max_length"}
    if (
        set(audit) != fixed.keys() | measured | lengths
        or any(type(audit[k]) is not type(v) or audit[k] != v for k, v in fixed.items())
        or any(type(audit[k]) is not int for k in lengths)
        or any(type(audit[k]) not in (int, float) or not math.isfinite(audit[k]) for k in measured)
        or not 2 <= audit["min_length"] <= TOKENS / PATHS <= audit["max_length"] <= 192
        or not 0 <= audit["max_error"] <= 1e-4
        or not 0 <= audit["selected_gold_error"] <= 1e-4
        or not 0 < audit["seconds"] <= audit["all_seconds"] <= TIMEOUT
    ):
        raise ValueError("Mismatched teacher coverage, timing or fidelity")


def attest(record, header, job, source, digest):
    expected = {
        "job": job,
        "study": STUDY,
        "source": source,
        "plan": header["design"],
        "transport": header["transport"],
        "hardware": DEVICE,
        "inputs": header["files"]["inputs.json"],
        "parameters": 752393024,
        "unchanged": True,
        "model_sha": header["pins"]["model_sha"],
        "context_sha": header["files"]["context.pt"],
        "context_parameters": header["pins"]["context_parameters"],
        "outputs": {"bank.npz": digest},
    }
    variable = {"audit", "device", "versions", "peak_bytes", "seconds", "load_seconds"}
    if (
        set(record) != expected.keys() | variable
        or _encode({k: record[k] for k in expected}) != _encode(expected)
        or header["job"] != job
        or header["hardware"] != DEVICE
        or source != hashlib.sha256(_encode(header)).hexdigest()
        or not re.fullmatch("[a-f0-9]{64}", digest)
        or not isinstance(record["device"], str)
        or "T4" not in record["device"].split()
        or set(record["versions"]) != {"torch", "transformers", "numpy"}
        or record["versions"]["transformers"] != VERSION
        or any(not isinstance(v, str) or not v for v in record["versions"].values())
        or type(record["peak_bytes"]) is not int
        or not 0 < record["peak_bytes"] < 16 * 1024**3
        or any(type(record[k]) not in (int, float) for k in ("seconds", "load_seconds"))
        or not 0 < record["load_seconds"] < record["seconds"] <= TIMEOUT
    ):
        raise ValueError("Unmatched stop bank receipt")
    validate(record["audit"])
    if record["load_seconds"] + record["audit"]["all_seconds"] > record["seconds"]:
        raise ValueError("Invalid nested timings")


def _lengths(values, audit):
    if (sum(values), min(values), max(values)) != (
        TOKENS, audit["min_length"], audit["max_length"]
    ):
        raise ValueError("Wrong stop-inclusive lengths")


def _archive(path, audit):
    with zipfile.ZipFile(path) as archive:
        if archive.namelist() != [k + ".npy" for k in SCHEMA] or archive.comment:
            raise ValueError("Changed bank members")
        for name, (dtype, shape) in SCHEMA.items():
            member = archive.getinfo(name + ".npy")
            size = math.prod(shape) * int(dtype[-1])
            if (
                member.compress_type != zipfile.ZIP_DEFLATED
                or member.flag_bits & 1
                or not size < member.file_size <= size + 1024
            ):
                raise ValueError("Unexpected bank encoding or expansion")
            with archive.open(member) as stream:
                if stream.read(8) != b"\x93NUMPY\x01\x00":
                    raise ValueError("Unexpected NPY version")
                length = int.from_bytes(stream.read(2), "little")
                header = f"{{'descr': '{dtype}', 'fortran_order': False, 'shape': {shape}, }}"
                if (
                    length + 10 + size != member.file_size
                    or stream.read(length).rstrip() != header.encode("ascii")
                ):
                    raise ValueError("Unexpected dtype or layout")
                if name == "lengths":
                    _lengths(struct.unpack(f"<{PATHS}q", stream.read()), audit)
        if archive.testzip() is not None:
            raise ValueError("Damaged bank archive")


def _arrays(values, audit):
    import numpy as np

    if set(values) != set(SCHEMA):
        raise ValueError("Unexpected numeric exports")
    for name, (dtype, shape) in SCHEMA.items():
        x = values[name]
        if (
            x.shape != shape
            or x.dtype.str != dtype
            or not x.flags.c_contiguous
            or any(not np.isfinite(x[i : i + 4096]).all() for i in range(0, len(x), 4096))
        ):
            raise ValueError("Invalid stop bank array")
    other = values["nonstop_id"]
    if (
        not np.isin(values["stop_id"], [248044, 248046]).all()
        or np.isin(other, [248044, 248046]).any()
        or other.min() < 0
        or other.max() >= 248320
    ):
        raise ValueError("Invalid winning tokens")
    _lengths(values["lengths"].ravel().tolist(), audit)


def save(path, values, audit):
    import numpy as np

    _arrays(values, audit)
    with zipfile.ZipFile(path, mode="x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in SCHEMA:
            with archive.open(name + ".npy", mode="w") as member:
                np.lib.format.write_array(member, values[name], version=(1, 0), allow_pickle=False)


def outputs(job):
    target = folder(job)
    if (
        target.is_symlink()
        or (WORK / ("stage_" + job) / "first_failure.json").exists()
        or {p.name for p in target.iterdir()} != {"source.json", "complete.json", "bank.npz"}
        or any(p.is_symlink() or not p.is_file() for p in target.iterdir())
    ):
        raise ValueError("Unexpected result files")
    with tempfile.TemporaryDirectory() as tmp:
        _, header = signature(Path(tmp), job)
    marker = target / "source.json"
    receipt = (target / "complete.json").read_bytes()
    record = json.loads(receipt)
    if marker.read_bytes() != _encode(header) or receipt != _encode(record):
        raise ValueError("Changed bank source or noncanonical receipt")
    path = target / "bank.npz"
    attest(record, header, job, _digest(marker), _digest(path))
    _archive(path, record["audit"])
    return record


def load(job):
    import numpy as np

    record = outputs(job)
    with (folder(job) / "bank.npz").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != record["outputs"]["bank.npz"]:
            raise ValueError("Bank changed after verification")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as archive:
            result = {k: archive[k] for k in SCHEMA}
    _arrays(result, record["audit"])
    return result


def request(work, target, job):
    folder(job)
    stage = work / "stage"
    stage.mkdir()
    files, header = signature(work, job)
    command = roll.remote.stage(
        stage, target, TRANSFER["session"], job, HERE, files, header, VERSION, TIMEOUT
    )
    uploads = sorted({Path(k).parts[0] for k in header["files"]} | {"source.json"})
    expected = [
        "colab-pool", "run", "--account", "auto", "--gpu", "T4",
        "--session", "tonestopbank-" + job[:8], "--pip", "transformers==" + VERSION,
    ]
    for name in uploads:
        expected += ["--upload", f"{stage / name}:/content/{name}"]
    source = _digest(target / "source.json")
    expected += [
        "--download", f"/content/results:{target}", "--download-on-fail",
        "--timeout", str(TIMEOUT), str(stage / "colab_entry.py"), "--",
        "--job", job, "--study", STUDY, "--source", source,
    ]
    staged = {p.relative_to(stage).as_posix() for p in stage.rglob("*") if not p.is_dir()}
    if (
        command != expected
        or staged != header["files"].keys() | {"source.json", "colab_entry.py"}
        or any(p.is_symlink() for p in stage.rglob("*"))
        or source != _digest(stage / "source.json")
        or source != hashlib.sha256(_encode(header)).hexdigest()
    ):
        raise ValueError("Unregistered command, staging tree or marker")
    return command


def _failure(root, job, phase, error):
    record = {"job": job, "phase": phase, "exception": type(error).__name__}
    if isinstance(error, subprocess.CalledProcessError):
        record["exit_code"] = error.returncode
    try:
        with (root / "first_failure.json").open("xb") as stream:
            stream.write(_encode(record))
    except FileExistsError:
        pass


def launch(preview):
    job = uuid.uuid4().hex
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) if preview else WORK / ("stage_" + job)
        if not preview:
            work.mkdir(mode=0o700, parents=True)
        target = work / "preview" if preview else folder(job)
        phase = "stage"
        try:
            command = request(work, target, job)
            print(STUDY, job, command.count("--upload"), command[-1], flush=True)
            if not preview:
                target.chmod(0o700)
                phase = "transfer"
                env = os.environ | {
                    "PYTHONUNBUFFERED": "1",
                    "COLAB_CLI_REQUEST_TIMEOUT": "120",
                    "COLAB_CLI_ASSIGN_RETRIES": "0",
                }
                subprocess.run(command, check=True, env=env)
        except BaseException as error:
            if not preview:
                _failure(work, job, phase, error)
            raise


def _uploaded(root, job, study, source):
    marker = root / "source.json"
    if study != STUDY or _digest(marker) != source:
        raise ValueError("Changed bank source")
    header = json.loads(marker.read_bytes())
    expected = extend(header["parent"], header["pins"], job)
    if _encode(expected) != marker.read_bytes():
        raise ValueError("Unregistered worker or source binding")
    for name, digest in header["files"].items():
        path = root / name
        if path.resolve() != path or _digest(path) != digest:
            raise ValueError("Changed uploaded file")
    return header


def worker(job, study, source, root, out):
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    start = time.perf_counter()
    out.mkdir(exist_ok=True)
    if out.is_symlink() or any(out.iterdir()):
        raise FileExistsError(out)
    phase = "source"
    try:
        header = _uploaded(root, job, study, source)
        phase = "environment"
        import numpy as np
        import torch
        import transformers
        import v6_tone_stop_bank as bank

        gpu, base = bank.roll, bank.roll.parent
        plan, cfg = gpu.configuration(root, header["parent"], gpu.STUDY)
        device = torch.cuda.get_device_name()
        base.hardware.check(header["hardware"], device, torch.cuda.is_bf16_supported())
        if (
            transformers.__version__ != VERSION
            or VERSION != plan["backbone"]["transformers"]
            or bank.QUERIES != QUERIES
            or bank.TOKENS != TOKENS
            or gpu.MODEL != header["pins"]["model_sha"]
            or gpu.ANCHOR != header["files"]["context.pt"]
        ):
            raise ValueError("Wrong bank environment or training panel")
        phase = "load"
        model = base.qa.load_model(plan["backbone"], header)
        layer, train, support = gpu.prepare(root, cfg, base.cache.tied(model).weight.device)
        before = base.stamp(model), base.stamp(layer), base.audit.model_hash(layer)
        if (
            before[2] != header["pins"]["context_parameters"]
            or base.audit.model_hash(model) != gpu.MODEL
        ):
            raise ValueError("Unmatched frozen parameters")
        loaded = time.perf_counter() - start
        phase = "build"
        data, audit = bank.build(model, layer, train, support, cfg)
        validate(audit)
        if (
            before != (base.stamp(model), base.stamp(layer), base.audit.model_hash(layer))
            or base.audit.model_hash(model) != gpu.MODEL
        ):
            raise ValueError("Frozen model changed during collection")
        phase = "export"
        path = out / "bank.npz"
        save(path, {k: v.numpy() for k, v in data.items()}, audit)
        _archive(path, audit)
        digest = _digest(path)
        record = {
            "job": job,
            "study": study,
            "source": source,
            "plan": header["design"],
            "transport": header["transport"],
            "hardware": header["hardware"],
            "inputs": header["files"]["inputs.json"],
            "model_sha": gpu.MODEL,
            "context_sha": gpu.ANCHOR,
            "context_parameters": before[2],
            "device": device,
            "parameters": sum(p.numel() for p in model.parameters()),
            "unchanged": True,
            "peak_bytes": torch.cuda.max_memory_allocated(),
            "outputs": {"bank.npz": digest},
            "load_seconds": loaded,
            "audit": audit,
            "versions": {
                "torch": str(torch.__version__),
                "numpy": np.__version__,
                "transformers": transformers.__version__,
            },
            "seconds": time.perf_counter() - start,
        }
        phase = "complete"
        attest(record, header, job, source, digest)
        with (out / "complete.json").open("xb") as stream:
            stream.write(_encode(record))
        print("bank", job, audit["tokens"], digest, round(record["seconds"], 2), flush=True)
    except BaseException as error:
        _failure(out, job, phase, error)
        raise


def main():
    parser = argparse.ArgumentParser()
    if not __package__:
        for name in ("job", "study", "source"):
            parser.add_argument("--" + name, required=True)
        args = parser.parse_args()
        worker(args.job, args.study, args.source, Path("/content"), Path("/content/results"))
        return
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--preview", action="store_true")
    group.add_argument("--launch", action="store_true")
    group.add_argument("--verify")
    args = parser.parse_args()
    if args.verify is not None:
        record = outputs(args.verify)
        print(record["job"], record["audit"]["tokens"], record["outputs"]["bank.npz"])
    else:
        launch(args.preview)


if __name__ == "__main__":
    main()
