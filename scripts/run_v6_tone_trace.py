import argparse
import json
import math
import os
import tempfile
import time
import uuid
from pathlib import Path

HERE = Path("scripts/run_v6_tone_trace.py")
TRACE = Path("scripts/v6_tone_stop_trace.py")
PLAN = Path("experiments/encoder_v6/tone_stop_trace_plan.json")
REPORT = PLAN.with_name("tone_stop_trace.json")
STUDY = "tone_stop_trace"
WORK = Path("out/encoder_v6/tone/stop_trace")
VERSION = "5.27.1"
TIMEOUT = 1800

if __package__:
    from scripts import run_v6_tone_rollout as roll
    from scripts import v6_prosem as ps

    DESIGN = json.loads(PLAN.read_bytes())
    LIMITS = DESIGN["audit"]["limits"]
    POPULATION = DESIGN["population"]
    NUMERIC = {k for k in LIMITS if k.endswith(("_l2", "_abs", "_regret"))}


def folder(job):
    return WORK / roll.folder(job).name


def extend(parent, extra, design):
    if (
        parent["study"] != "tone_rollout"
        or set(extra) != {HERE.name, TRACE.name}
        or set(extra) & parent["files"].keys()
    ):
        raise ValueError("Unexpected trace inputs")
    return parent | {
        "files": parent["files"] | extra,
        "study": STUDY,
        "trainer": extra[HERE.name],
        "design": design,
        "parent": parent,
    }


def signature(work):
    files, parent = roll.signature(work)
    additional = {path.name: path for path in (HERE, TRACE)}
    hashes = {k: ps.committed(v) for k, v in additional.items()}
    expected = {
        key: parent["files"][key]
        for key in ("context.pt", "train_tone.npz", "settings.json", "initial_tone.npz")
    }
    if (
        expected
        != {
            "context.pt": POPULATION["context_sha256"],
            "train_tone.npz": POPULATION["train_sha256"],
            "initial_tone.npz": POPULATION["initial_sha256"],
            "settings.json": POPULATION["settings_sha256"],
        }
        or POPULATION["validation_access"]
        or POPULATION["n"] != 12
    ):
        raise ValueError("Unexpected training panel")
    return files | additional, extend(parent, hashes, ps.committed(PLAN))


def validate(a):
    json.dumps(a, allow_nan=False)
    total, late, first = a["overall"], a["late"], a["by_position"]["0"]
    paths = 60
    if (
        a["queries"] != 12
        or a["paths"] != paths
        or a["limits"] != LIMITS
        or not 0 <= a["at_cap"] <= paths
        or not 0 <= a["empty"] <= paths - a["at_cap"]
        or a["at_stop"]["rows"] != paths - a["at_cap"]
        or not paths + 191 * a["at_cap"] <= a["generated_tokens"] <= 192 * paths
        or not 12 <= a["reference_forwards"] <= a["incremental_forwards"] <= 12 * 192
        or first["rows"] != paths
        or not paths <= total["rows"] <= a["generated_tokens"]
        or not 0 <= late["rows"] <= total["rows"] - paths
        or any(not 0 <= x["argmax_changes"] <= x["rows"] for x in (total, late, first))
        or not 0 <= total["stop_flips"] <= total["argmax_changes"]
        or any(total[k] < 0 for k in NUMERIC)
    ):
        raise ValueError("Trace count or limit mismatch")
    numeric = all(total[k] <= LIMITS[k] for k in NUMERIC)
    behavior = (
        first["argmax_changes"] == total["stop_flips"] == 0
        and total["argmax_changes"] <= total["rows"] * LIMITS["argmax_change_rate"]
        and late["argmax_changes"] <= late["rows"] * LIMITS["late_argmax_change_rate"]
    )
    if (
        a["numeric_passed"] is not numeric
        or a["behavior_passed"] is not behavior
        or a["passed"] is not (numeric and behavior)
    ):
        raise ValueError("Inconsistent prefix verdict")


def attest(record, header, job, source, digest):
    if (
        record["job"] != job
        or record["study"] != STUDY
        or record["source"] != source
        or record["plan"] != header["design"]
        or record["hardware"] != header["hardware"]
        or "T4" not in record["device"].split()
        or record["versions"]["transformers"] != VERSION
        or record["inputs"] != header["files"]["inputs.json"]
        or record["parameters"] != 752393024
        or record["unchanged"] is not True
        or record["context_sha"] != POPULATION["context_sha256"]
        or record["model_sha"] != POPULATION["model_sha256"]
        or record["outputs"] != {"trace.npz": digest}
        or not 0 < record["peak_bytes"] <= 16 * 1024**3
        or not 0 < record["seconds"] <= TIMEOUT
        or not math.isfinite(record["seconds"])
    ):
        raise ValueError("Invalid prefix experiment")
    validate(record["audit"])


def outputs(job):
    target = folder(job)
    with tempfile.TemporaryDirectory() as scratch:
        _, header = signature(Path(scratch))
    marker = target / "source.json"
    if (
        json.loads(marker.read_bytes()) != header
        or target.is_symlink()
        or {p.name for p in target.iterdir()} != {"source.json", "complete.json", "trace.npz"}
        or any(p.is_symlink() or not p.is_file() for p in target.iterdir())
    ):
        raise ValueError("Trace manifest or output drift")
    record = json.loads((target / "complete.json").read_bytes())
    attest(record, header, job, ps.digest(marker), ps.digest(target / "trace.npz"))
    return record


def launch(preview):
    job = uuid.uuid4().hex
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch) if preview else WORK / ("stage_" + job)
        if not preview:
            work.mkdir(parents=True)
        target = work / "preview" if preview else folder(job)
        parts = work / "stage"
        parts.mkdir()
        files, header = signature(work)
        cmd = roll.remote.stage(
            parts, target, "tonetrace", job, HERE, files, header, VERSION, TIMEOUT
        )
        uploads = sorted({Path(k).parts[0] for k in files} | {"source.json"})
        expected = [
            "colab-pool",
            "run",
            "--account",
            "auto",
            "--gpu",
            "T4",
            "--session",
            "tonetrace-" + job[:8],
            "--pip",
            "transformers==" + VERSION,
        ]
        for k in uploads:
            expected += ["--upload", f"{parts / k}:/content/{k}"]
        digest = ps.digest(target / "source.json")
        expected += [
            "--download",
            f"/content/results:{target}",
            "--download-on-fail",
            "--timeout",
            str(TIMEOUT),
            str(parts / "colab_entry.py"),
            "--",
            "--job",
            job,
            "--study",
            STUDY,
            "--source",
            digest,
        ]
        if cmd != expected:
            raise ValueError("Unregistered command")
        print(STUDY, job, len(uploads), digest, flush=True)
        if not preview:
            os.execvpe(
                cmd[0],
                cmd,
                os.environ
                | {
                    "PYTHONUNBUFFERED": "1",
                    "COLAB_CLI_REQUEST_TIMEOUT": "120",
                    "COLAB_CLI_ASSIGN_RETRIES": "0",
                },
            )


def worker(job, study, source, root, out):
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    import hashlib

    start = time.perf_counter()
    marker = (root / "source.json").read_bytes()
    if hashlib.sha256(marker).hexdigest() != source or study != STUDY:
        raise ValueError("Changed source")
    header = json.loads(marker)
    extra = {
        p.name: hashlib.sha256((root / p.name).read_bytes()).hexdigest() for p in (HERE, TRACE)
    }
    if header != extend(header["parent"], extra, header["design"]):
        raise ValueError("Unexpected trace trainer")
    for name, digest in header["files"].items():
        path = root / name
        if path.resolve() != path or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Trace upload changed")

    import torch
    import transformers
    import v6_tone_stop_trace as trace

    gpu = trace.roll
    base = gpu.parent
    plan, cfg = gpu.configuration(root, header["parent"], gpu.STUDY)
    device = torch.cuda.get_device_name()
    base.hardware.check(header["hardware"], device, torch.cuda.is_bf16_supported())
    if (
        transformers.__version__ != VERSION
        or VERSION != plan["backbone"]["transformers"]
        or trace.QUERIES != 12
    ):
        raise ValueError("Unmatched environment or panel")
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(out)
    model = base.qa.load_model(plan["backbone"], header)
    layer, train, support = gpu.prepare(root, cfg, base.cache.tied(model).weight.device)
    if base.audit.model_hash(model) != gpu.MODEL:
        raise ValueError("Unmatched backbone")
    before = (base.stamp(model), base.stamp(layer), base.audit.model_hash(layer))
    loaded = time.perf_counter() - start
    data, audit = trace.capture(model, layer, train, support, cfg, 12)
    if (
        before != (base.stamp(model), base.stamp(layer), base.audit.model_hash(layer))
        or base.audit.model_hash(model) != gpu.MODEL
    ):
        raise ValueError("Changed frozen decoder")
    gpu.serialize(data, out / "trace.npz")
    record = {
        "job": job,
        "study": study,
        "source": source,
        "plan": header["design"],
        "hardware": header["hardware"],
        "inputs": header["files"]["inputs.json"],
        "model_sha": gpu.MODEL,
        "context_sha": gpu.ANCHOR,
        "unchanged": True,
        "context_parameters": before[2],
        "device": device,
        "parameters": sum(p.numel() for p in model.parameters()),
        "peak_bytes": torch.cuda.max_memory_allocated(),
        "outputs": {"trace.npz": base.qa.digest(out / "trace.npz")},
        "load_seconds": loaded,
        "audit": audit,
        "versions": {"torch": str(torch.__version__), "transformers": transformers.__version__},
        "seconds": time.perf_counter() - start,
    }
    with (out / "complete.json").open("x") as f:
        f.write(json.dumps(record, sort_keys=True, allow_nan=False, indent=2) + "\n")
    print(
        "captured",
        job,
        audit["paths"],
        audit["overall"]["rows"],
        audit["passed"],
        round(record["seconds"], 2),
        flush=True,
    )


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
    group.add_argument("--freeze")
    group.add_argument("--verify")
    args = parser.parse_args()
    if args.launch or args.preview:
        launch(args.preview)
        return
    record = outputs(args.freeze or args.verify)
    if args.freeze is not None:
        with REPORT.open("x") as f:
            f.write(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n")
    else:
        ps.committed(REPORT)
        if json.loads(REPORT.read_bytes()) != record:
            raise ValueError("Changed trace receipt")
    print(record["job"], record["audit"]["overall"]["rows"], record["audit"]["passed"])


if __name__ == "__main__":
    main()
