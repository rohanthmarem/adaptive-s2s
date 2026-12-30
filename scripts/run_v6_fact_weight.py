import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
import uuid


HERE = Path("scripts/run_v6_fact_weight.py")
ROOT = Path("out/decode/fact_weight")
PLAN = Path("experiments/decode/fact_weight/plan.json")
INPUTS = PLAN.with_name("inputs.json")
PRED = PLAN.with_name("predictions.json")
RESULT = PLAN.with_name("result.json")
PROTOCOL = "22c111eac79ba32e9cbb33155aa81e03d1801c63c6a8787b71e8e09d321ac407"
STUDY = "fact_weight"
TIMEOUT = 1500
T4 = r"(?:NVIDIA )?(?:Tesla )?T4"
VERSION = "5.27.1"
BASE = "e65b8cf77b76236bbe3b9e3c3e7c8826e849798ea4c46fff9d82e3a5d3cfdf6d"
P43 = "fc011d2d471743019fb3332501b6ad80"
READERS = "0ab78ea61f42c17c24fa3a541aacdc2255613a3b1f633489f5f34248e5015aa2"
OUTPUTS = {"uniform.pt", "weighted.pt", "measurements.npz"}
SPLITS = ("train", "probe")


def packet(name):
    if name not in SPLITS:
        raise ValueError("Unexpected D41 inputs")
    return ROOT / (name + ".npz")


FILES = {
    HERE.name: HERE,
    **{k: HERE.parent / k for k in (
        "run_v6_prefix_reuse.py", "v6_fact_weight.py", "v6_fact_pointer.py", "v6_step_pointer.py",
        "v6_reply_reduction.py", "v6_grounded_fit.py", "v6_grounded_extract.py",
        "v6_free_reply_fit.py", "v6_free_reply_decode.py",
    )},
    **{f"inkling_duplex/{k}.py": Path(f"src/inkling_duplex/{k}.py")
       for k in ("grounded", "reversal", "reply_lora", "tone_attention")},
    "readers.pt": Path("out/encoder_v6/grounded/runs") / P43 / "readers.pt",
    **{k + ".npz": packet(k) for k in SPLITS},
}


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def folder(job):
    if type(job) is not str or not re.fullmatch("[0-9a-f]{32}", job):
        raise ValueError("Invalid D41 job")
    return ROOT / "runs" / job


def header(job, files, pin):
    folder(job)
    if (
        set(files) != set(FILES) or files["readers.pt"] != READERS
        or any(not re.fullmatch("[0-9a-f]{64}", value) for value in (*files.values(), pin))
    ):
        raise ValueError("Forbidden D41 upload or changed P43 readers")
    return {
        "study": STUDY, "job": job, "protocol": PROTOCOL, "inputs": pin,
        "transformers": VERSION, "timeout_s": TIMEOUT, "backbone": BASE,
        "trainer": files[HERE.name], "files": files, "reader_job": P43,
    }


def signature(job):
    from scripts import v6_fact_weight_inputs as inputs
    from scripts.v6_prosem import committed

    pin = inputs.frozen()
    if any(path.resolve() != path.absolute() for path in FILES.values()):
        raise ValueError("Redirected D41 input")
    files = {k: committed(p) if k.endswith(".py") else sha(p) for k, p in FILES.items()}
    return header(job, files, pin)


def verify(root, job, study, source):
    marker = root / "source.json"
    if study != STUDY or marker.resolve() != marker or sha(marker) != source:
        raise ValueError("Unbound D41 upload")
    meta = json.loads(marker.read_bytes())
    expected = header(job, meta["files"], meta["inputs"])
    if marker.read_bytes() != (json.dumps(expected, indent=2, sort_keys=True, allow_nan=False) + "\n").encode():
        raise ValueError("D41 manifest changed")
    for name, pin in expected["files"].items():
        path = root / name
        if path.resolve() != path or not path.is_file() or sha(path) != pin:
            raise ValueError("Changed D41 upload")
    return meta


def load(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as archive:
        if len(set(archive.files)) != len(archive.files):
            raise ValueError("Repeated D41 field")
        return dict(archive)


def worker(job, study, source, root, out):
    start = time.perf_counter_ns()
    verify(root, job, study, source)
    out.mkdir(exist_ok=True)
    if out.resolve() != out or any(out.iterdir()):
        raise FileExistsError("D41 output directory reused or redirected")
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false",
        OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
    )
    for key in FILES:
        if key.endswith(".py") and key != HERE.name:
            module = importlib.import_module(key.removesuffix(".py").replace("/", "."))
            if Path(module.__file__).resolve() != root / key:
                raise ValueError("Shadowed D41 worker module")
    import numpy as np
    import run_v6_prefix_reuse as base
    import torch
    import transformers
    import v6_fact_weight as study_worker
    import v6_grounded_fit as fit
    import v6_reply_reduction as audit

    device = torch.cuda.get_device_name()
    if (
        not re.fullmatch(T4, device) or transformers.__version__ != VERSION or base.BASE != BASE
        or tuple(base.MODEL["stops"]) != study_worker.old.STOPS
        or any(sha(Path(transformers.__file__).parent / name) != pin for name, pin in base.RUNTIME.items())
    ):
        raise ValueError("Unexpected D41 T4, decoder or runtime")
    tables = {name: load(root / (name + ".npz")) for name in SPLITS}
    study_worker.packets(tables)
    before = time.perf_counter_ns()
    readers = fit.restore(torch.load(root / "readers.pt", map_location="cpu", weights_only=True), "cuda")
    lm = base.load_model()
    if audit.model_hash(lm) != BASE:
        raise ValueError("Unexpected frozen Qwen weights")
    torch.cuda.synchronize()
    load_ns = time.perf_counter_ns() - before
    initial_peak = torch.cuda.max_memory_allocated()
    print("loaded", job, load_ns, flush=True)
    arrays, stats, metrics = study_worker.run(lm, readers, tables, out)
    with (out / "measurements.npz").open("xb") as handle:
        np.savez(handle, **arrays)
    if audit.model_hash(lm) != BASE:
        raise ValueError("Backbone changed during D41")
    study_worker.check(tables, arrays, stats, metrics, BASE)
    peaks = [v for k, v in metrics.items() if k.endswith("_bytes")]
    record = {
        "job": job, "study": STUDY, "source": source, "backbone": BASE,
        "device": device, "torch": str(torch.__version__), "transformers": VERSION,
        "numpy": str(np.__version__), "metrics": metrics, "training": stats,
        "outputs": {name: sha(out / name) for name in OUTPUTS},
        "load_ns": load_ns, "peak_bytes": max(initial_peak, torch.cuda.max_memory_allocated(), *peaks),
        "elapsed_ns": time.perf_counter_ns() - start,
    }
    base.write(out / "complete.json", record)
    print("complete", job, record["elapsed_ns"], flush=True)


def replay(job):
    from scripts import run_v6_prefix_reuse as base
    from scripts import v6_fact_weight as study_worker

    root = folder(job)
    if (
        root.resolve() != root.absolute()
        or {p.name for p in root.iterdir()} != OUTPUTS | {"source.json", "complete.json"}
        or any(p.is_symlink() or not p.is_file() for p in root.iterdir())
    ):
        raise ValueError("Unexpected D41 outputs")
    source = root / "source.json"
    complete = root / "complete.json"
    meta = signature(job)
    if source.read_bytes() != base.encode(meta):
        raise ValueError("Unbound D41 sources or packet")
    record = json.loads(complete.read_bytes())
    if (
        set(record) != {
            "job", "study", "source", "device", "backbone", "torch", "transformers", "numpy",
            "metrics", "training", "load_ns", "peak_bytes", "elapsed_ns", "outputs",
        }
        or complete.read_bytes() != base.encode(record) or record["job"] != job or record["study"] != STUDY
        or record["source"] != sha(source) or record["backbone"] != BASE
        or record["transformers"] != VERSION or not re.fullmatch(T4, record["device"])
        or any(not re.fullmatch(r"\d+\.\d+\.\d+[A-Za-z0-9.+_-]{0,48}", record[k]) for k in ("torch", "numpy"))
        or record["outputs"] != {name: sha(root / name) for name in OUTPUTS}
        or any(type(record[k]) is not int or record[k] <= 0 for k in ("load_ns", "peak_bytes", "elapsed_ns"))
        or record["peak_bytes"] >= 16 * 2**30 or record["elapsed_ns"] > TIMEOUT * 10**9
    ):
        raise ValueError("Invalid D41 worker receipt")
    tables = {name: load(packet(name)) for name in SPLITS}
    arrays = load(root / "measurements.npz")
    summary = study_worker.check(tables, arrays, record["training"], record["metrics"], BASE)
    if (
        record["load_ns"] + summary["accounted_ns"] > record["elapsed_ns"]
        or any(v > record["peak_bytes"] for k, v in record["metrics"].items() if k.endswith("_bytes"))
    ):
        raise ValueError("Inconsistent D41 work or peak memory")
    return {
        "study": "D41", "job": job, "protocol": PROTOCOL, "inputs": meta["inputs"],
        "complete_sha": sha(complete), "run": record, "summary": summary,
    }, arrays


def launch(preview):
    from scripts import v6_frozen_job as remote
    from scripts.v6_study_job import execute

    runs = ROOT / "runs"
    if not preview and (
        PRED.exists() or RESULT.exists() or runs.is_symlink() or (runs.exists() and any(runs.iterdir()))
    ):
        raise FileExistsError("D41 attempt already registered")
    job = uuid.uuid4().hex
    meta = signature(job)
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory) / "source"
        work.mkdir()
        target = Path(directory) / "preview" if preview else folder(job)
        cmd = remote.stage(work, target, "factweight", job, HERE, FILES, meta, VERSION, TIMEOUT)
        source = sha(target / "source.json")
        verify(work.resolve(), job, STUDY, source)
        uploads = [
            arg for name in sorted({"source.json"} | {Path(k).parts[0] for k in FILES})
            for arg in ("--upload", f"{work / name}:/content/{name}")
        ]
        if cmd != [
            "colab-pool", "run", "--account", "auto", "--gpu", "T4", "--session", "factweight-" + job[:8],
            "--pip", "transformers==" + VERSION, *uploads,
            "--download", f"/content/results:{target}", "--download-on-fail", "--timeout", str(TIMEOUT),
            str(work / "colab_entry.py"), "--", "--job", job, "--study", STUDY, "--source", source,
        ]:
            raise ValueError("Unexpected D41 launch command")
        print("preview" if preview else "launch", job, source, len(uploads) // 2, flush=True)
        if not preview:
            execute(cmd)
            print("validated", job, replay(job)[0]["complete_sha"], flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    if not __package__:
        for name in ("job", "study", "source"):
            parser.add_argument("--" + name, required=True)
        args = parser.parse_args(argv)
        return worker(args.job, args.study, args.source, Path("/content"), Path("/content/results"))
    modes = parser.add_mutually_exclusive_group(required=True)
    for name in ("prepare", "verify-inputs", "preview", "launch", "grade", "verify", "audit"):
        modes.add_argument("--" + name, action="store_true")
    modes.add_argument("--freeze")
    args = parser.parse_args(argv)
    if args.prepare or args.verify_inputs:
        from scripts import v6_fact_weight_inputs as inputs

        proof = inputs.prepare(args.prepare)
        print("inputs", sha(INPUTS), proof["overlap"], flush=True)
    elif args.preview or args.launch:
        launch(args.preview)
    elif args.freeze is not None:
        from scripts.run_v6_prefix_reuse import write

        if PRED.resolve() != PRED.absolute() or PRED.exists() or RESULT.exists():
            raise FileExistsError("Previous or redirected D41 predictions")
        proof, _ = replay(args.freeze)
        write(PRED, proof)
        print("frozen", args.freeze, sha(PRED))
    elif args.audit:
        from scripts.v6_fact_weight_report import audit

        audit()
    else:
        from scripts.v6_fact_weight_report import grade

        grade(args.verify)


if __name__ == "__main__":
    main()
