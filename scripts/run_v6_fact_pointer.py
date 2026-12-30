import argparse
import hashlib
import json
import os
import re
import tempfile
import time
import uuid
from pathlib import Path


HERE = Path("scripts/run_v6_fact_pointer.py")
ROOT = Path("out/decode/fact_pointer")
PRED = Path("experiments/decode/fact_pointer/predictions.json")
RESULT = PRED.with_name("result.json")
PROTOCOL = "838212a8d0961576a85dd0befb7bea0ed121c857e9e6a526caf73a07b0e4a09f"
STUDY = "fact_pointer"
TIMEOUT = 1200
VERSION = "5.27.1"
BASE = "e65b8cf77b76236bbe3b9e3c3e7c8826e849798ea4c46fff9d82e3a5d3cfdf6d"
LOADER = "run_v6_prefix_reuse.py"
P46 = "ab8b80b896964dd4ad8ee9831b08b634"
P43 = "fc011d2d471743019fb3332501b6ad80"
ASSETS = {
    "readers.pt": "0ab78ea61f42c17c24fa3a541aacdc2255613a3b1f633489f5f34248e5015aa2",
    "hinted.pt": "995b6dea73d79d15746cd771afa6a2e0688a1af49fa8b5816213e00a10845437",
}
FILES = {
    HERE.name: HERE,
    **{k: HERE.parent / k for k in (
        LOADER, "v6_fact_pointer.py", "v6_reply_reduction.py", "v6_grounded_fit.py",
        "v6_grounded_extract.py", "v6_free_reply_fit.py", "v6_free_reply_decode.py",
    )},
    **{f"inkling_duplex/{k}.py": Path(f"src/inkling_duplex/{k}.py")
       for k in ("grounded", "reversal", "reply_lora", "tone_attention")},
    "readers.pt": Path("out/encoder_v6/grounded/runs") / P43 / "readers.pt",
    "hinted.pt": Path("out/encoder_v6/free_reply/runs") / P46 / "hinted.pt",
    "train.npz": ROOT / "train.npz",
    "dev.npz": ROOT / "dev.npz",
}
OUTPUTS = {"pointer.pt", "measurements.npz"}
T4 = r"(?:NVIDIA )?(?:Tesla )?T4"


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def folder(job):
    if type(job) is not str or not re.fullmatch("[0-9a-f]{32}", job):
        raise ValueError("Expected one D36 job")
    return ROOT / "runs" / job


def header(job, files, pin, baseline):
    folder(job)
    if (
        set(files) != set(FILES) or any(files[k] != v for k, v in ASSETS.items())
        or any(not re.fullmatch("[0-9a-f]{64}", v) for v in (*files.values(), pin))
        or (baseline["parameters"], baseline["tokens"], baseline["updates"]) != (36864, 44208, 256)
    ):
        raise ValueError("Unregistered D36 source")
    return {
        "job": job, "study": STUDY, "protocol": PROTOCOL, "inputs": pin, "backbone": BASE,
        "transformers": VERSION, "trainer": files[HERE.name], "files": files, "timeout_s": TIMEOUT,
        "adapter": baseline, "baseline_job": P46, "reader_job": P43,
    }


def signature(job):
    from scripts import run_v6_free_reply as old
    from scripts import v6_fact_pointer_inputs as inputs
    from scripts.v6_prosem import committed

    pin = inputs.frozen()
    previous = json.loads(old.PRED.read_bytes())
    if (
        old.folder(P46) / "hinted.pt" != FILES["hinted.pt"]
        or old.FILES["readers.pt"] != FILES["readers.pt"]
        or old.BASE != BASE or previous["job"] != P46
        or previous["record"]["outputs"]["hinted.pt"] != ASSETS["hinted.pt"]
        or inputs.PROTOCOL != PROTOCOL or inputs.ROOT != ROOT
    ):
        raise ValueError("Wrong D36 dependencies")
    if any(path.resolve() != path.absolute() for path in FILES.values()):
        raise ValueError("Redirected D36 asset")
    files = {k: committed(v) if k.endswith(".py") else sha(v) for k, v in FILES.items()}
    return header(job, files, pin, previous["record"]["training"]["hinted"])


def verify(root, job, study, source):
    marker = root / "source.json"
    if study != STUDY or marker.resolve() != marker or sha(marker) != source:
        raise ValueError("Unbound D36 manifest")
    meta = json.loads(marker.read_bytes())
    expected = header(job, meta["files"], meta["inputs"], meta["adapter"])
    raw = (json.dumps(expected, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if marker.read_bytes() != raw:
        raise ValueError("Inconsistent D36 identity")
    for key, digest in expected["files"].items():
        path = root / key
        if path.resolve() != path or not path.is_file() or sha(path) != digest:
            raise ValueError(f"D36 source mismatch {key}")
    return expected


def load(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as archive:
        if len(set(archive.files)) != len(archive.files):
            raise ValueError("Repeated numeric field")
        return dict(archive)


def worker(job, study, source, root, out):
    start = time.perf_counter_ns()
    meta = verify(root, job, study, source)
    out.mkdir(exist_ok=True)
    if out.resolve() != out or any(out.iterdir()):
        raise FileExistsError("Previous or redirected D36 results")
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false",
        OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
    )
    import importlib

    for key in FILES:
        if key.endswith(".py") and key != HERE.name:
            module = importlib.import_module(key.removesuffix(".py").replace("/", "."))
            if Path(module.__file__).resolve() != root / key:
                raise ValueError("Shadowed D36 module")
    import numpy as np
    import run_v6_prefix_reuse as base
    import torch
    import transformers
    import v6_fact_pointer as pointer
    import v6_free_reply_fit as training
    import v6_grounded_fit as fit
    import v6_reply_reduction as audit

    device = torch.cuda.get_device_name()
    if (
        not re.fullmatch(T4, device) or transformers.__version__ != VERSION
        or any(sha(Path(transformers.__file__).parent / name) != pin for name, pin in base.RUNTIME.items())
        or base.BASE != BASE or tuple(base.MODEL["stops"]) != pointer.STOPS
    ):
        raise ValueError("Unexpected T4 runtime")
    train, dev = (load(root / f"{split}.npz") for split in ("train", "dev"))
    pointer.validate(train, "train")
    pointer.validate(dev, "dev")
    before = time.perf_counter_ns()
    old = torch.load(root / "hinted.pt", map_location="cpu", weights_only=True)
    if training.fingerprint(old) != meta["adapter"]["final"]:
        raise ValueError("Wrong P46 adapter")
    readers = fit.restore(torch.load(root / "readers.pt", map_location="cpu", weights_only=True), "cuda")
    lm = base.load_model()
    if audit.model_hash(lm) != BASE:
        raise ValueError("Original base fingerprint required")
    load_ns = time.perf_counter_ns() - before
    print("loaded", job, load_ns, flush=True)
    raw, stats, metrics = pointer.run(lm, readers, old, meta["adapter"], train, dev, out / "pointer.pt")
    if audit.model_hash(lm) != BASE:
        raise ValueError("Updated frozen backbone")
    pointer.check(train, dev, raw, stats, metrics, meta["adapter"])
    with (out / "measurements.npz").open("xb") as handle:
        np.savez(handle, **raw)
    record = {
        "job": job, "study": STUDY, "source": source, "backbone": BASE,
        "device": device, "torch": str(torch.__version__), "transformers": VERSION,
        "numpy": str(np.__version__), "metrics": metrics, "training": stats,
        "outputs": {name: sha(out / name) for name in OUTPUTS},
        "load_ns": load_ns, "peak_bytes": torch.cuda.max_memory_allocated(),
        "elapsed_ns": time.perf_counter_ns() - start,
    }
    base.write(out / "complete.json", record)
    print("complete", job, record["elapsed_ns"], flush=True)


def replay(job):
    import numpy as np

    from scripts import run_v6_prefix_reuse as base
    from scripts import v6_fact_pointer as pointer
    from scripts import v6_free_reply_inputs as old

    root = folder(job)
    names = OUTPUTS | {"source.json", "complete.json"}
    if (
        root.resolve() != root.absolute() or {p.name for p in root.iterdir()} != names
        or any(p.is_symlink() or not p.is_file() for p in root.iterdir())
    ):
        raise ValueError("Unexpected D36 result directory")
    source = root / "source.json"
    complete = root / "complete.json"
    meta = signature(job)
    if source.read_bytes() != base.encode(meta):
        raise ValueError("Unbound D36 input or adapter")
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
        raise ValueError("Invalid D36 worker receipt")
    train, dev = (load(FILES[split + ".npz"]) for split in ("train", "dev"))
    pointer.validate(train, "train")
    pointer.validate(dev, "dev")
    output = load(root / "measurements.npz")
    metrics = record["metrics"]
    summary = pointer.check(train, dev, output, record["training"], metrics, meta["adapter"])
    with np.load(old.WORK / "train.npz", allow_pickle=False) as archive:
        direct, permission = archive["direct"], archive["permission"]
    prior_rows = np.where(pointer.routes(output, "train")[1][:, None], permission, direct)
    prior = pointer.teacher_cost(prior_rows, train["targets"], output["orders"])
    summary["p46_fit_same_reader"] = prior | {
        "lengths_routing_invariant": bool(np.array_equal(pointer.lengths(direct), pointer.lengths(permission))),
    }
    summary["extra_fit_prompt_tokens"] = summary["fit"]["prompt_tokens"] - prior["prompt_tokens"]
    if record["load_ns"] + sum(metrics[k] for k in pointer.PHASES) > record["elapsed_ns"]:
        raise ValueError("Impossible execution time")
    return {
        "study": "D36", "job": job, "protocol": PROTOCOL, "inputs": meta["inputs"],
        "complete_sha": sha(complete), "run": record, "summary": summary,
    }, output


def launch(preview):
    from scripts import v6_frozen_job as remote
    from scripts.v6_study_job import execute

    runs = ROOT / "runs"
    if not preview and (
        PRED.exists() or RESULT.exists() or runs.is_symlink() or (runs.exists() and any(runs.iterdir()))
    ):
        raise FileExistsError("D36 attempt already registered")
    job = uuid.uuid4().hex
    meta = signature(job)
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory) / "source"
        work.mkdir()
        target = Path(directory) / "preview" if preview else folder(job)
        cmd = remote.stage(
            work, target, "factpointer", job, HERE, FILES, meta, VERSION, TIMEOUT,
        )
        source = sha(target / "source.json")
        verify(work.resolve(), job, STUDY, source)
        uploads = [
            arg for name in sorted({"source.json"} | {Path(k).parts[0] for k in FILES})
            for arg in ("--upload", f"{work / name}:/content/{name}")
        ]
        if cmd != [
            "colab-pool", "run", "--account", "auto", "--gpu", "T4", "--session", "factpointer-" + job[:8],
            "--pip", "transformers==" + VERSION, *uploads,
            "--download", f"/content/results:{target}", "--download-on-fail", "--timeout", str(TIMEOUT),
            str(work / "colab_entry.py"), "--", "--job", job, "--study", STUDY, "--source", source,
        ]:
            raise ValueError("Unexpected D36 launch command")
        print("preview" if preview else "launch", job, source, len(uploads) // 2, flush=True)
        if not preview:
            execute(cmd)
            print("validated", job, replay(job)[0]["complete_sha"], flush=True)


def freeze(job):
    from scripts.run_v6_prefix_reuse import write

    if PRED.resolve() != PRED.absolute() or PRED.exists() or RESULT.exists():
        raise FileExistsError("Previous or redirected D36 predictions")
    proof, _ = replay(job)
    write(PRED, proof)
    print("frozen", job, sha(PRED))


def score(verify_result):
    from scripts.run_v6_prefix_reuse import encode, write
    from scripts.v6_fact_pointer_report import grade
    from scripts.v6_prosem import committed

    if PRED.resolve() != PRED.absolute() or RESULT.resolve() != RESULT.absolute():
        raise ValueError("Redirected D36 scores")
    if verify_result:
        committed(RESULT)
    elif RESULT.exists():
        raise FileExistsError("Previous D36 grade")
    result = grade()
    if not verify_result:
        write(RESULT, result)
    if RESULT.read_bytes() != encode(result):
        raise ValueError("D36 grade replay changed")
    print("verified" if verify_result else "scored", result["job"], sha(RESULT), result["assessment"]["primary"])


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    if not __package__:
        for name in ("job", "study", "source"):
            parser.add_argument("--" + name, required=True)
        args = parser.parse_args(argv)
        return worker(args.job, args.study, args.source, Path("/content"), Path("/content/results"))
    modes = parser.add_mutually_exclusive_group(required=True)
    for name in ("prepare", "verify-inputs", "preview", "launch", "score", "verify"):
        modes.add_argument("--" + name, action="store_true")
    modes.add_argument("--freeze")
    args = parser.parse_args(argv)
    if args.prepare or args.verify_inputs:
        from scripts.v6_fact_pointer_inputs import INPUTS, prepare

        proof = prepare(build=args.prepare)
        print("prepared" if args.prepare else "verified", sha(INPUTS), proof["tables"])
    elif args.freeze is not None:
        freeze(args.freeze)
    elif args.verify or args.score:
        score(args.verify)
    else:
        launch(args.preview)


if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    main()
