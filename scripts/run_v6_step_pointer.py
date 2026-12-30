import argparse
import importlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
import uuid

if __package__:
    from scripts import run_v6_fact_pointer as prior
else:
    import run_v6_fact_pointer as prior


HERE = Path("scripts/run_v6_step_pointer.py")
ROOT = Path("out/decode/step_pointer")
PRED = Path("experiments/decode/step_pointer/predictions.json")
RESULT = PRED.with_name("result.json")
STUDY = "step_pointer"
PROTOCOL = "cbdabaa2a74f147f3eeaa7e39708020b04c1bdee0d2413de5cc5a0c9e85e9777"
TIMEOUT = 1380
D36 = "3dd6c55b5d414c368fcb11a6571efabc"
D36_STATE = "54da71e5c09a3da16e1285ab72760d80283ca793cd2279c8fa721ba7c87c3b8d"
D36_MEASUREMENTS = "d6d130bd44eb89748b490b139dbb258cb07382a8fddfe911c1a533c09f89ff17"
ASSETS = {
    "readers.pt": prior.ASSETS["readers.pt"],
    "pointer.pt": "c95ef6e5b13c38bb53e05eb44768341a1dbf3215663157d2f0efa05e255162cb",
}
PACKETS = ("train", "seen", "extra")
FILES = {
    HERE.name: HERE,
    "v6_step_pointer.py": HERE.parent / "v6_step_pointer.py",
    **{name: path for name, path in prior.FILES.items() if name.endswith(".py") or name == "readers.pt"},
    "pointer.pt": prior.folder(D36) / "pointer.pt",
    **{k + ".npz": ROOT / (k + ".npz") for k in PACKETS},
}
OUTPUTS = {"step.pt", "measurements.npz"}
sha = prior.sha


def folder(job):
    if type(job) is not str or not re.fullmatch("[0-9a-f]{32}", job):
        raise ValueError("Expected a D38 run identifier")
    return ROOT / "runs" / job


def header(job, files, pin, baseline):
    folder(job)
    if (
        set(files) != set(FILES) or any(files[k] != v for k, v in ASSETS.items())
        or any(not re.fullmatch("[0-9a-f]{64}", v) for v in (*files.values(), pin))
        or (baseline["parameters"], baseline["tokens"], baseline["updates"]) != (36864, 44208, 256)
        or baseline["final"] != D36_STATE
    ):
        raise ValueError("Unregistered D38 source or D36 adapter")
    return {
        "job": job, "study": STUDY, "protocol": PROTOCOL, "inputs": pin, "backbone": prior.BASE,
        "transformers": prior.VERSION, "trainer": files[HERE.name], "files": files, "timeout_s": TIMEOUT,
        "adapter": baseline, "baseline_job": D36, "reader_job": prior.P43,
    }


def signature(job):
    from scripts import v6_step_pointer_inputs as inputs
    from scripts.v6_prosem import committed

    pin = inputs.frozen()
    baseline = json.loads(prior.PRED.read_bytes())
    if (
        inputs.PROTOCOL != PROTOCOL or inputs.ROOT != ROOT
        or inputs.INPUTS.parent != PRED.parent or baseline["job"] != D36
        or baseline["run"]["outputs"] != {"measurements.npz": D36_MEASUREMENTS, "pointer.pt": ASSETS["pointer.pt"]}
        or any(p.resolve() != p.absolute() for p in FILES.values())
    ):
        raise ValueError("D38 dependency mismatch")
    files = {k: committed(p) if k.endswith(".py") else sha(p) for k, p in FILES.items()}
    return header(job, files, pin, baseline["run"]["training"])


def verify(root, job, study, source):
    marker = root / "source.json"
    if study != STUDY or marker.resolve() != marker or sha(marker) != source:
        raise ValueError("Unbound D38 manifest")
    meta = json.loads(marker.read_bytes())
    expected = header(job, meta["files"], meta["inputs"], meta["adapter"])
    if marker.read_bytes() != (json.dumps(expected, indent=2, sort_keys=True, allow_nan=False) + "\n").encode():
        raise ValueError("D38 manifest changed")
    for name, pin in expected["files"].items():
        path = root / name
        if path.resolve() != path or not path.is_file() or sha(path) != pin:
            raise ValueError("Changed D38 upload")
    return expected


def packets(worker, paths):
    tables = {}
    for split in PACKETS:
        table = prior.load(paths[split + ".npz"])
        worker.validate(table, split)
        tables[split] = table
    return tables


def worker(job, study, source, root, out):
    start = time.perf_counter_ns()
    meta = verify(root, job, study, source)
    out.mkdir(exist_ok=True)
    if out.resolve() != out or any(out.iterdir()):
        raise FileExistsError("Previous or redirected D38 results")
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false",
        OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
    )
    for key in FILES:
        if key.endswith(".py") and key != HERE.name:
            module = importlib.import_module(key.removesuffix(".py").replace("/", "."))
            if Path(module.__file__).resolve() != root / key:
                raise ValueError("Shadowed D38 module")
    import numpy as np
    import run_v6_prefix_reuse as base
    import torch
    import transformers
    import v6_free_reply_fit as training
    import v6_grounded_fit as fit
    import v6_reply_reduction as audit
    import v6_step_pointer as step

    device = torch.cuda.get_device_name()
    if (
        not re.fullmatch(prior.T4, device) or transformers.__version__ != prior.VERSION
        or any(sha(Path(transformers.__file__).parent / name) != pin for name, pin in base.RUNTIME.items())
        or base.BASE != prior.BASE or tuple(base.MODEL["stops"]) != step.old.STOPS
    ):
        raise ValueError("Unexpected D38 T4 runtime")
    tables = packets(step, {name: root / name for name in FILES})
    before = time.perf_counter_ns()
    previous = torch.load(root / "pointer.pt", map_location="cpu", weights_only=True)
    if training.fingerprint(previous) != D36_STATE:
        raise ValueError("Incorrect D36 state")
    readers = fit.restore(torch.load(root / "readers.pt", map_location="cpu", weights_only=True), "cuda")
    lm = base.load_model()
    if audit.model_hash(lm) != prior.BASE:
        raise ValueError("Wrong frozen backbone")
    load_ns = time.perf_counter_ns() - before
    print("loaded", job, load_ns, flush=True)
    raw, stats, metrics = step.run(lm, readers, previous, meta["adapter"], tables, out / "step.pt")
    if audit.model_hash(lm) != prior.BASE:
        raise ValueError("Changed frozen backbone")
    step.check(tables, raw, stats, metrics, meta["adapter"])
    with (out / "measurements.npz").open("xb") as handle:
        np.savez(handle, **raw)
    record = {
        "job": job, "study": STUDY, "source": source, "backbone": prior.BASE,
        "device": device, "torch": str(torch.__version__), "transformers": prior.VERSION,
        "numpy": str(np.__version__), "metrics": metrics, "training": stats,
        "outputs": {name: sha(out / name) for name in OUTPUTS},
        "load_ns": load_ns, "peak_bytes": torch.cuda.max_memory_allocated(),
        "elapsed_ns": time.perf_counter_ns() - start,
    }
    base.write(out / "complete.json", record)
    print("complete", job, record["elapsed_ns"], flush=True)


def baseline_match(seen):
    import numpy as np
    from scripts import v6_fact_pointer as number

    path = prior.folder(D36) / "measurements.npz"
    if path.resolve() != path.absolute() or sha(path) != D36_MEASUREMENTS:
        raise ValueError("Original D36 predictions unavailable")
    with np.load(path, allow_pickle=False) as saved:
        original = saved["paths"][number.ARMS.index("pointer")]
    if original.dtype != np.int64 or original.shape != seen.shape or seen.shape != (64, 48):
        raise ValueError("Invalid D36 comparison")
    same = seen == original
    return {
        "rows": 64, "exact": int(same.all(1).sum()), "differences_including_padding": int((~same).sum()),
        "original_sha": number.digest(original), "replay_sha": number.digest(seen),
    }


def replay(job):
    from scripts import run_v6_prefix_reuse as base
    from scripts import v6_step_pointer as step

    root = folder(job)
    if (
        root.resolve() != root.absolute()
        or {p.name for p in root.iterdir()} != OUTPUTS | {"source.json", "complete.json"}
        or any(p.is_symlink() or not p.is_file() for p in root.iterdir())
    ):
        raise ValueError("Unexpected D38 run directory")
    source = root / "source.json"
    complete = root / "complete.json"
    meta = signature(job)
    if source.read_bytes() != base.encode(meta):
        raise ValueError("Unbound D38 input or adapter")
    record = json.loads(complete.read_bytes())
    if (
        set(record) != {
            "job", "study", "source", "device", "backbone", "torch", "transformers", "numpy",
            "metrics", "training", "load_ns", "peak_bytes", "elapsed_ns", "outputs",
        }
        or complete.read_bytes() != base.encode(record) or record["job"] != job or record["study"] != STUDY
        or record["source"] != sha(source) or record["backbone"] != prior.BASE
        or record["transformers"] != prior.VERSION or not re.fullmatch(prior.T4, record["device"])
        or any(not re.fullmatch(r"\d+\.\d+\.\d+[A-Za-z0-9.+_-]{0,48}", record[k]) for k in ("torch", "numpy"))
        or record["outputs"] != {name: sha(root / name) for name in OUTPUTS}
        or any(type(record[k]) is not int or record[k] <= 0 for k in ("load_ns", "peak_bytes", "elapsed_ns"))
        or record["peak_bytes"] >= 16 * 2**30 or record["elapsed_ns"] > TIMEOUT * 10**9
    ):
        raise ValueError("Invalid D38 worker receipt")
    tables = packets(step, FILES)
    output = prior.load(root / "measurements.npz")
    metrics = record["metrics"]
    summary = step.check(tables, output, record["training"], metrics, meta["adapter"])
    summary["D36_path_replay"] = baseline_match(output["seen_paths"][0])
    previous = json.loads(prior.PRED.read_bytes())["summary"]["fit"]
    summary["extra_fit_prompt_tokens"] = summary["fit"]["prompt_tokens"] - previous["prompt_tokens"]
    if record["load_ns"] + sum(metrics[k] for k in step.PHASES) > record["elapsed_ns"]:
        raise ValueError("Impossible D38 elapsed time")
    return {
        "study": "D38", "job": job, "protocol": PROTOCOL, "inputs": meta["inputs"],
        "complete_sha": sha(complete), "run": record, "summary": summary,
    }, output, tables


def launch(preview):
    from scripts import v6_frozen_job as remote
    from scripts.v6_study_job import execute

    runs = ROOT / "runs"
    if not preview and (
        PRED.exists() or RESULT.exists() or runs.is_symlink() or (runs.exists() and any(runs.iterdir()))
    ):
        raise FileExistsError("D38 attempt already registered")
    job = uuid.uuid4().hex
    meta = signature(job)
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory) / "source"
        work.mkdir()
        target = Path(directory) / "preview" if preview else folder(job)
        cmd = remote.stage(work, target, "steppointer", job, HERE, FILES, meta, prior.VERSION, TIMEOUT)
        source = sha(target / "source.json")
        verify(work.resolve(), job, STUDY, source)
        uploads = [
            arg for name in sorted({"source.json"} | {Path(k).parts[0] for k in FILES})
            for arg in ("--upload", f"{work / name}:/content/{name}")
        ]
        if cmd != [
            "colab-pool", "run", "--account", "auto", "--gpu", "T4", "--session", "steppointer-" + job[:8],
            "--pip", "transformers==" + prior.VERSION, *uploads,
            "--download", f"/content/results:{target}", "--download-on-fail", "--timeout", str(TIMEOUT),
            str(work / "colab_entry.py"), "--", "--job", job, "--study", STUDY, "--source", source,
        ]:
            raise ValueError("Unexpected D38 launch command")
        print("preview" if preview else "launch", job, source, len(uploads) // 2, flush=True)
        if not preview:
            execute(cmd)
            print("validated", job, replay(job)[0]["complete_sha"], flush=True)


def freeze(job):
    from scripts.run_v6_prefix_reuse import write

    if PRED.resolve() != PRED.absolute() or PRED.exists() or RESULT.exists():
        raise FileExistsError("Previous or redirected D38 predictions")
    proof, _, _ = replay(job)
    write(PRED, proof)
    print("frozen", job, sha(PRED))


def score(verify_result):
    from scripts.run_v6_prefix_reuse import encode, write
    from scripts.v6_step_pointer_report import grade
    from scripts.v6_prosem import committed

    if PRED.resolve() != PRED.absolute() or RESULT.resolve() != RESULT.absolute():
        raise ValueError("Redirected D38 scores")
    if verify_result:
        committed(RESULT)
    elif RESULT.exists():
        raise FileExistsError("Previous D38 grade")
    result = grade()
    if not verify_result:
        write(RESULT, result)
    if RESULT.read_bytes() != encode(result):
        raise ValueError("D38 grade replay changed")
    print("verified" if verify_result else "scored", result["job"], sha(RESULT), result["screen"])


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
        from scripts.v6_step_pointer_inputs import INPUTS, prepare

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
