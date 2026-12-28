import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

if __package__:
    from scripts import v6_reply_lora_gpu as tuning
else:
    import v6_reply_lora_gpu as tuning

audit = tuning.audit
gpu = tuning.gpu

FIELDS = ("training", "validation", "scores", "weights", "epoch", "replay_error")


def trial(model, train, dev, cfg, options, root, arm="paired"):
    if arm != "paired" or cfg["epochs"] != 4:
        raise ValueError("Only the original four paired epochs are eligible")
    baseline = audit.model_hash(model)
    with TemporaryDirectory(dir=root) as scratch:
        path = Path(scratch) / "paired.pt"
        scores, stats = tuning.fit(model, train, dev, arm, cfg, options, path)
        restored = tuning.Joint.restore(model, options, path)
        weights = audit.hash_tensors(restored.state_dict().items())
    if audit.model_hash(model) != baseline or any(t.grad is not None for t in model.parameters()):
        raise ValueError("Changed frozen backbone")
    return {key: stats[key] for key in ("training", "validation", "epoch", "replay_error")} | {
        "updates": math.ceil(len(train["pairs"]) / cfg["batch_pairs"]) * cfg["epochs"],
        "shape": list(scores.shape),
        "scores": [hashlib.sha256(x.tobytes()).hexdigest() for x in scores],
        "weights": weights,
        "body": baseline,
    }


def compare(records, plan):
    if (
        len(records) != plan["replicates"]
        or len(records) != 2
        or plan["arm"] != "paired"
        or plan["partitions"] != ["train", "val"]
    ):
        raise ValueError("Wrong conditions for full training replay")
    epochs = plan["epochs"]
    n = math.ceil(plan["train_pairs"] / plan["batch_pairs"]) * epochs
    for row in records:
        if (
            row["updates"] != n
            or row["shape"] != [epochs, plan["val_pairs"] * 4]
            or any(len(row[k]) != epochs for k in ("training", "validation", "scores"))
            or not all(
                math.isfinite(x) and x >= 0 for k in ("training", "validation") for x in row[k]
            )
            or row["epoch"] != 1 + row["validation"].index(min(row["validation"]))
            or not 0 <= row["replay_error"] <= 0.005
            or not all(
                re.fullmatch("[a-f0-9]{64}", v)
                for v in (*row["scores"], row["body"], row["weights"])
            )
        ):
            raise ValueError("Incomplete or inconsistent replica")
    a, b = records
    if a["body"] != b["body"]:
        raise ValueError("Different frozen backbones")
    fields = {k: a[k] == b[k] for k in FIELDS}
    first = next(
        (
            i + 1
            for i in range(epochs)
            if any(a[k][i] != b[k][i] for k in ("training", "validation", "scores"))
        ),
        None,
    )
    return {
        "matched": fields,
        "exact": all(fields.values()),
        "first_mismatch": first,
        "updates_each": n,
    }


def prepare(root, source):
    mark = root / "source.json"
    if gpu.qa.digest(mark) != source:
        raise ValueError("Changed source receipt")
    signature = json.loads(mark.read_bytes())
    files = signature["files"]
    settings = signature["settings"]
    cfg = settings["cfg"]
    p = settings["protocol"]
    parts = ("train", "val")
    keys = ("language", "small")
    if (
        signature["study"] != "reply_repeat"
        or p["partitions"] != list(parts)
        or p["replicates"] != 2
        or p["arm"] != "paired"
        or p["workspace"] != ":4096:8"
        or any(cfg[k] != p[k] for k in ("epochs", "seed", "batch_pairs", "micro_pairs"))
        or set(settings["rows"]) != set(parts)
        or {name for name in files if not name.endswith(".py")}
        != {f"{part}_{k}.npz" for part in parts for k in keys}
        or any(
            Path(name).is_absolute()
            or ".." in Path(name).parts
            or gpu.qa.digest(root / name) != sha
            for name, sha in files.items()
        )
    ):
        raise ValueError("Only registered train and dev files are allowed")
    splits = {}
    plan = {
        "frozen": cfg,
        "cohort": settings["reference"],
        "widths": {"small": 320},
        "studies": {"small": ["paired"]},
    }
    for part in parts:
        records = settings["rows"][part]
        if set(records) != set(keys) or any(
            row["file"] != f"{part}_{k}.npz" or files[row["file"]] != row["sha"]
            for k, row in records.items()
        ):
            raise ValueError("Unexpected partition identity")
        data = gpu.loaded(root, part, "small", {"inputs": {part: {"data": records}}}, plan)
        if len(data["pairs"]) != p[part + "_pairs"]:
            raise ValueError("Wrong cohort size")
        splits[part] = data
    return splits, settings


def replica(root, source):
    torch.use_deterministic_algorithms(True)
    import transformers

    splits, c = prepare(root, source)
    plan = c["protocol"]
    sw = plan["software"]
    name = torch.cuda.get_device_name()
    if (
        sw["device"] not in name.split()
        or str(torch.__version__) != sw["torch"]
        or transformers.__version__ != sw["transformers"]
        or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != plan["workspace"]
    ):
        raise ValueError("Different deterministic runtime")
    model = gpu.qa.load_model(c["cfg"], {"tokenizer": {"config.json": c["config"]}})
    if audit.model_hash(model) != plan["body"]:
        raise ValueError("Unexpected frozen backbone")
    joint, _ = tuning.prepare(model, splits["train"], "paired", c["cfg"], c["options"])
    if audit.hash_tensors(joint.bridge.state_dict().items()) != plan["bridge"]:
        raise ValueError("Unexpected initialized bridge")
    del joint
    result = trial(model, splits["train"], splits["val"], c["cfg"], c["options"], root)
    return result | {
        "device": name,
        "software": sw,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "bytes": torch.cuda.max_memory_allocated(),
    }


def run(job, source, root, out):
    start = time.perf_counter()
    _, settings = prepare(root, source)
    plan = settings["protocol"]
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Expected empty results")
    records = []
    for i in range(plan["replicates"]):
        env = os.environ | {"CUBLAS_WORKSPACE_CONFIG": plan["workspace"]}
        print("replica", i, flush=True)
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(root / "v6_reply_repeat_gpu.py"),
                "--study",
                plan["study"],
                "--job",
                job,
                "--source",
                source,
                "--rep",
                str(i),
            ],
            check=True,
            env=env,
        )
        records.append(json.loads((out / f"rep_{i}.json").read_bytes()))
    info = {
        "job": job,
        "source": source,
        "comparisons": compare(records, plan),
        "outputs": {p.name: gpu.qa.digest(p) for p in sorted(out.iterdir())},
        "seconds": time.perf_counter() - start,
    }
    with (out / "complete.json").open("x") as f:
        json.dump(info, f, sort_keys=True, indent=2, allow_nan=False)
    print("complete", job, info["comparisons"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--job", required=True)
    cli.add_argument("--source", required=True)
    cli.add_argument("--study", choices=["reply_repeat"], required=True)
    cli.add_argument("--rep", type=int, choices=range(2))
    args = cli.parse_args()
    root = Path("/content")
    out = root / "results"
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    if args.rep is None:
        run(args.job, args.source, root, out)
    else:
        sample = replica(root, args.source)
        with (out / f"rep_{args.rep}.json").open("x") as fp:
            json.dump(sample, fp, sort_keys=True, indent=2, allow_nan=False)
