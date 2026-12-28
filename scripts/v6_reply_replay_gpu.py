import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch

if __package__:
    from scripts import v6_reply_lora_gpu as tuning
else:
    import v6_reply_lora_gpu as tuning

audit = tuning.audit
gpu = tuning.gpu
MODES = ("native", "sum", "strict", "math")
COMPARE = ("logits", "tokens", "raw", "canonical", "used", "objective", "grad", "state")


def rounded(scores, exact):
    return exact.to(scores) + (scores - scores.detach())


def step(model, joint, data, cfg, optimizer, batch, recipe):
    joint.train()
    optimizer.zero_grad(set_to_none=True)
    names = ("logits", "tokens", "raw", "canonical", "used")
    detail = {k: [] for k in names}
    cost = 0.0
    error = 0.0
    for idx in batch.split(cfg["micro_pairs"]):
        packet = gpu.examples(data, idx, "paired", torch.zeros_like(idx, dtype=torch.bool))
        native = []

        @torch.enable_grad()
        def measure(items=packet, target=native):
            values = gpu.log_scores(model, joint, items, cfg)
            target.append(values)
            return values

        trace = audit.trace(model.get_output_embeddings(), packet[1], cfg["pad"], measure)
        used = rounded(native[0], trace.exact) if recipe == "sum" else native[0]
        value = gpu.objective(used, cfg).mean() * (len(idx) / len(batch))
        value.backward()
        cost += float(value.detach())
        error = max(error, trace.error)
        detail["logits"].append(trace.logits)
        detail["tokens"].append(trace.losses)
        for key, x in (("raw", trace.raw), ("canonical", trace.exact), ("used", used)):
            detail[key].append(audit.hash_tensors([("x", x)]))
        del measure, native, used, value
    torch.nn.utils.clip_grad_norm_(joint.parameters(), cfg["clip_grad"], error_if_nonfinite=True)
    grad = audit.hash_tensors((k, p.grad) for k, p in joint.named_parameters())
    optimizer.step()
    return detail | {
        "grad": grad,
        "state": audit.hash_tensors(joint.state_dict().items()),
        "objective": cost,
        "error": error,
    }


def steps(model, data, cfg, options, recipe, count):
    size = len(data["pairs"])
    if recipe not in MODES or not 1 <= count <= size // cfg["batch_pairs"]:
        raise ValueError("Unknown recipe or invalid update count")
    joint, optimizer = tuning.prepare(model, data, "paired", cfg, options)
    initial = audit.hash_tensors(joint.state_dict().items())
    bridge = audit.hash_tensors(joint.bridge.state_dict().items())
    order = torch.randperm(size, generator=torch.Generator().manual_seed(cfg["seed"] + 1))
    result = []
    with joint.adapters.connected(model):
        for batch in order.split(cfg["batch_pairs"])[:count]:
            result.append(step(model, joint, data, cfg, optimizer, batch, recipe))
    if not all(joint.adapters.coverage()) or any(p.grad is not None for p in model.parameters()):
        raise ValueError("Invalid tunable parameter coverage")
    return {
        "recipe": recipe,
        "order": audit.hash_tensors([("ids", order)]),
        "bridge": bridge,
        "initial": initial,
        "steps": result,
    }


def compare(a, b):
    if any("blocked" in x for x in (a, b)):
        return {"exact": False, "blocked": True}
    if (
        not a["steps"]
        or len(a["steps"]) != len(b["steps"])
        or any(a[k] != b[k] for k in ("initial", "order", "recipe", "bridge"))
    ):
        raise ValueError("Mismatched initialization or steps")
    first = {}
    for k in COMPARE:
        first[k] = next(
            (
                i
                for i, (x, y) in enumerate(zip(a["steps"], b["steps"], strict=True), 1)
                if x[k] != y[k]
            ),
            None,
        )
    required = set(COMPARE) - ({"raw"} if a["recipe"] == "sum" else set())
    return {"first": first, "exact": all(first[k] is None for k in required), "blocked": False}


def prepare(root, source):
    mark = root / "source.json"
    if gpu.qa.digest(mark) != source:
        raise ValueError("Changed source receipt")
    signature = json.loads(mark.read_bytes())
    files = signature["files"]
    if (
        signature["study"] != "reply_replay"
        or {k for k in files if not k.endswith(".py")} != {"train_language.npz", "train_small.npz"}
        or any(
            Path(name).is_absolute()
            or ".." in Path(name).parts
            or gpu.qa.digest(root / name) != sha
            for name, sha in files.items()
        )
    ):
        raise ValueError("Unexpected replay inputs")
    settings = signature["settings"]
    rows = settings["rows"]
    cfg = settings["cfg"]
    data = {}
    if set(rows) != {"language", "small"} or settings["protocol"]["partition"] != "train":
        raise ValueError("Only 10M training files are allowed")
    for k, r in rows.items():
        if r["file"] != f"train_{k}.npz" or files[r["file"]] != r["sha"]:
            raise ValueError("Unexpected source partition")
        arrays = gpu.qa.verified(root / r["file"], r["sha"])
        if {name: list(x.shape) for name, x in arrays.items()} != r[
            "shape"
        ] or data.keys() & arrays.keys():
            raise ValueError("Unexpected array inventory")
        for name, v in arrays.items():
            tensor = torch.from_numpy(v)
            if tensor.dtype not in (torch.int32, torch.int64, torch.float32):
                raise ValueError("Invalid tensor type")
            data[name] = tensor if tensor.is_floating_point() else tensor.long()
    gpu.validate(
        data, "train", {"frozen": cfg, "cohort": settings["reference"], "widths": {"small": 320}}
    )
    return data, settings


def schedule(policy):
    if (
        tuple(policy["recipes"]) != MODES
        or policy["replicates"] != 2
        or policy["order"] != "forward_reverse_fresh_process"
    ):
        raise ValueError("Changed replication design")
    return MODES + MODES[::-1]


def summarize(records, policy):
    order = schedule(policy)
    if tuple(r["recipe"] for r in records) != order:
        raise ValueError("Missing or out-of-order replicates")
    digest = re.compile("[a-f0-9]{64}")
    basis = None
    groups = policy["batch_pairs"] // policy["micro_pairs"]
    for record in records:
        if "blocked" in record:
            if (
                record["blocked"] != "RuntimeError"
                or not record["operator"]
                or record["recipe"] not in ("strict", "math")
            ):
                raise ValueError("Unexpected refusal")
            continue
        identity = tuple(record[k] for k in ("initial", "bridge", "order"))
        if basis is None:
            basis = identity
        if (
            identity != basis
            or not all(digest.fullmatch(t) for t in identity)
            or len(record["steps"]) != policy["steps"]
            or record["bridge"] != policy["bridge"]
        ):
            raise ValueError("Unexpected training trajectory")
        for row in record["steps"]:
            if (
                not math.isfinite(row["objective"])
                or row["objective"] < 0
                or not 0 <= row["error"] <= audit.MAX_ERROR
                or any(not digest.fullmatch(row[k]) for k in ("grad", "state"))
                or any(
                    len(row[k]) != groups or not all(digest.fullmatch(v) for v in row[k])
                    for k in COMPARE[:5]
                )
                or (record["recipe"] != "sum" and row["raw"] != row["used"])
            ):
                raise ValueError("Invalid trajectory")
    return {mode: compare(records[i], records[-1 - i]) for i, mode in enumerate(MODES)}


def replica(root, source, mode):
    setting = mode in ("strict", "math")
    if setting:
        torch.use_deterministic_algorithms(True)
    import transformers

    data, c = prepare(root, source)
    policy = c["protocol"]
    sw = policy["software"]
    name = torch.cuda.get_device_name()
    if (
        sw["device"] not in name.split()
        or str(torch.__version__) != sw["torch"]
        or transformers.__version__ != sw["transformers"]
    ):
        raise ValueError("Replay environment changed")
    model = gpu.qa.load_model(c["cfg"], {"tokenizer": {"config.json": c["config"]}})
    if audit.model_hash(model) != policy["body"]:
        raise ValueError("Frozen reference changed")
    backend = torch.nn.attention
    context = backend.sdpa_kernel(backend.SDPBackend.MATH) if mode == "math" else nullcontext()
    try:
        with context:
            result = steps(model, data, c["cfg"], c["options"], mode, policy["steps"])
    except RuntimeError as exc:
        if not setting or "determin" not in str(exc).lower():
            raise
        result = {
            "recipe": mode,
            "blocked": "RuntimeError",
            "operator": str(exc).splitlines()[0][:230],
        }
    if audit.model_hash(model) != policy["body"]:
        raise ValueError("Unexpected backbone training")
    return result | {
        "device": name,
        "software": sw,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "workspace": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }


def run(job, source, root, out):
    started = time.perf_counter()
    _, settings = prepare(root, source)
    plan = settings["protocol"]
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Nonempty result directory")
    records = []
    for i, recipe in enumerate(schedule(plan)):
        env = os.environ.copy()
        if recipe in ("strict", "math"):
            env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        name = f"rep_{i}.json"
        print("run", i, recipe, flush=True)
        cmd = [
            sys.executable,
            "-B",
            str(root / "v6_reply_replay_gpu.py"),
            "--study",
            plan["study"],
            "--job",
            job,
            "--source",
            source,
            "--rep",
            str(i),
        ]
        subprocess.run(cmd, check=True, env=env)
        record = json.loads((out / name).read_bytes())
        records.append(record)
        print(
            "end",
            i,
            recipe,
            record.get("blocked", "ok"),
            round(time.perf_counter() - started, 2),
            flush=True,
        )
    info = {
        "job": job,
        "source": source,
        "comparisons": summarize(records, plan),
        "outputs": {p.name: gpu.qa.digest(p) for p in sorted(out.iterdir())},
        "seconds": time.perf_counter() - started,
    }
    (out / "complete.json").write_text(
        json.dumps(info, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    print("complete", job, info["comparisons"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--job", required=True)
    cli.add_argument("--source", required=True)
    cli.add_argument("--study", choices=["reply_replay"], required=True)
    cli.add_argument("--rep", type=int, choices=range(2 * len(MODES)))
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
        recipe = (MODES + MODES[::-1])[args.rep]
        sample = replica(root, args.source, recipe)
        with (out / f"rep_{args.rep}.json").open("x") as fp:
            json.dump(sample, fp, sort_keys=True, indent=2, allow_nan=False)
