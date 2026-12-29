import argparse
import hashlib
import json
import os
import re
import tempfile
import time
import uuid
from pathlib import Path

HERE = Path("scripts/run_v6_tone_fusion.py")
PLAN = Path("experiments/encoder_v6/tone_fusion_plan.json")
WORK = Path("out/encoder_v6/tone/fusion")
PRED = PLAN.with_name("tone_fusion_predictions.json")
STUDY = "tone_fusion"
VERSION = "5.27.1"
TIMEOUT = 5400
OUTPUTS = ("fusion", "shifted", "p40")
MODEL = "e65b8cf77b76236bbe3b9e3c3e7c8826e849798ea4c46fff9d82e3a5d3cfdf6d"
WEIGHTS = {
    "p36.pt": "617badb6eb35a80d8e783bb5e855a0fb1ea144b1c7edbef356fd327df42b0271",
    "p40.pt": "0b9f682659ada1269e2b67e5ff0124a9d9b6165f3d6244bb17d284bb91154349",
}
EXTRA = {
    HERE.name: HERE,
    "v6_tone_fusion.py": Path("scripts/v6_tone_fusion.py"),
    "inkling_duplex/tone_attention.py": Path("src/inkling_duplex/tone_attention.py"),
}
NUMERIC = {"initial_tone.npz", "dev_tone.npz", "inputs.json", "settings.json"}


def folder(job):
    if not isinstance(job, str) or re.fullmatch("[a-f0-9]{32}", job) is None:
        raise ValueError("Unrecognized fusion job id")
    return WORK / "runs" / job


def request(parent, extra, design):
    deps = parent["files"]
    if (
        parent["study"] != "tone_readout"
        or {k for k in deps if not k.endswith(".py")} != NUMERIC | {"train_tone.npz"}
        or set(extra) != (set(EXTRA) | set(WEIGHTS))
        or set(deps).intersection(extra)
        or any(extra[k] != v for k, v in WEIGHTS.items())
    ):
        raise ValueError("Invalid blind evaluation inputs")
    return {
        "files": {k: v for k, v in deps.items() if k != "train_tone.npz"} | extra,
        "hardware": parent["hardware"],
        "tokenizer": parent["tokenizer"],
        "trainer": extra[HERE.name],
        "study": STUDY,
        "design": design,
    }


def signature():
    from scripts import run_v6_tone_attention as prev
    from scripts import v6_prosem as ps

    cfg = json.loads(PLAN.read_bytes())
    for name, oid in cfg["git_blobs"].items():
        p = Path(name)
        ps.committed(p)
        content = p.read_bytes()
        if hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest() != oid:
            raise ValueError("P42 source changed")
    receipts = {}
    for name, key in (("tone_readout", "training_receipt"), ("tone_attention", "worker")):
        path = PLAN.with_name(name + "_predictions.json")
        if (
            ps.committed(path)
            != json.loads(PLAN.with_name(name + "_validation.json").read_bytes())["predictions"]
        ):
            raise ValueError("Historical predictions changed")
        receipts[name] = json.loads(path.read_bytes())[key]
    r, a = receipts.values()
    if (
        a["model_sha"] != MODEL
        or r["model_sha"] != MODEL
        or a["outputs"]["context.pt"] != WEIGHTS["p40.pt"]
        or r["outputs"]["context.pt"] != WEIGHTS["p36.pt"]
    ):
        raise ValueError("Wrong frozen models")
    older = prev.folder(a["job"])
    source = older / "source.json"
    if ps.digest(source) != a["source"]:
        raise ValueError("Expected prior attention inputs")
    parent = json.loads(source.read_bytes())["parent"]
    if any(
        ps.committed(Path("scripts") / p) != parent["checks"][p]
        for p in ("v6_frozen_job.py", "run_v6_colab.py")
    ):
        raise ValueError("Changed release controller")
    new = {k: ps.committed(v) for k, v in EXTRA.items()} | WEIGHTS
    header = request(parent, new, ps.committed(PLAN))
    files = EXTRA | {
        "p36.pt": WORK.parent / "jobs" / r["job"] / "context.pt",
        "p40.pt": older / "context.pt",
    }
    for k in parent["files"]:
        if k == "train_tone.npz":
            continue
        if k.endswith(".py"):
            files[k] = Path("src" if "/" in k else "scripts") / k
            if ps.committed(files[k]) != header["files"][k]:
                raise ValueError("Frozen code mismatch")
        elif k.endswith(".json"):
            files[k] = prev.WORK / ("stage_" + a["job"]) / k
        else:
            files[k] = WORK.parent / k
    if any(p.is_symlink() or ps.digest(p) != header["files"][k] for k, p in files.items()):
        raise ValueError("Frozen payload mismatch")
    return files, header


def launch(preview):
    from scripts import v6_frozen_job as remote
    from scripts import v6_prosem as ps

    if PRED.exists() and not preview:
        raise FileExistsError("Fusion benchmark frozen")
    job = uuid.uuid4().hex
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch) if preview else WORK / ("stage_" + job)
        if not preview:
            work.mkdir(parents=True)
        target = work / "preview" if preview else folder(job)
        parts = work / "stage"
        parts.mkdir()
        files, header = signature()
        cmd = remote.stage(parts, target, "tonefusion", job, HERE, files, header, VERSION, TIMEOUT)
        uploads = sorted({Path(k).parts[0] for k in files} | {"source.json"})
        expected = [
            "colab-pool",
            "run",
            "--account",
            "auto",
            "--gpu",
            "T4",
            "--session",
            "tonefusion-" + job[:8],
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


def predict(evaluator, dev, out, base, device):
    import numpy as np
    import torch

    results = {name: {} for name in OUTPUTS}
    times = {}
    lengths = []
    for m in ("token_logp", "generated"):
        mark = base.clock(device)
        packs = []
        for i, prompt in enumerate(dev["prompts"]):

            def trial(q=prompt, n=i, kind=m):
                if kind == "token_logp":
                    return evaluator.score(q, dev["targets"][n])
                return evaluator.greedy(q)

            result = trial()
            if i == 0:
                repeated = trial()
                if any(not torch.equal(result[k], repeated[k]) for k in OUTPUTS):
                    raise ValueError("Initial development query replay changed")
            packs.append(result)
            if (i + 1) % 8 == 0:
                print(m, i + 1, round(base.clock(device) - mark, 1), flush=True)
        times[m] = base.clock(device) - mark
        for name in OUTPUTS:
            items = torch.stack([r[name] for r in packs]).numpy()
            results[name][m] = items
            if m == "generated":
                lengths.append(int((items >= 0).sum()))
    for name, panel in results.items():
        with (out / (name + ".npz")).open("xb") as f:
            np.savez(f, **panel)
    return {"times": times, "tokens": sum(lengths), "replay": True}


def worker(job, study, source, root, out):
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    start = time.perf_counter()
    marker = (root / "source.json").read_bytes()
    if hashlib.sha256(marker).hexdigest() != source or study != STUDY:
        raise ValueError("Missing fusion job provenance")
    header = json.loads(marker)
    for name, digest in header["files"].items():
        path = root / name
        if (
            path.resolve() != path
            or root not in path.parents
            or hashlib.sha256(path.read_bytes()).hexdigest() != digest
        ):
            raise ValueError("Input checksum mismatch")
    import torch
    import transformers
    import v6_tone_gpu as base
    from v6_tone_fusion import OUTPUTS as arms
    from v6_tone_fusion import FusionEvaluator

    from inkling_duplex.tone_attention import ToneAttention

    if (
        arms != OUTPUTS
        or transformers.__version__ != VERSION
        or set(header["files"]) != (base.FILES - {"train_tone.npz"}) | set(EXTRA) | set(WEIGHTS)
        or any(header["files"][k] != v for k, v in WEIGHTS.items())
    ):
        raise ValueError("Unrecognized fusion run")
    plan = json.loads((root / "settings.json").read_bytes())
    manifest = json.loads((root / "inputs.json").read_bytes())
    cfg = base.settings(plan, manifest)
    device = torch.cuda.get_device_name()
    base.hardware.check(header["hardware"], device, torch.cuda.is_bf16_supported())
    dev = base.tensors(root, manifest["files"]["dev"])
    base.validate(dev, "dev", cfg)
    _, support = base.initial(base.tensors(root, manifest["files"]["initial"]), cfg)
    if len(dev["prompts"]) != 73 or cfg["cap"] != 192 or len(support) != 4096:
        raise ValueError("Wrong blind development set")
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Refusing to overwrite evaluation outputs")
    lm = base.qa.load_model(plan["backbone"], header)
    fingerprint = base.audit.model_hash(lm)
    if fingerprint != MODEL:
        raise ValueError("Wrong language model")
    compute = next(lm.parameters()).device

    def state(key):
        values = torch.load(root / key, map_location="cpu", weights_only=True)
        if any(v.dtype != torch.float32 or not torch.isfinite(v).all() for v in values.values()):
            raise ValueError("Untrusted parameters")
        return values

    attention = ToneAttention(lm)
    attention.load_state_dict(state("p40.pt"), strict=True)
    attention.to(compute).eval().requires_grad_(False)
    readout = base.restore(state("p36.pt"), "context", cfg, compute).eval().requires_grad_(False)
    modules = (lm, attention, readout)
    initial = [base.stamp(x) for x in modules]
    evaluator = FusionEvaluator(lm, attention, readout, support, stops=cfg["stops"])
    print("verified", device, fingerprint, flush=True)
    result = predict(evaluator, dev, out, base, compute)
    if [base.stamp(x) for x in modules] != initial or base.audit.model_hash(lm) != fingerprint:
        raise ValueError("Frozen model changed")
    info = {
        "job": job,
        "study": STUDY,
        "device": device,
        "hardware": header["hardware"],
        "source": source,
        "plan": header["design"],
        "transformers": VERSION,
        "torch": str(torch.__version__),
        "model_sha": fingerprint,
        "unchanged": True,
        "outputs": {p.name: base.qa.digest(p) for p in sorted(out.iterdir())},
        "validation": result,
        "peak_bytes": torch.cuda.max_memory_allocated(),
        "seconds": time.perf_counter() - start,
    }
    with (out / "complete.json").open("x") as f:
        f.write(json.dumps(info, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print("complete", job, round(info["seconds"], 2), flush=True)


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
    args = parser.parse_args()
    launch(args.preview)


if __name__ == "__main__":
    main()
