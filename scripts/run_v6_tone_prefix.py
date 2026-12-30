import argparse
import hashlib
import json
import os
import re
import tempfile
import time
import uuid
from pathlib import Path

HERE = Path("scripts/run_v6_tone_prefix.py")
PLAN = Path("experiments/encoder_v6/tone_prefix_plan.json")
WORK = Path("out/encoder_v6/tone/prefix")
PRED = PLAN.with_name("tone_prefix_predictions.json")
STUDY = "tone_prefix"
EXTRA = {p.name: p for p in (HERE, HERE.with_name("v6_tone_prefix.py"))}


def folder(job):
    if not isinstance(job, str) or re.fullmatch("[a-f0-9]{32}", job) is None:
        raise ValueError("Invalid prefix run")
    return WORK / "runs" / job


def signature():
    from scripts import run_v6_tone_fusion as prior
    from scripts.v6_prosem import committed

    design = committed(PLAN)
    plan = json.loads(PLAN.read_bytes())
    for name, oid in plan["git_blobs"].items():
        path = Path(name)
        committed(path)
        content = path.read_bytes()
        if hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest() != oid:
            raise ValueError("Changed reference asset")
    parent = json.loads(prior.PLAN.read_bytes())
    files, head = prior.signature()
    old = json.loads(prior.PRED.read_bytes())
    reference = prior.folder(old["job"]) / "source.json"
    if (
        plan["study"] != "P47"
        or plan["inputs"] != parent["inputs"]
        or json.loads(reference.read_bytes()) != head
        or set(files) & set(EXTRA)
        or head["study"] != prior.STUDY
    ):
        raise ValueError("Invalid frozen P42 controls")
    additions = {name: committed(p) for name, p in EXTRA.items()}
    return files | EXTRA, {
        **head,
        "files": head["files"] | additions,
        "trainer": additions[HERE.name],
        "study": STUDY,
        "opening": 32,
        "design": design,
        "reference": committed(prior.PRED),
    }


def verify(root, source, study):
    raw = (root / "source.json").read_bytes()
    head = json.loads(raw)
    files = head["files"]
    if (
        hashlib.sha256(raw).hexdigest() != source
        or head["study"] != study
        or study != STUDY
        or head["opening"] != 32
        or head["trainer"] != files[HERE.name]
        or not all(re.fullmatch("[a-f0-9]{64}", head[k]) for k in ("reference", "design"))
    ):
        raise ValueError("Invalid prefix manifest")
    for name, expected in files.items():
        path = root / name
        if (
            path.resolve() != path
            or root not in path.parents
            or hashlib.sha256(path.read_bytes()).hexdigest() != expected
        ):
            raise ValueError("Changed prefix payload")
    return head


def launch(preview):
    from scripts import run_v6_tone_fusion as prior
    from scripts import v6_frozen_job as remote
    from scripts.v6_prosem import digest
    from scripts.v6_study_job import execute

    if not preview and PRED.exists():
        raise FileExistsError("Closed prefix run")
    files, head = signature()
    key = uuid.uuid4().hex
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "preview" if preview else folder(key)
        work = Path(directory) / "source"
        work.mkdir()
        cmd = remote.stage(
            work, target, "toneprefix", key, HERE, files, head, prior.VERSION, prior.TIMEOUT
        )
        source = digest(target / "source.json")
        verify(work.resolve(), source, STUDY)
        actual = [cmd[i + 1] for i, v in enumerate(cmd) if v == "--upload"]
        want = sorted({Path(k).parts[0] for k in files} | {"source.json"})
        if (
            actual != [f"{work / k}:/content/{k}" for k in want]
            or cmd[:6] != ["colab-pool", "run", "--account", "auto", "--gpu", "T4"]
            or cmd[-6:] != ["--job", key, "--study", STUDY, "--source", source]
            or cmd[cmd.index("--download") + 1] != f"/content/results:{target}"
            or "--download-on-fail" not in cmd
        ):
            raise ValueError("Unexpected prefix command")
        print(STUDY, key, len(actual), source, flush=True)
        if not preview:
            execute(cmd)
            complete = json.loads((target / "complete.json").read_bytes())
            if complete["job"] != key or complete["source"] != source:
                raise ValueError("Missing prefix results")


def worker(job, study, source, root, out):
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    start = time.perf_counter()
    header = verify(root, source, study)
    import run_v6_tone_fusion as prior
    import torch
    import transformers
    import v6_tone_gpu as base
    from v6_tone_prefix import OPENING, OUTPUTS, PrefixEvaluator

    from inkling_duplex.tone_attention import ToneAttention

    expected = (base.FILES - {"train_tone.npz"}) | set(prior.EXTRA) | set(prior.WEIGHTS) | set(EXTRA)
    if (
        header["opening"] != OPENING
        or OUTPUTS != prior.OUTPUTS
        or transformers.__version__ != prior.VERSION
        or set(header["files"]) != expected
        or any(header["files"][k] != v for k, v in prior.WEIGHTS.items())
    ):
        raise ValueError("Unrecognized prefix evaluation")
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
    if fingerprint != prior.MODEL:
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
    evaluator = PrefixEvaluator(lm, attention, readout, support, stops=cfg["stops"])
    print("verified", device, fingerprint, flush=True)
    result = prior.predict(evaluator, dev, out, base, compute)
    if [base.stamp(x) for x in modules] != initial or base.audit.model_hash(lm) != fingerprint:
        raise ValueError("Frozen model changed")
    info = {
        "job": job,
        "study": STUDY,
        "opening": OPENING,
        "device": device,
        "hardware": header["hardware"],
        "source": source,
        "plan": header["design"],
        "transformers": prior.VERSION,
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
