import argparse
import json
import math
import os
import tempfile
import time
import uuid
from pathlib import Path

HERE = Path("scripts/run_v6_tone_prompt.py")
PROMPT = Path("scripts/v6_tone_prompt.py")
PLAN = Path("experiments/encoder_v6/tone_prompt_plan.json")
INPUTS = PLAN.with_name("tone_prompt_inputs.json")
REPORT = PLAN.with_name("tone_prompt_training.json")
STUDY = "tone_prompt"
WORK = Path("out/encoder_v6/tone/prompt")
PACK = WORK / "prompts.npz"
VERSION = "5.27.1"
TIMEOUT = 2400

if __package__:
    from scripts import run_v6_tone_trace as previous
    from scripts import v6_prosem as ps
    from scripts import v6_tone_prompt as prompts

    roll = previous.roll


def folder(job):
    return WORK / roll.folder(job).name


def arrays(path, names):
    import numpy as np

    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular numeric archive")
    with np.load(path, allow_pickle=False) as archive:
        if sorted(archive.files) != sorted(names):
            raise ValueError("Unregistered array names")
        return {k: archive[k] for k in names}


def replacements(module, data, seal, train, targets):
    import numpy as np

    module.verify_inputs(data, targets, seal)
    module._array(train, module.TRAIN_SHAPE)
    n = module.QUERIES
    width = module.TRAIN_SHAPE[1]
    if data["lengths"].max() > width or not np.array_equal(
        data["prompts"][0, :, :width], train[:n]
    ):
        raise ValueError("Unexpected clipping or altered original prompts")
    result = np.tile(train[None], (len(module.ARMS), 1, 1))
    result[:, :n] = data["prompts"][:, :, :width]
    return result


def reconcile(generated, original, checks):

    prompts._array(generated, (4, 12, 5, 192))
    prompts._array(original, (12, 5, 192))
    prompts._layout(original)
    for ids, audit in zip(generated, checks, strict=True):
        lengths, ended = prompts._layout(ids)
        if (
            audit["at_cap"] != int((~ended).sum())
            or audit["empty"] != int((lengths == 0).sum())
            or audit["generated_tokens"] != int((ids >= 0).sum())
        ):
            raise ValueError("Prompt outcomes disagree with trajectory counts")
    diff = generated[0] != original
    return {
        "matched": not diff.any(),
        "equal_paths": int((~diff.any(-1)).sum()),
        "mismatches": int(diff.sum()),
    }


def extend(parent, extra, design, seal):
    if (
        parent["study"] != "tone_stop_trace"
        or parent["parent"]["study"] != "tone_rollout"
        or set(extra) != {HERE.name, PROMPT.name, PACK.name}
        or set(extra) & parent["files"].keys()
    ):
        raise ValueError("Unexpected prompt inputs")
    return parent | {
        "files": parent["files"] | extra,
        "study": STUDY,
        "trainer": extra[HERE.name],
        "design": design,
        "seal": seal,
        "parent": parent,
    }


def pinned():
    plan = prompts._registration()
    return {
        str(p): ps.committed(p)
        for p in (HERE, PROMPT, PLAN, previous.HERE, previous.TRACE, previous.REPORT)
    } | {"train": plan["population"]["train_sha256"]}


def packed():
    pins = pinned()
    ps.committed(INPUTS)
    proof = json.loads(INPUTS.read_bytes())
    if (
        pins != proof["pins"]
        or ps.digest(PACK) != proof["sha256"]
        or ps.digest(prompts.TRAIN) != pins["train"]
    ):
        raise ValueError("Unmatched training prompts or code")
    data = arrays(PACK, {"prompts", "lengths"})
    train = arrays(prompts.TRAIN, {"prompts", "shuffled", "targets"})
    targets = train["targets"][:12]
    replacements(prompts, data, proof["seal"], train["prompts"], targets)
    return data, targets, proof


def prepare(write):
    import numpy as np

    pins = pinned()
    data, seal = prompts.prepare()
    if write:
        if INPUTS.exists():
            raise FileExistsError(INPUTS)
        WORK.mkdir(parents=True, exist_ok=True)
        with PACK.open("xb") as f:
            np.savez(f, **data)
        restored = arrays(PACK, {"prompts", "lengths"})
        if not all(np.array_equal(data[k], restored[k]) for k in data) or seal["max_prompt"] > 224:
            raise ValueError("Unmatched or oversized inputs")
        ps.write_json(INPUTS, {"seal": seal, "pins": pins, "sha256": ps.digest(PACK)})
    else:
        restored, _, proof = packed()
        if proof["seal"] != seal or not all(np.array_equal(data[k], restored[k]) for k in data):
            raise ValueError("Prompt re-encoding failed")
    print(seal["prompt_tokens"], seal["max_prompt"], flush=True)


def signature(work):
    _, _, proof = packed()
    files, parent = previous.signature(work)
    extra = {p.name: p for p in (HERE, PROMPT, PACK)}
    hashes = {k: ps.digest(p) for k, p in extra.items()}
    return files | extra, extend(parent, hashes, ps.committed(INPUTS), proof["seal"])


def outputs(job):
    import numpy as np

    target = folder(job)
    with tempfile.TemporaryDirectory() as scratch:
        _, header = signature(Path(scratch))
    marker = target / "source.json"
    raw = target / "prompt.npz"
    if (
        target.is_symlink()
        or {p.name for p in target.iterdir()} != {"source.json", "complete.json", "prompt.npz"}
        or any(p.is_symlink() or not p.is_file() for p in target.iterdir())
        or json.loads(marker.read_bytes()) != header
        or raw.stat().st_size > 600000
    ):
        raise ValueError("Unexpected prompt artifacts")
    record = json.loads((target / "complete.json").read_bytes())
    anchor = json.loads(previous.REPORT.read_bytes())
    if (
        previous.outputs(anchor["job"]) != anchor
        or record["job"] != job
        or record["study"] != STUDY
        or record["source"] != ps.digest(marker)
        or record["plan"] != header["design"]
        or record["hardware"] != header["hardware"]
        or "T4" not in record["device"].split()
        or record["versions"]["transformers"] != VERSION
        or record["inputs"] != header["files"]["inputs.json"]
        or record["unchanged"] is not True
        or record["outputs"] != {"prompt.npz": ps.digest(raw)}
        or any(
            record[k] != anchor[k]
            for k in ("context_sha", "model_sha", "context_parameters", "parameters")
        )
        or not 0 < record["peak_bytes"] <= 16 * 1024**3
        or not math.isfinite(record["seconds"])
        or not 0 < record["seconds"] <= TIMEOUT
    ):
        raise ValueError("Unmatched prompt experiment")
    for check in record["audit"]:
        previous.validate(check)
    generated = arrays(raw, {"generated"})["generated"]
    with np.load(previous.folder(anchor["job"]) / "trace.npz", allow_pickle=False) as z:
        original = z["generated"]
    parity = reconcile(generated, original, record["audit"])
    data, targets, proof = packed()
    comparison = prompts.compare(data, targets, proof["seal"], generated, original=original)
    good = (
        all(a["passed"] for a in record["audit"])
        and parity["matched"]
        and comparison["trace_counts_match"]
    )
    return {
        "worker": record,
        "parity": parity,
        "valid": good,
        "report": comparison,
        "promote": False,
    }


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
            parts, target, "toneprompt", job, HERE, files, header, VERSION, TIMEOUT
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
            "toneprompt-" + job[:8],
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
        p.name: hashlib.sha256((root / p.name).read_bytes()).hexdigest()
        for p in (HERE, PROMPT, PACK)
    }
    if header != extend(header["parent"], extra, header["design"], header["seal"]):
        raise ValueError("Unverified prompt trainer")
    for name, digest in header["files"].items():
        path = root / name
        if path.resolve() != path or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Prompt upload changed")

    import torch
    import transformers
    import v6_tone_prompt as code
    import v6_tone_stop_trace as trace

    gpu = trace.roll
    base = gpu.parent
    plan, cfg = gpu.configuration(root, header["parent"]["parent"], gpu.STUDY)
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
    data = arrays(root / PACK.name, {"prompts", "lengths"})
    blocks = replacements(
        code, data, header["seal"], train["prompts"].numpy(), train["targets"][:12].numpy()
    )
    audit = []
    records = []
    for arm, block in zip(code.ARMS, blocks, strict=True):
        batch = train | {"prompts": torch.from_numpy(block)}
        results, check = trace.capture(model, layer, batch, support, cfg, 12)
        records.append(results["generated"])
        audit.append(check)
        print(arm, check["paths"], check["overall"]["rows"], check["passed"], flush=True)
        del results
    data = {"generated": torch.stack(records)}
    if (
        before != (base.stamp(model), base.stamp(layer), base.audit.model_hash(layer))
        or base.audit.model_hash(model) != gpu.MODEL
    ):
        raise ValueError("Changed frozen decoder")
    gpu.serialize(data, out / "prompt.npz")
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
        "outputs": {"prompt.npz": base.qa.digest(out / "prompt.npz")},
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
        sum(a["paths"] for a in audit),
        sum(a["overall"]["rows"] for a in audit),
        all(a["passed"] for a in audit),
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
    group.add_argument("--pack", action="store_true")
    group.add_argument("--check-inputs", action="store_true")
    group.add_argument("--preview", action="store_true")
    group.add_argument("--launch", action="store_true")
    group.add_argument("--freeze")
    group.add_argument("--verify")
    args = parser.parse_args()
    if args.pack or args.check_inputs:
        prepare(args.pack)
        return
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
            raise ValueError("Changed prompt receipt")
    print(
        record["worker"]["job"],
        record["valid"],
        record["parity"],
        record["report"]["vs_original"]["spoken"]["context"],
    )


if __name__ == "__main__":
    main()
