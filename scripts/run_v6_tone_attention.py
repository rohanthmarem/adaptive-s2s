import argparse
import hashlib
import json
import math
import os
import re
import tempfile
import time
import uuid
from pathlib import Path

HERE = Path("scripts/run_v6_tone_attention.py")
PLAN = Path("experiments/encoder_v6/tone_attention_plan.json")
WORK = Path("out/encoder_v6/tone/attention")
PRED = PLAN.with_name("tone_attention_predictions.json")
STUDY = "tone_attention"
VERSION = "5.27.1"
TIMEOUT = 9700
MODELS = ("context", "shuffled", "shared")
OUTPUTS = (*MODELS, "final_only", "zero")
MODULE = "inkling_duplex/tone_attention.py"
EXTRA = {
    HERE.name: HERE,
    MODULE: Path("src") / MODULE,
    "v6_tone_attention_eval.py": Path("scripts/v6_tone_attention_eval.py"),
    "v6_tone_attention_fit.py": Path("scripts/v6_tone_attention_fit.py"),
}


def folder(job):
    if not isinstance(job, str) or re.fullmatch("[a-f0-9]{32}", job) is None:
        raise ValueError("Unrecognized attention job id")
    return WORK / "runs" / job


def extract(plan):
    training = plan["training"]
    dev = plan["dev"]
    if (
        plan["study"] != STUDY
        or plan["version"] != 1
        or plan["backbone"]["transformers"] != VERSION
        or plan["execution"]["timeout"] != TIMEOUT
        or training["arms"] != list(MODELS)
        or training["layers"] != [19, 23]
        or training["projections"] != ["v_proj", "o_proj"]
        or training["rank"] != 4
        or training["parameters"] != 36928
        or training["queries"] != 271
        or training["batch"] != 1
        or training["steps"] != 813
        or training["epochs"] != 3
        or training["seed"] != 296209
        or training["chunk"] != 64
        or training["stop_weight"] != 0.1
        or training["lr"] != 0.001
        or training["weight_decay"] != 0.01
        or training["clip"] != 1
        or dev["rows"] != 73
        or dev["cap"] != 192
        or dev["stops"] != [248046, 248044]
    ):
        raise ValueError("Unexpected attention comparison")
    return {"training": training, **{k: dev[k] for k in ("stops", "rows", "cap")}}


def extend(parent, hashes, settings, design):
    if (
        parent["study"] != "tone_readout"
        or set(hashes) != set(EXTRA)
        or hashes.keys() & parent["files"].keys()
    ):
        raise ValueError("Unexpected attention payload")
    return parent | {
        "study": STUDY,
        "design": design,
        "parent": parent,
        "files": parent["files"] | hashes,
        "trainer": hashes[HERE.name],
        "experiment": settings,
    }


def check_fit(record, arm, training_tokens):
    expected = {
        "queries": 271,
        "steps": 813,
        "rows": 3252,
        "tokens": 3 * training_tokens,
        "ordinary": 3 * training_tokens - 3252,
        "stops": 3252,
    }
    movement = record["movement"]
    if (
        arm not in MODELS
        or any(record[k] != n for k, n in expected.items())
        or any(
            not math.isfinite(record[k]) or record[k] <= 0
            for k in (
                "loss",
                "nll",
                "stop_nll",
                "token_nll",
                "ordinary_nll",
                "grad_norm",
                "peak_grad",
            )
        )
        or not math.isclose(record["loss"], record["nll"] + 0.10 * record["stop_nll"])
        or record["grad_norm"] > record["peak_grad"]
        or not all(math.isfinite(movement[k]) and movement[k] > 0 for k in ("A", "B", "total"))
        or not math.isfinite(movement["G"])
        or movement["G"] < 0
        or (movement["G"] == 0) != (arm == "shared")
        or not math.isclose(movement["total"], math.hypot(*(movement[k] for k in "ABG")))
    ):
        raise ValueError("Invalid training summary")


def signature(work):
    from scripts import run_v6_tone as base

    design = base.ps.committed(PLAN)
    plan = json.loads(PLAN.read_bytes())
    if plan["backbone"] != base.CFG["backbone"] or any(
        base.ps.committed(Path(p)) != value for p, value in plan["pins"].items()
    ):
        raise ValueError("Frozen sources changed")
    files, parent = base.signature(work, True)
    return files | EXTRA, extend(
        parent, {k: base.ps.committed(v) for k, v in EXTRA.items()}, extract(plan), design
    )


def launch(preview):
    from scripts import v6_frozen_job as remote
    from scripts import v6_prosem as ps

    if PRED.exists() and not preview:
        raise FileExistsError("Attention benchmark frozen")
    job = uuid.uuid4().hex
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch) if preview else WORK / ("stage_" + job)
        if not preview:
            work.mkdir(parents=True)
        target = work / "preview" if preview else folder(job)
        parts = work / "stage"
        parts.mkdir()
        files, header = signature(work)
        cmd = remote.stage(
            parts, target, "toneattention", job, HERE, files, header, VERSION, TIMEOUT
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
            "toneattention-" + job[:8],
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


def train(model, batch, trainer, base, settings, out):
    import torch

    settings_train = settings["training"]
    device = next(model.parameters()).device
    tokens = int((batch["targets"] >= 0).sum())
    schedule = base.schedule(
        len(batch["prompts"]), 1, settings_train["epochs"], settings_train["seed"]
    )
    adapters, history = {}, {}
    kw = {k: settings_train[k] for k in ("seed", "lr", "weight_decay", "clip", "chunk")}
    for arm in MODELS:
        mark = base.clock(device)
        fit = trainer.AttentionTrainer(
            model, arm=arm, pad=settings["stops"][1], stops=settings["stops"], **kw
        )
        if sum(p.numel() for p in fit.adapter.parameters()) != settings_train["parameters"]:
            raise ValueError("Unexpected attention parameter count")
        per_epoch = []
        for epoch, sections in enumerate(schedule, 1):
            rows = []
            for step, index in enumerate(sections, 1):
                rows.append(fit.step(batch, index.item()))
                if step % 75 == 0:
                    print(arm, epoch, step, round(base.clock(device) - mark, 2), flush=True)
            per_epoch.append(
                {
                    k: math.fsum(row[k] for row in rows) / len(rows)
                    for k in ("loss", "nll", "stop_nll", "grad_norm")
                }
            )
            print(arm, epoch, per_epoch[-1], flush=True)
        summary = fit.report()
        check_fit(summary, arm, tokens)
        path = out / f"{arm}.pt"
        with path.open("xb") as f:
            torch.save(fit.state(), f)
        adapters[arm] = fit.reload(torch.load(path, map_location="cpu", weights_only=True))
        history[arm] = summary | {"epochs": per_epoch, "seconds": base.clock(device) - mark}
        del fit
    return adapters, history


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
            if m == "generated" and not torch.equal(
                result["shared"][0].expand_as(result["shared"]), result["shared"]
            ):
                raise ValueError("Shared model produced cue-conditioned tokens")
            packs.append(result)
            if (i + 1) % 8 == 0:
                print(m, i + 1, round(base.clock(device) - mark, 1), flush=True)
        times[m] = base.clock(device) - mark
        for name in OUTPUTS:
            items = torch.stack([r[name] for r in packs]).numpy()
            results[name][m] = items
            if m == "generated":
                lengths.append(int(((items[:, :1] if name == "zero" else items) >= 0).sum()))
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
        raise ValueError("Missing attention job provenance")
    header = json.loads(marker)
    for name, digest in header["files"].items():
        path = root / name
        if (
            path.resolve() != path
            or root not in path.parents
            or hashlib.sha256(path.read_bytes()).hexdigest() != digest
        ):
            raise ValueError("Input checksum mismatch")
    settings = header["experiment"]
    if header != extend(
        header["parent"], {k: header["files"][k] for k in EXTRA}, settings, header["design"]
    ):
        raise ValueError("Wrong attention inputs")
    import torch
    import transformers
    import v6_tone_attention_eval as evaluation
    import v6_tone_attention_fit as trainer
    import v6_tone_gpu as base

    device = torch.cuda.get_device_name()
    base.hardware.check(header["hardware"], device, torch.cuda.is_bf16_supported())
    plan, manifest = base.configuration(root, header["parent"], base.STUDY)
    cfg = base.settings(plan, manifest)
    if (
        transformers.__version__ != VERSION
        or trainer.ARMS != MODELS
        or evaluation.OUTPUTS != OUTPUTS
        or trainer.STOP_WEIGHT != settings["training"]["stop_weight"]
        or settings["stops"] != cfg["stops"]
        or settings["cap"] != cfg["cap"]
    ):
        raise ValueError("Mismatched attention environment")
    _, _, batch, dev = base.compile_inputs(root, manifest, cfg)
    if (
        len(batch["prompts"]) != settings["training"]["queries"]
        or len(dev["prompts"]) != settings["rows"]
    ):
        raise ValueError("Unexpected corpus size")
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Refusing to overwrite experiment outputs")
    lm = base.qa.load_model(plan["backbone"], header)
    initial = base.stamp(lm)
    fingerprint = base.audit.model_hash(lm)
    print("verified", device, fingerprint, flush=True)
    if fingerprint != "e65b8cf77b76236bbe3b9e3c3e7c8826e849798ea4c46fff9d82e3a5d3cfdf6d":
        raise ValueError("Wrong decoder")
    adapters, history = train(lm, batch, trainer, base, settings, out)
    evaluator = evaluation.AttentionEvaluator(
        lm, adapters, stops=settings["stops"], cap=settings["cap"]
    )
    result = predict(evaluator, dev, out, base, next(lm.parameters()).device)
    if base.stamp(lm) != initial or base.audit.model_hash(lm) != fingerprint:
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
        "training": history,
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
