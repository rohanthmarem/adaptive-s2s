import argparse
import hashlib
import json
import os
import re
import tempfile
import time
import uuid
from pathlib import Path

HERE = Path("scripts/run_v6_reversal.py")
PLAN = Path("experiments/encoder_v6/reversal_plan.json")
PRED = PLAN.with_name("reversal_predictions.json")
ROOT = Path("out/encoder_v6/reversal")
STUDY = "reversal_speech_policy"
BASE = "e65b8cf77b76236bbe3b9e3c3e7c8826e849798ea4c46fff9d82e3a5d3cfdf6d"
PROTOCOL = "03deb66632a463f8a662a950aa6724d37533af6ee749016abe2612a4ac761399"
FILES = {
    HERE.name: HERE,
    **{
        f"v6_{key}.py": Path(f"scripts/v6_{key}.py")
        for key in ("reversal_fit", "reversal_eval", "prosem_qwen_gpu", "reply_reduction")
    },
    **{
        p: Path("src") / p
        for p in (
            "inkling_duplex/reversal.py",
            "inkling_duplex/reply_lora.py",
            "inkling_duplex/tone_attention.py",
            "inkling_duplex/utterance_bridge.py",
            "inkling_duplex/qwen_audio_bridge.py",
            "adaptive_s2s/audio_hnet.py",
            "adaptive_s2s/utterance_tokens.py",
        )
    },
    **{k: ROOT / k for k in ("train.npz", "dev.npz")},
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def folder(job):
    if not re.fullmatch("[0-9a-f]{32}", job):
        raise ValueError("Invalid reversal run")
    return ROOT / "runs" / job


def header(experiment, files, inputs, config):
    canonical = json.dumps(
        experiment, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    if (
        set(files) != set(FILES)
        or not all(re.fullmatch("[0-9a-f]{64}", h) for h in (*files.values(), inputs, config))
        or hashlib.sha256(canonical).hexdigest() != PROTOCOL
    ):
        raise ValueError("Changed training protocol or file set")
    return {
        "study": STUDY,
        "experiment": experiment,
        "files": files,
        "trainer": files[HERE.name],
        "inputs": inputs,
        "tokenizer": {"config.json": config},
        "model": BASE,
    }


def verify(root, source, study):
    marker = root / "source.json"
    if marker.is_symlink() or sha(marker) != source or study != STUDY:
        raise ValueError("Unknown reversal study")
    meta = json.loads(marker.read_bytes())
    if meta != header(
        meta["experiment"], meta["files"], meta["inputs"], meta["tokenizer"]["config.json"]
    ):
        raise ValueError("Unexpected source record")
    for k, h in meta["files"].items():
        p = root / k
        if p.resolve() != p or sha(p) != h:
            raise ValueError(f"Input mismatch {k}")
    return meta


def signature():
    from scripts import v6_reversal_inputs as data
    from scripts.v6_prosem import committed

    lock = data.frozen()
    files = {
        k: committed(v) if k.endswith(".py") else lock["inputs"][v.stem]["sha"]
        for k, v in FILES.items()
    }
    return header(
        json.loads(PLAN.read_bytes()),
        files,
        committed(data.INPUTS),
        lock["tokenizer"]["config.json"],
    )


def launch(preview):
    from scripts import v6_frozen_job as remote
    from scripts.v6_study_job import execute

    if PRED.exists() and not preview:
        raise FileExistsError("Reversal outputs already frozen")
    key = uuid.uuid4().hex
    meta = signature()
    plan = meta["experiment"]
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "preview" if preview else folder(key)
        work = Path(directory) / "source"
        work.mkdir()
        cmd = remote.stage(
            work,
            target,
            "reversal",
            key,
            HERE,
            FILES,
            meta,
            plan["backbone"]["transformers"],
            plan["runtime"]["timeout_seconds"],
        )
        source = sha(target / "source.json")
        verify(work.resolve(), source, STUDY)
        actual = [cmd[i + 1] for i, v in enumerate(cmd) if v == "--upload"]
        want = sorted({Path(k).parts[0] for k in FILES} | {"source.json"})
        if (
            actual != [f"{work / k}:/content/{k}" for k in want]
            or cmd[:6] != ["colab-pool", "run", "--account", "auto", "--gpu", "T4"]
            or cmd[-6:] != ["--job", key, "--study", STUDY, "--source", source]
            or cmd[cmd.index("--download") + 1] != f"/content/results:{target}"
            or "--download-on-fail" not in cmd
        ):
            raise ValueError("Unexpected reversal launch")
        print(STUDY, key, len(actual), source, flush=True)
        if not preview:
            execute(cmd)
            complete = json.loads((target / "complete.json").read_bytes())
            if complete["job"] != key or complete["source"] != source:
                raise ValueError("Missing worker receipt")


def worker(job, study, source, root, out):
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    start = time.perf_counter()
    folder(job)
    meta = verify(root, source, study)
    plan = meta["experiment"]
    import numpy as np
    import torch
    import transformers
    import v6_prosem_qwen_gpu as qa
    import v6_reply_reduction as audit
    import v6_reversal_eval as evaluator
    import v6_reversal_fit as trainer

    device = torch.cuda.get_device_name()
    if (
        "T4" not in device
        or transformers.__version__ != plan["backbone"]["transformers"]
        or trainer.LOSS_SCALE != plan["fit"]["amp_scale"]
        or evaluator.CAP != plan["numerical"]["greedy"]
        or list(evaluator.ARMS) != plan["inference"]["arms"]
        or list(trainer.STOPS) != plan["backbone"]["stops"]
    ):
        raise ValueError("Unregistered model environment")
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Previous reversal run")
    with np.load(root / "train.npz", allow_pickle=False) as z:
        train = dict(z)
    with np.load(root / "dev.npz", allow_pickle=False) as z:
        dev = dict(z)
    if set(train) != {"prompts", "replies", "preference"}:
        raise ValueError("Wrong training inputs")
    trainer.validate(**train)
    evaluator.validate(dev)
    lm = qa.load_model(plan["backbone"], meta)

    def stamp():
        return tuple(
            (id(p), p._version, p.requires_grad, p.grad is not None) for p in lm.parameters()
        )

    fingerprint = audit.model_hash(lm)
    if fingerprint != BASE or lm.training or any(p.requires_grad for p in lm.parameters()):
        raise ValueError("Frozen model mismatch")
    identity = stamp()
    print("verified", device, fingerprint, flush=True)
    cfg = plan["fit"]
    begin = time.perf_counter()
    states, report = trainer.fit(
        lm, **train, **{k: cfg[k] for k in ("seed", "lr", "weight_decay", "clip")}
    )
    torch.cuda.synchronize()
    fit_seconds = time.perf_counter() - begin
    if stamp() != identity:
        raise ValueError("Frozen weights changed during fit")
    for name, state in states.items():
        with (out / (name + ".pt")).open("xb") as f:
            torch.save(state, f)
    print("trained", round(fit_seconds, 2), flush=True)
    del states, train
    restored = {
        k: torch.load(out / (k + ".pt"), map_location="cpu", weights_only=True)
        for k in trainer.STAGES
    }
    generated, timing = evaluator.evaluate(lm, restored, report, dev)
    if stamp() != identity or audit.model_hash(lm) != fingerprint:
        raise ValueError("Frozen weights changed during decoding")
    with (out / "outputs.npz").open("xb") as f:
        np.savez(f, **generated)
    record = {
        "job": job,
        "study": study,
        "source": source,
        "device": device,
        "model_sha": fingerprint,
        "unchanged": True,
        "training": report,
        "timing": timing,
        "fit_seconds": fit_seconds,
        "seconds": time.perf_counter() - start,
        "peak_bytes": torch.cuda.max_memory_allocated(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "outputs": {p.name: sha(p) for p in sorted(out.iterdir())},
    }
    with (out / "complete.json").open("x") as f:
        f.write(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print("complete", job, round(record["seconds"], 2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    if not __package__:
        for name in ("job", "study", "source"):
            parser.add_argument("--" + name, required=True)
        args = parser.parse_args()
        worker(args.job, args.study, args.source, Path("/content"), Path("/content/results"))
        return
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--launch", action="store_true")
    modes.add_argument("--preview", action="store_true")
    launch(parser.parse_args().preview)


if __name__ == "__main__":
    main()
