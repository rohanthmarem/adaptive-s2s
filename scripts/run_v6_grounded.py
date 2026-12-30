import argparse
import hashlib
import json
import os
import re
import tempfile
import time
import uuid
from pathlib import Path

HERE = Path("scripts/run_v6_grounded.py")
PLAN = Path("experiments/encoder_v6/grounded_plan.json")
PRED = PLAN.with_name("grounded_predictions.json")
ROOT = Path("out/encoder_v6/grounded")
STUDY = "grounded_actions"
BASE = "e65b8cf77b76236bbe3b9e3c3e7c8826e849798ea4c46fff9d82e3a5d3cfdf6d"
PROTOCOL = "c87b6184035bf306a96ce270dae2f57e6c6594a34f4a6da40ac5e348e91eff5d"
PREVIOUS = ROOT.parent / "reversal" / "runs" / "03a3b91479cc406a82f1f59d9c928865"
VARIANTS = ("original", "no_cue", "no_rule", "swapped")
SEALED = "63cc88fc9c22f4890aff94757a19c53aa501425aa930ac94aaa0a152459978b7"
FILES = {
    HERE.name: HERE,
    **{
        f"v6_{key}.py": Path(f"scripts/v6_{key}.py")
        for key in (
            "reversal_fit",
            "grounded_extract",
            "grounded_fit",
            "prosem_qwen_gpu",
            "reply_reduction",
        )
    },
    **{
        p: Path("src") / p
        for p in (
            "inkling_duplex/grounded.py",
            "inkling_duplex/reversal.py",
            "inkling_duplex/reply_lora.py",
            "inkling_duplex/tone_attention.py",
            "inkling_duplex/utterance_bridge.py",
            "inkling_duplex/qwen_audio_bridge.py",
            "adaptive_s2s/audio_hnet.py",
            "adaptive_s2s/utterance_tokens.py",
        )
    },
    **{k + ".npz": ROOT / (k + ".npz") for k in ("train", *VARIANTS)},
    **{k + ".pt": PREVIOUS / (k + ".pt") for k in ("first", "ce", "dpo")},
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def folder(job):
    if not re.fullmatch("[0-9a-f]{32}", job):
        raise ValueError("Invalid grounded run")
    return ROOT / "runs" / job


def header(experiment, files, inputs, config, tokens):
    canonical = json.dumps(
        experiment, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    if (
        set(files) != set(FILES)
        or inputs != SEALED
        or tokens != [10533, 27083]
        or any(type(x) is not int for x in tokens)
        or any(files[k] != h for k, h in experiment["development"]["baselines"]["files"].items())
        or not all(re.fullmatch("[0-9a-f]{64}", h) for h in (*files.values(), inputs, config))
        or hashlib.sha256(canonical).hexdigest() != PROTOCOL
    ):
        raise ValueError("Changed training protocol or file set")
    return {
        "study": STUDY,
        "experiment": experiment,
        "action_tokens": tokens,
        "files": files,
        "trainer": files[HERE.name],
        "inputs": inputs,
        "tokenizer": {"config.json": config},
        "model": BASE,
    }


def verify(root, source, study):
    marker = root / "source.json"
    if marker.is_symlink() or sha(marker) != source or study != STUDY:
        raise ValueError("Unknown grounded study")
    meta = json.loads(marker.read_bytes())
    if meta != header(
        meta["experiment"],
        meta["files"],
        meta["inputs"],
        meta["tokenizer"]["config.json"],
        meta["action_tokens"],
    ):
        raise ValueError("Unexpected source record")
    for k, h in meta["files"].items():
        p = root / k
        if p.resolve() != p or sha(p) != h:
            raise ValueError(f"Input mismatch {k}")
    return meta


def signature():
    from scripts import v6_grounded_inputs as data
    from scripts.v6_prosem import committed

    lock = data.frozen()
    files = {
        k: committed(v)
        if k.endswith(".py")
        else sha(v)
        if k.endswith(".pt")
        else lock["tables"][v.stem]["sha"]
        for k, v in FILES.items()
    }
    return header(
        json.loads(PLAN.read_bytes()),
        files,
        committed(data.INPUTS),
        lock["tokenizer"]["config.json"],
        lock["action_tokens"],
    )


def launch(preview):
    from scripts import v6_frozen_job as remote
    from scripts.v6_study_job import execute

    if PRED.exists() and not preview:
        raise FileExistsError("Action outputs already frozen")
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
            "grounded",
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
            raise ValueError("Unexpected grounded launch")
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
    import v6_grounded_extract as extract
    import v6_grounded_fit as fit
    import v6_prosem_qwen_gpu as qa
    import v6_reply_reduction as audit
    import v6_reversal_fit as previous

    device = torch.cuda.get_device_name()
    if (
        "T4" not in device
        or transformers.__version__ != plan["backbone"]["transformers"]
        or list(fit.SEEDS) != plan["training"]["seeds"]
        or list(fit.ARMS) != plan["training"]["arms"]
        or (fit.BATCH, fit.EPOCHS, fit.LR, fit.WEIGHT_DECAY, fit.CLIP, extract.TAP, extract.GROUP)
        != (64, 12, 0.002, 0.01, 1, 20, 16)
        or list(previous.STOPS) != plan["backbone"]["stops"]
    ):
        raise ValueError("Unregistered model environment")
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Previous grounded run")

    def data(key):
        with np.load(root / (key + ".npz"), allow_pickle=False) as z:
            table = dict(z)
        if table["ids"].shape != ((4096 if key == "train" else 512), 192):
            raise ValueError("Population changed")
        return table

    train, target, control = extract.separate(data("train"))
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
    action = meta["action_tokens"]
    times = {}

    def stamp_time(name):
        torch.cuda.synchronize()
        now = time.perf_counter()
        times[name] = now - start - sum(times.values())
        print(name, round(times[name], 3), flush=True)

    stamp_time("init")
    features, _ = extract.collect(lm, train, action)
    del train
    stamp_time("backbone")
    states, report = fit.fit(
        features, torch.from_numpy(target).cuda(), torch.from_numpy(control).cuda()
    )
    del features, target, control
    with (out / "readers.pt").open("xb") as f:
        torch.save(states, f)

    def frozen_models():
        restored = torch.load(out / "readers.pt", map_location="cpu", weights_only=True)
        if any(
            not torch.equal(old[k], fresh[k])
            for arm in states
            for old, fresh in zip(states[arm], restored[arm], strict=True)
            for k in old
        ):
            raise ValueError("Changed states on reload")
        return fit.restore(restored, "cuda")

    models = frozen_models()
    stamp_time("fit")
    layers = previous.reload(
        lm,
        {
            name: torch.load(root / (name + ".pt"), map_location="cpu", weights_only=True)
            for name in previous.STAGES
        },
    )
    if stamp() != identity:
        raise ValueError("Backbone changed before evaluation")
    scores = {}
    for key in VARIANTS:
        table = data(key)
        features, margin = extract.collect(lm, table, action)
        batch = fit.predict(models, features)
        if key == "original":
            replay = fit.predict(frozen_models(), features)
            if any(not torch.equal(replay[k], batch[k]) for k in fit.ARMS):
                raise ValueError("Frozen reader scores changed")
            scores.update({k: t.numpy() for k, t in batch.items()})
            scores["base"] = margin
            for k in ("ce", "dpo"):
                _, scores[k] = extract.collect(layers[k].bind(lm), table, action, hidden=False)
        else:
            scores[key] = batch["attention"].numpy()
        del features
        stamp_time(key)
    if stamp() != identity or audit.model_hash(lm) != fingerprint:
        raise ValueError("Backbone changed during inference")
    if set(scores) != {*fit.ARMS, "base", "ce", "dpo", *VARIANTS[1:]} or any(
        a.shape != (1 if k in ("base", "ce", "dpo") else 3, 512)
        or a.dtype != np.float32
        or not np.isfinite(a).all()
        for k, a in scores.items()
    ):
        raise ValueError("Missing or invalid score")
    with (out / "outputs.npz").open("xb") as f:
        np.savez(f, **scores)
    record = {
        "job": job,
        "study": study,
        "source": source,
        "device": device,
        "model_sha": fingerprint,
        "unchanged": True,
        "training": report,
        "timing": times,
        "tap": extract.TAP,
        "seeds": list(fit.SEEDS),
        "replay": True,
        "row_order": {k: meta["files"][k + ".npz"] for k in VARIANTS},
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
