import argparse
import hashlib
import json
import os
import re
import tempfile
import time
import uuid
from pathlib import Path

HERE = Path("scripts/run_v6_rule_transfer.py")
PLAN = Path("experiments/encoder_v6/rule_transfer_plan.json")
PRED = PLAN.with_name("rule_transfer_predictions.json")
ROOT = Path("out/encoder_v6/rule_transfer")
STUDY = "rule_transfer"
BASE = "e65b8cf77b76236bbe3b9e3c3e7c8826e849798ea4c46fff9d82e3a5d3cfdf6d"
READER = PLAN.with_name("rule_reader_plan.json")
TIMING = Path("experiments/decode/action_prefix/timing.json")
PROTOCOL = "bcc1e4a1f7cb6e93a0bd2f00a2a5977b14a947421923228cc31cb40b54bf2969"
CONTROL = "77656413adc389b9f3ba08569187f511f475fad14acbeacbde95378977217f0d"
GROUNDED = ROOT.parent / "grounded"
VARIANTS = ("original", "no_rule")
SEALED = "1837c17bd21cdddb44ef02273bb94ffba75ae16e18b6d2f5ae3f085bdd68c1c4"
CONFIG = "b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204"
ASSETS = {
    "ce.pt": "d0967e28fcb6a605945d066c335e737c75f1303e34526b9f6e4d6e2cb7b7a920",
    "dpo.pt": "2672521759353980cca54f53ca9244606c670e25127eb0affb79300db471bb13",
    "first.pt": "8b492981f1c20626c8f58bcfe9b77831d35cb328da2a1361a530deda08e0b16e",
    "readers.pt": "0ab78ea61f42c17c24fa3a541aacdc2255613a3b1f633489f5f34248e5015aa2",
    "train.npz": "5322689fc4ba2dcb5ad627cd8c96c443b779413d8c40ac31504bda95717a48a2",
    "speed.npz": "c81e8942f33d7923289a35c8847a8d6166f847af52ce019a61bd41520d326935",
    "original.npz": "9d5b2ed4ff59f59d49fb7d3ebfcab1b39e999fe7a4a2f7ec33f11deec213eb25",
    "no_rule.npz": "e103f8777dcc69339d2f7eac6e71da2eb852ddf309b157a353145bed24dd7de5",
}
PREVIOUS = ROOT.parent / "reversal" / "runs" / "03a3b91479cc406a82f1f59d9c928865"
FILES = {
    HERE.name: HERE,
    **{
        f"v6_{key}.py": Path(f"scripts/v6_{key}.py")
        for key in (
            "reversal_fit",
            "grounded_extract",
            "rule_reader_fit",
            "action_prefix_timing",
            "grounded_fit",
            "prosem_qwen_gpu",
            "reply_reduction",
        )
    },
    **{
        p: Path("src") / p
        for p in (
            "inkling_duplex/grounded.py",
            "inkling_duplex/action_prefix.py",
            "inkling_duplex/rule_reader.py",
            "inkling_duplex/reversal.py",
            "inkling_duplex/reply_lora.py",
            "inkling_duplex/tone_attention.py",
            "inkling_duplex/utterance_bridge.py",
            "inkling_duplex/qwen_audio_bridge.py",
            "adaptive_s2s/audio_hnet.py",
            "adaptive_s2s/utterance_tokens.py",
        )
    },
    **{k + ".npz": ROOT / (k + ".npz") for k in VARIANTS},
    "train.npz": GROUNDED / "train.npz",
    "speed.npz": GROUNDED / "original.npz",
    "readers.pt": GROUNDED / "runs" / "fc011d2d471743019fb3332501b6ad80" / "readers.pt",
    **{k + ".pt": PREVIOUS / (k + ".pt") for k in ("first", "ce", "dpo")},
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def folder(job):
    if not re.fullmatch("[0-9a-f]{32}", job):
        raise ValueError("Invalid rule transfer run")
    return ROOT / "runs" / job


def canonical(plan):
    data = json.dumps(plan, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def header(experiment, reader, files, timing):
    if (
        set(files) != set(FILES)
        or not re.fullmatch("[a-f0-9]{64}", timing)
        or any(files[k] != v for k, v in ASSETS.items())
        or any(not re.fullmatch("[0-9a-f]{64}", v) for v in files.values())
        or canonical(experiment) != PROTOCOL
        or canonical(reader) != CONTROL
    ):
        raise ValueError("Transfer protocol or asset mismatch")
    return {
        "study": STUDY,
        "timing": timing,
        "experiment": experiment,
        "reader": reader,
        "action_tokens": experiment["inference"]["qa_tokens"],
        "files": files,
        "trainer": files[HERE.name],
        "inputs": SEALED,
        "tokenizer": {"config.json": CONFIG},
        "model": BASE,
    }


def verify(root, source, study):
    marker = root / "source.json"
    if marker.is_symlink() or sha(marker) != source or study != STUDY:
        raise ValueError("Unknown rule transfer study")
    meta = json.loads(marker.read_bytes())
    if meta != header(meta["experiment"], meta["reader"], meta["files"], meta["timing"]):
        raise ValueError("Unexpected source record")
    for k, h in meta["files"].items():
        p = root / k
        if p.resolve() != p or sha(p) != h:
            raise ValueError(f"Input mismatch {k}")
    return meta


def signature():
    from scripts import v6_rule_transfer_inputs as data
    from scripts.v6_prosem import committed
    from scripts.v6_rav_ratings_data import committed as locked

    receipt = data.frozen()
    if committed(data.INPUTS) != SEALED or receipt["tokenizer"]["config.json"] != CONFIG:
        raise ValueError("Different P44 input seal")
    data.original.frozen()
    files = {k: committed(v) if k.endswith(".py") else sha(v) for k, v in FILES.items()}
    return header(locked(PLAN), locked(READER), files, committed(TIMING))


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
            "ruletransfer",
            key,
            HERE,
            FILES,
            meta,
            plan["backbone"]["transformers"],
            5500,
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
            raise ValueError("Unexpected rule transfer launch")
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
    import v6_action_prefix_timing as timing
    import v6_grounded_extract as extract
    import v6_grounded_fit as fit
    import v6_prosem_qwen_gpu as qa
    import v6_reply_reduction as audit
    import v6_reversal_fit as previous
    import v6_rule_reader_fit as cheap

    device = torch.cuda.get_device_name()
    if (
        "T4" not in device
        or transformers.__version__ != plan["backbone"]["transformers"]
        or list(cheap.SEEDS) != plan["inference"]["seeds"]
        or fit.SEEDS != cheap.SEEDS
        or list(cheap.ARMS) != meta["reader"]["training"]["arms"]
        or (
            cheap.BATCH,
            cheap.EPOCHS,
            cheap.LR,
            cheap.WEIGHT_DECAY,
            cheap.CLIP,
            extract.TAP,
            extract.GROUP,
        )
        != (64, 12, 0.001, 0.01, 1, 20, 16)
        or list(previous.STOPS) != plan["backbone"]["stops"]
    ):
        raise ValueError("Unregistered model environment")
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Previous transfer run")

    def data(key):
        with np.load(root / (key + ".npz"), allow_pickle=False) as z:
            table = dict(z)
        if table["ids"].shape != (
            (4096 if key == "train" else 512 if key == "speed" else 1152),
            192,
        ):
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
    embedding = lm.get_input_embeddings().weight.detach()
    states, report = cheap.fit(embedding, train, target, control)
    del train, target, control
    with (out / "reader.pt").open("xb") as f:
        torch.save(states, f)

    def frozen_models():
        restored = torch.load(out / "reader.pt", map_location="cpu", weights_only=True)
        if any(
            not torch.equal(old[k], fresh[k])
            for arm in states
            for old, fresh in zip(states[arm], restored[arm], strict=True)
            for k in old
        ):
            raise ValueError("Changed states on reload")
        return cheap.restore(restored, "cuda")

    models = fit.restore(
        torch.load(root / "readers.pt", map_location="cpu", weights_only=True), "cuda"
    )
    competitors = cheap.restore(states, "cuda")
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
            replay = fit.predict(models, features)
            if any(not torch.equal(replay[k], batch[k]) for k in fit.ARMS):
                raise ValueError("Frozen reader scores changed")
            reader_batch = cheap.predict(competitors, embedding, table)
            replay = cheap.predict(frozen_models(), embedding, table)
            if any(not torch.equal(reader_batch[k], replay[k]) for k in cheap.ARMS):
                raise ValueError("Rule reader changed on reload")
            scores.update({k: t.numpy() for k, t in batch.items()})
            scores.update(
                reader=reader_batch["reader"].numpy(),
                reader_shuffled=reader_batch["shuffled"].numpy(),
            )
            scores["base"] = margin
            for k in ("ce", "dpo"):
                _, scores[k] = extract.collect(layers[k].bind(lm), table, action, hidden=False)
        else:
            scores[key] = batch["attention"].numpy()
        del features
        stamp_time(key)
    bench = timing.measure(lm, models["attention"][0], data("speed"), action)
    with (out / "timing.json").open("x") as f:
        f.write(json.dumps(bench, sort_keys=True, allow_nan=False) + "\n")
    stamp_time("speed")
    if stamp() != identity or audit.model_hash(lm) != fingerprint:
        raise ValueError("Backbone changed during inference")
    if set(scores) != {
        *fit.ARMS,
        "base",
        "ce",
        "dpo",
        "reader",
        "reader_shuffled",
        *VARIANTS[1:],
    } or any(
        a.shape != (1 if k in ("base", "ce", "dpo") else 3, 1152)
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
