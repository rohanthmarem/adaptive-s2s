import argparse
import hashlib
import json
import os
import re
import tempfile
import time
import uuid
from pathlib import Path

HERE = Path("scripts/run_v6_free_reply.py")
PLAN = Path("experiments/encoder_v6/free_reply_execution_plan.json")
PRED = PLAN.with_name("free_reply_predictions.json")
ROOT = Path("out/encoder_v6/free_reply")
STUDY = "free_reply"
BASE = "e65b8cf77b76236bbe3b9e3c3e7c8826e849798ea4c46fff9d82e3a5d3cfdf6d"
PROTOCOL = "c065778fa8a56578377f8edebfeaa02e6823d85c257ad2f4c34581a022d93dea"
SEALED = "8ffd8469df49b1dbce822acac68cad0be71ce844f6a7142a85794220945faee1"
PROMPTS = ("plain", "direct", "permission")
MARGINS = ("attention", "mean", "shuffled")
MODEL = {
    "model": "Qwen/Qwen3.5-0.8B",
    "revision": "2fc06364715b967f1860aea9cf38778875588b17",
    "transformers": "5.27.1",
    "class": "Qwen3_5ForCausalLM",
    "frozen_eval": True,
    "tied_bias_free_head": True,
    "dtype": "float16",
    "vocab": 248320,
    "hidden": 1024,
    "intermediate": 3584,
    "layers": 24,
    "stops": [248046, 248044],
}
GROUNDED = ROOT.parent / "grounded"
CONFIG = "b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204"
ASSETS = {
    "readers.pt": "0ab78ea61f42c17c24fa3a541aacdc2255613a3b1f633489f5f34248e5015aa2",
    "train.npz": "66aa9c1b4bc73f6064ccdc2178bdee893d8d49f243516d22de6294aa63acc380",
    "dev.npz": "e3bcf855a22e2b6ec01f490c468d4dd5caae3e14ebcb6fc67e2f33b0820c08f3",
}
FILES = {
    HERE.name: HERE,
    **{
        f"v6_{key}.py": Path(f"scripts/v6_{key}.py")
        for key in (
            "free_reply_fit",
            "free_reply_decode",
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
    "dev.npz": ROOT / "dev.npz",
    "train.npz": ROOT / "train.npz",
    "readers.pt": GROUNDED / "runs" / "fc011d2d471743019fb3332501b6ad80" / "readers.pt",
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def folder(job):
    if not re.fullmatch("[0-9a-f]{32}", job):
        raise ValueError("Invalid free reply run")
    return ROOT / "runs" / job


def header(files):
    if (
        set(files) != set(FILES)
        or any(files[k] != v for k, v in ASSETS.items())
        or any(not re.fullmatch("[0-9a-f]{64}", v) for v in files.values())
    ):
        raise ValueError("Reply assets differ from the registered tables")
    return {
        "study": STUDY,
        "protocol": PROTOCOL,
        "inputs": SEALED,
        "trainer": files[HERE.name],
        "files": files,
        "tokenizer": {"config.json": CONFIG},
        "model": MODEL,
        "backbone": BASE,
    }


def verify(root, source, study):
    marker = root / "source.json"
    if marker.is_symlink() or sha(marker) != source or study != STUDY:
        raise ValueError("Unknown free reply study")
    meta = json.loads(marker.read_bytes())
    if meta != header(meta["files"]):
        raise ValueError("Unexpected source record")
    for k, h in meta["files"].items():
        p = root / k
        if p.resolve() != p or sha(p) != h:
            raise ValueError(f"Input mismatch {k}")
    return meta


def signature():
    from scripts import v6_free_reply_inputs as data
    from scripts.v6_prosem import committed

    if committed(PLAN) != PROTOCOL or committed(data.INPUTS) != SEALED:
        raise ValueError("Different free reply protocol")
    plan = json.loads(PLAN.read_bytes())
    if any(committed(Path(k)) != v for k, v in plan["linked"].items()):
        raise ValueError("Changed protocol dependency")
    data.frozen()
    return header(
        {k: committed(v) if k.endswith(".py") else sha(v) for k, v in FILES.items()}
    )


def reader_inputs(table, split):
    import numpy as np

    n = {"train": 1024, "dev": 512}[split]
    layout = {"ids": (n, 192), "prior": (n, 192), "current": (n, 192), "cue": (n,)}
    view = {k: table[k] for k in layout}
    layout.update({k: (n, 256) for k in PROMPTS})
    if split == "train":
        layout["targets"] = (n, 2, 48)
    if set(table) != set(layout) or any(
        table[k].shape != shape
        or table[k].dtype != (bool if k in ("prior", "current") else np.int64)
        for k, shape in layout.items()
    ):
        raise ValueError("Incorrect token layout")
    return view


def hinted(table, flags):
    import numpy as np

    if flags.dtype != bool or flags.shape != (len(table["direct"]),):
        raise ValueError("Wrong number of policy predictions")
    return np.where(flags[:, None], table["permission"], table["direct"])


def launch(preview):
    from scripts import v6_frozen_job as remote
    from scripts.v6_study_job import execute

    if PRED.exists() and not preview:
        raise FileExistsError("Free replies already frozen")
    key = uuid.uuid4().hex
    meta = signature()
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "preview" if preview else folder(key)
        work = Path(directory) / "source"
        work.mkdir()
        cmd = remote.stage(
            work,
            target,
            "freereply",
            key,
            HERE,
            FILES,
            meta,
            MODEL["transformers"],
            4200,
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
            raise ValueError("Unexpected free reply launch")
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
    import numpy as np
    import torch
    import transformers
    import v6_free_reply_decode as generation
    import v6_free_reply_fit as training
    import v6_grounded_extract as extract
    import v6_grounded_fit as fit
    import v6_prosem_qwen_gpu as qa
    import v6_reply_reduction as audit

    device = torch.cuda.get_device_name()
    if (
        "T4" not in device
        or transformers.__version__ != MODEL["transformers"]
        or (fit.SEEDS, fit.ARMS) != ((296311, 296312, 296313), MARGINS)
        or (extract.TAP, extract.GROUP) != (20, 16)
        or list(training.STOPS) != MODEL["stops"]
        or (
            training.INIT,
            training.ORDER,
            training.BATCH,
            training.EPOCHS,
            training.SCALE,
        )
        != (296461, 296462, 8, 2, 128)
    ):
        raise ValueError("Unregistered model environment")
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Previous reply results")
    lm = qa.load_model(meta["model"], meta)
    if audit.model_hash(lm) != BASE:
        raise ValueError("Base model mismatch")
    readers = fit.restore(
        torch.load(root / "readers.pt", map_location="cpu", weights_only=True), "cuda"
    )

    def read(split):
        with np.load(root / (split + ".npz"), allow_pickle=False) as z:
            table = dict(z)
        inputs = reader_inputs(table, split)
        features, _ = extract.collect(lm, inputs, [10533, 27083])
        margins = {k: t.numpy() for k, t in fit.predict(readers, features).items()}
        other = fit.predict(readers, features)
        for k, first in margins.items():
            training.route(first)
            if first.tobytes() != other[k].numpy().tobytes():
                raise ValueError("Reader replay changed")
        print(
            "read",
            split,
            len(inputs["ids"]),
            round(time.perf_counter() - start, 2),
            flush=True,
        )
        return table, margins

    train, margins = read("train")
    dev, choices = read("dev")
    train_flags = training.route(margins["attention"])
    torch.cuda.synchronize()
    begin = time.perf_counter()
    states, stats = training.train(
        lm, train["plain"], hinted(train, train_flags), train["targets"]
    )
    if any(
        (s["updates"], s["tokens"], s["parameters"]) != (256, 44208, 36864)
        for s in stats.values()
    ) or any(
        stats["plain"][field] != stats["hinted"][field]
        for field in ("initial", "order")
    ):
        raise ValueError("Unmatched training budget")
    torch.cuda.synchronize()
    fit_s = time.perf_counter() - begin
    print("fit", round(fit_s, 2), flush=True)
    timings = {}
    outputs = {}
    for name, state in states.items():
        file = out / (name + ".pt")
        torch.save(state, file)
        restored = torch.load(file, map_location="cpu", weights_only=True)
        model = training.restore(lm, restored, stats[name])
        for condition in ("plain",) if name == "plain" else ("direct", "permission"):
            outputs[condition], timings[condition] = generation.decode(
                model, dev[condition], stops=training.STOPS
            )
            print(
                "decoded", condition, round(timings[condition]["wall_s"], 2), flush=True
            )
    if audit.model_hash(lm) != BASE:
        raise ValueError("Decoder weights changed")
    np.savez(
        out / "replies.npz",
        **outputs,
        **choices,
        **{"train_" + k: v for k, v in margins.items()},
    )
    record = {
        "study": STUDY,
        "job": job,
        "source": source,
        "device": device,
        "frozen": BASE,
        "fit_s": fit_s,
        "training": stats,
        "timing": timings,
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
        worker(
            args.job,
            args.study,
            args.source,
            Path("/content"),
            Path("/content/results"),
        )
        return
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--launch", action="store_true")
    modes.add_argument("--preview", action="store_true")
    launch(parser.parse_args().preview)


if __name__ == "__main__":
    main()
