import argparse
import hashlib
import json
import os
import re
import tempfile
import time
import uuid
from pathlib import Path

HERE = Path("scripts/run_v6_scope_transfer.py")
PLAN = Path("experiments/encoder_v6/scope_execution_plan.json")
PRED = PLAN.with_name("scope_predictions.json")
ROOT = Path("out/encoder_v6/scope_transfer")
STUDY = "scope_transfer"
BASE = "e65b8cf77b76236bbe3b9e3c3e7c8826e849798ea4c46fff9d82e3a5d3cfdf6d"
PROTOCOL = "231679eb71a50361ee8207da2d765576daf97d9c510904482b19c4bbc3f03647"
SEALED = "13a9cb03e9d91010662ecfead7d95e70f77cf5c4144534ad0b9f2d0d2063efce"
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
CONFIG = "b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204"
PANELS = {"p48": 960, "p43": 512, "p44": 1152, "p45": 126}
ARMS = {
    "attention": 3,
    "mean": 3,
    "shuffled": 3,
    "reader": 3,
    "reader_shuffled": 3,
    "p43_attention": 3,
    "p43_mean": 3,
    "p43_shuffled": 3,
    "p44_reader": 3,
    "p44_reader_shuffled": 3,
    "base": 1,
}
ASSETS = {
    "reader.pt": "69dd82355aa257a5aae44aa6f6161381334c4e6bc5ad161d900dbb876602668e",
    "readers.pt": "0ab78ea61f42c17c24fa3a541aacdc2255613a3b1f633489f5f34248e5015aa2",
    "p45.npz": "8347f421306442a747ec4621f7c31696283c5a53dc52d73356b8a9a280889c19",
    "p44.npz": "9d5b2ed4ff59f59d49fb7d3ebfcab1b39e999fe7a4a2f7ec33f11deec213eb25",
    "p43.npz": "c81e8942f33d7923289a35c8847a8d6166f847af52ce019a61bd41520d326935",
    "p48.npz": "5dbb86da4893d2881723e1924f51b7da52e6d221eefbcf442d65674cc14f8c99",
    "train.npz": "d98a96d87d5f8d20ccc069384ea4dbff4f05a6c36cceac5c9a762747bd916df7",
}
CODE = {
    "v6_grounded_extract.py": "2afe8e183cbca0b3cb8069a780948639c2b3174087d3891b7bc2c1ed72737b6b",
    "v6_grounded_fit.py": "fbe03ec450a2ef7034a39084a55dd280297aa3ed707fb78ded2352cec3abea46",
    "v6_rule_reader_fit.py": "e9121e1762892cb06e39ef8f6d96f5a636563f328cbca01ee05e70e4b13eca4d",
    "v6_prosem_qwen_gpu.py": "0b91c6503ce755aa1cb30cb793ea199e72b4f5852031a5347a17ff228575e9db",
    "v6_reply_reduction.py": "a0b17f91b347ab1c7ccf22666bc88093d3b908fa56b27be2abe9312b77cd630d",
    "inkling_duplex/grounded.py": "e3865de1c5aac9fe01a3d4e2fda73f7ad70869c3f5d98586e3526db61d338551",
    "inkling_duplex/rule_reader.py": "dd0ddb4f1838fa624c08cf0ad33d2ec929ee58f460d7849e2664237b56357733",
    "inkling_duplex/utterance_bridge.py": "78188d9bd68cd8e1c99c4509c19bfba4eeb87a5c22ef0efbbe75813cd210b348",
    "inkling_duplex/qwen_audio_bridge.py": "b6efbfa6aca279c4a502866e881a33271a78abc5988da315acbf8d6d41f4b3bf",
    "adaptive_s2s/audio_hnet.py": "0c2f323cdc87a1c7a43430a4b63eac838ebf280d9146099bd32e50f601a2927a",
    "adaptive_s2s/utterance_tokens.py": "e8fe658769f285e67471c886a561be2a691ad24b0a8171e31399ca8271767725",
}
FILES = {
    HERE.name: HERE,
    "v6_scope_fit.py": HERE.with_name("v6_scope_fit.py"),
    **{k: Path("src" if "/" in k else "scripts") / k for k in CODE},
    "reader.pt": Path(
        "out/encoder_v6/rule_transfer/runs/0939de4e2c6045cea3954f8bc55b7315/reader.pt"
    ),
    "readers.pt": Path(
        "out/encoder_v6/grounded/runs/fc011d2d471743019fb3332501b6ad80/readers.pt"
    ),
    "p45.npz": Path("out/encoder_v6/choice/prompts.npz"),
    "p44.npz": Path("out/encoder_v6/rule_transfer/original.npz"),
    "p43.npz": Path("out/encoder_v6/grounded/original.npz"),
    "p48.npz": Path("out/encoder_v6/scope_inputs/original.npz"),
    "train.npz": Path("out/encoder_v6/scope_inputs/train.npz"),
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def folder(job):
    if not re.fullmatch("[0-9a-f]{32}", job):
        raise ValueError("Invalid scope transfer run")
    return ROOT / "runs" / job


def header(files):
    if (
        set(files) != set(FILES)
        or any(files[k] != v for k, v in (ASSETS | CODE).items())
        or any(not re.fullmatch("[0-9a-f]{64}", v) for v in files.values())
    ):
        raise ValueError("Scope assets differ from the registered tables")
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
        raise ValueError("Unknown scope transfer study")
    meta = json.loads(marker.read_bytes())
    if meta != header(meta["files"]):
        raise ValueError("Unexpected source record")
    for k, h in meta["files"].items():
        p = root / k
        if p.resolve() != p or sha(p) != h:
            raise ValueError(f"Input mismatch {k}")
    return meta


def signature():
    from scripts import v6_scope_inputs as data
    from scripts.v6_prosem import committed

    if committed(PLAN) != PROTOCOL or committed(data.INPUTS) != SEALED:
        raise ValueError("Different scope transfer protocol")
    plan = json.loads(PLAN.read_bytes())
    if any(committed(Path(k)) != v for k, v in plan["linked"].items()):
        raise ValueError("Changed protocol dependency")
    if plan["inputs"] != ASSETS or plan["code"] != CODE or plan["blinded"] != PANELS:
        raise ValueError("Different scope manifest")
    data.frozen()
    return header(
        {k: committed(v) if k.endswith(".py") else sha(v) for k, v in FILES.items()}
    )


def table(root, name):
    import numpy as np

    expected = {"ids", "prior", "current", "cue"}
    if name == "train":
        expected.update(("target", "shuffled"))
    elif name not in PANELS:
        raise ValueError("Unknown scope panel")
    with np.load(root / (name + ".npz"), allow_pickle=False) as f:
        if set(f.files) != expected or len(f.files) != len(expected):
            raise ValueError(
                "Expected blind test tables and a separate labeled train table"
            )
        return dict(f)


def read_margins(path):
    import numpy as np

    if path.is_symlink() or path.stat().st_size > 2_000_000:
        raise ValueError("Unexpected margin file")
    result = {}
    with np.load(path, allow_pickle=False) as f:
        if len(f.files) != len(PANELS) * len(ARMS) or set(f.files) != {
            f"{p}_{k}" for p in PANELS for k in ARMS
        }:
            raise ValueError("Missing or extra margin rows")
        for name, n in PANELS.items():
            result[name] = {}
            for arm, seeds in ARMS.items():
                x = f[f"{name}_{arm}"]
                if (
                    x.shape != (seeds, n)
                    or x.dtype != np.float32
                    or not np.isfinite(x).all()
                ):
                    raise ValueError("Invalid scope margin")
                result[name][arm] = x
    return result


def launch(preview):
    from scripts import v6_frozen_job as remote
    from scripts.v6_study_job import execute

    if PRED.exists() and not preview:
        raise FileExistsError("Scope predictions already frozen")
    key = uuid.uuid4().hex
    meta = signature()
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "preview" if preview else folder(key)
        work = Path(directory) / "source"
        work.mkdir()
        cmd = remote.stage(
            work,
            target,
            "scopetransfer",
            key,
            HERE,
            FILES,
            meta,
            MODEL["transformers"],
            3600,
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
            raise ValueError("Unexpected scope transfer launch")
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
    import v6_prosem_qwen_gpu as qa
    import v6_reply_reduction as audit
    import v6_scope_fit as scope

    device = torch.cuda.get_device_name()
    if (
        "T4" not in device
        or transformers.__version__ != MODEL["transformers"]
        or scope.PANELS != PANELS
        or scope.ARMS != ARMS
    ):
        raise ValueError("Unexpected scope environment")
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Found previous results")
    lm = qa.load_model(meta["model"], meta)
    if audit.model_hash(lm) != BASE:
        raise ValueError("Unexpected backbone")

    def state(name):
        return torch.load(root / name, map_location="cpu", weights_only=True)

    def progress(stage, seconds):
        print("scope", stage, round(seconds, 3), flush=True)

    weights, margins, stats = scope.run(
        lm,
        table(root, "train"),
        {k: table(root, k) for k in PANELS},
        state("readers.pt"),
        state("reader.pt"),
        progress=progress,
    )
    if audit.model_hash(lm) != BASE or verify(root, source, study) != meta:
        raise ValueError("Backbone or inputs changed")
    for k in ("grounded", "cheap"):
        torch.save(weights[k], out / (k + ".pt"))
    saved = out / "margins.npz"
    np.savez(
        saved,
        **{f"{panel}_{k}": v for panel, t in margins.items() for k, v in t.items()},
    )
    for panel, t in read_margins(saved).items():
        if any(v.tobytes() != margins[panel][k].tobytes() for k, v in t.items()):
            raise ValueError("Margin round trip changed")
    record = {
        "study": STUDY,
        "job": job,
        "source": source,
        "device": device,
        "frozen": BASE,
        "stats": stats,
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
