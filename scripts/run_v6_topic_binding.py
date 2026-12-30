import argparse
import json
import os
import re
import tempfile
import time
import uuid
from pathlib import Path

if __package__:
    from scripts import run_v6_scope_transfer as p48
else:
    import run_v6_scope_transfer as p48

HERE = Path("scripts/run_v6_topic_binding.py")
ROOT = Path("out/encoder_v6/topic_binding")
PLAN = Path("experiments/encoder_v6/topic_binding_plan.json")
PRED = PLAN.with_name("topic_binding_predictions.json")
RESULT = PLAN.with_name("topic_binding_validation.json")
STUDY = "topic_binding"
PROTOCOL = "c2b084370f63dcc088b30d6e00f644ceb5c39d002fa69a1f8c702b4ad66fea33"
ORIGINAL = "49940a8582f0437e9f7f2728efea56d7"
PANELS = tuple(f"p{i}" for i in range(9))
ROWS = 960
TIMEOUT = 1800
TORCH = "2.14.1+cu130"
SEEDS = (296311, 296312, 296313)
TOKENS = (10533, 27083)
ARMS = p48.ARMS
PINS = {
    **p48.CODE,
    "run_v6_scope_transfer.py": "c6a0f047186db6684e34f777b949d86781164d48301c6c60fc2f0c4047f04e92",
    "v6_scope_fit.py": "cf7a7cf0b7af971a7c4b1ff3db00f9378aad1f4c317950ffa8acc91d00635e94",
}
WEIGHTS = {
    "grounded.pt": "bb072a3dd46a795108e922a9f17fa6333d01c215831a9fa6976b757edfe6f0e9",
    "cheap.pt": "cf178d4f72b5d272a4b7d1af16772fcce0e612a85577ff0ffb6440315fa8b661",
    "readers.pt": p48.ASSETS["readers.pt"],
    "reader.pt": p48.ASSETS["reader.pt"],
}
FILES = {
    HERE.name: HERE,
    p48.HERE.name: p48.HERE,
    **{k: p48.FILES[k] for k in (*p48.CODE, "v6_scope_fit.py", "readers.pt", "reader.pt")},
    **{k: p48.folder(ORIGINAL) / k for k in ("grounded.pt", "cheap.pt")},
    **{f"{p}.npz": ROOT / "inputs" / f"{p}.npz" for p in PANELS},
}
sha = p48.sha


def folder(run):
    if type(run) is not str or not re.fullmatch("[a-f0-9]{32}", run):
        raise ValueError("Invalid P50 run")
    return ROOT / "runs" / run


def header(files, inputs):
    if (
        not isinstance(files, dict) or set(files) != set(FILES)
        or any(files[k] != expected for k, expected in (PINS | WEIGHTS).items())
        or any(type(v) is not str or not re.fullmatch("[a-f0-9]{64}", v) for v in (*files.values(), inputs))
    ):
        raise ValueError("Missing or unregistered P50 inference asset")
    return {
        "study": STUDY, "protocol": PROTOCOL, "inputs": inputs,
        "trainer": files[HERE.name], "files": files,
        "tokenizer": {"config.json": p48.CONFIG}, "model": p48.MODEL,
        "backbone": p48.BASE,
    }


def signature():
    from scripts import v6_topic_binding_inputs as inputs
    from scripts.v6_prosem import committed

    pin, receipt = inputs.frozen()
    files = {k: committed(p) if k.endswith(".py") else sha(p) for k, p in FILES.items()}
    if any(files[f"{k}.npz"] != receipt["tables"][k]["sha"] for k in PANELS):
        raise ValueError("Unbound P50 prompt table")
    return header(files, pin)


def verify(root, source, study):
    marker = root / "source.json"
    if marker.resolve() != marker or sha(marker) != source or study != STUDY:
        raise ValueError("Unknown P50 source")
    meta = json.loads(marker.read_bytes())
    if meta != header(meta["files"], meta["inputs"]):
        raise ValueError("Changed P50 run header")
    for name, expected in meta["files"].items():
        path = root / name
        if path.resolve() != path or sha(path) != expected:
            raise ValueError(f"P50 staged file changed: {name}")
    return meta


def summary(data):
    import numpy as np

    if set(data) != {"ids", "cue", "prior", "current"} or any(
        type(x) is not np.ndarray for x in data.values()
    ):
        raise ValueError("Expected blinded input fields only")
    ids, cues = data["ids"], data["cue"]
    if (
        ids.dtype != np.int64 or ids.shape != (ROWS, 192)
        or ids.min() < -1 or ids.max() >= 248320
        or cues.dtype != np.int64 or cues.shape != (ROWS,)
        or cues.min() < 0 or cues.max() > 2
        or np.bincount(cues, minlength=3).tolist() != [320] * 3
    ):
        raise ValueError("Invalid P50 IDs, cues or support")
    valid = ids >= 0
    sizes = valid.sum(1)
    if not np.array_equal(valid, np.arange(192) < sizes[:, None]):
        raise ValueError("P50 prompt padding must be trailing")
    last = np.full(ROWS, -1)
    for role in ("prior", "current"):
        mask = data[role]
        if (
            mask.shape != ids.shape or mask.dtype != bool
            or not mask.any(1).all() or np.any(mask & ~valid)
        ):
            raise ValueError("Invalid P50 role mask")
        begin = mask.argmax(1)
        end = 192 - mask[:, ::-1].argmax(1)
        if (begin <= last).any() or not np.array_equal(mask.sum(1), end - begin):
            raise ValueError("Expected ordered, separated, contiguous P50 user turns")
        last = end
    return {
        "rows": ROWS, "longest": int(sizes.max()), "tokens": int(sizes.sum()),
        "cues": np.bincount(cues, minlength=3).tolist(),
    }


def read_table(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as source:
        if len(source.files) != 4 or set(source.files) != {"ids", "prior", "current", "cue"}:
            raise ValueError("Unexpected fields in P50 upload")
        result = dict(source)
    summary(result)
    return result


def table(root, name):
    if name not in PANELS:
        raise ValueError("Unknown P50 panel")
    return read_table(root / (name + ".npz"))


def validate(values):
    import numpy as np

    if set(values) != set(ARMS) or any(
        type(x) is not np.ndarray or x.shape != (ARMS[name], ROWS)
        or x.dtype != np.float32 or not np.isfinite(x).all()
        for name, x in values.items()
    ):
        raise ValueError("Incomplete or invalid P50 margins")


def replay(first, again, hidden, repeated):
    validate(first)
    validate(again)
    if (
        not isinstance(hidden, str) or not re.fullmatch("[0-9a-f]{64}", hidden)
        or hidden != repeated or any(first[k].tobytes() != again[k].tobytes() for k in ARMS)
    ):
        raise ValueError("Changed layer-20 features or margins after restore")


def read_margins(path):
    import numpy as np

    if path.is_symlink() or path.stat().st_size > 2_000_000:
        raise ValueError("Unexpected P50 prediction file")
    expected = {f"{p}_{arm}" for p in PANELS for arm in ARMS}
    with np.load(path, allow_pickle=False) as f:
        if len(f.files) != len(expected) or set(f.files) != expected:
            raise ValueError("Missing or duplicate P50 prediction rows")
        panels = {p: {k: f[f"{p}_{k}"] for k in ARMS} for p in PANELS}
    for values in panels.values():
        validate(values)
    return panels


def launch(preview):
    from scripts import v6_frozen_job as remote
    from scripts.v6_study_job import execute

    if not preview and (PRED.exists() or RESULT.exists()):
        raise FileExistsError("P50 predictions are already locked")
    run = uuid.uuid4().hex
    meta = signature()
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "preview" if preview else folder(run)
        work = Path(directory) / "source"
        work.mkdir()
        cmd = remote.stage(
            work, target, "topicbinding", run, HERE, FILES, meta,
            p48.MODEL["transformers"], TIMEOUT,
        )
        pin = sha(target / "source.json")
        verify(work.resolve(), pin, STUDY)
        uploads = [cmd[i + 1] for i, v in enumerate(cmd) if v == "--upload"]
        allowed = sorted({Path(k).parts[0] for k in FILES} | {"source.json"})
        if (
            uploads != [f"{work / k}:/content/{k}" for k in allowed]
            or cmd[:6] != ["colab-pool", "run", "--account", "auto", "--gpu", "T4"]
            or cmd[-6:] != ["--job", run, "--study", STUDY, "--source", pin]
            or cmd[cmd.index("--download") + 1] != f"/content/results:{target}"
            or "--download-on-fail" not in cmd
        ):
            raise ValueError("Unregistered P50 worker arguments")
        print(STUDY, run, len(uploads), pin, flush=True)
        if not preview:
            execute(cmd)
            proof = json.loads((target / "complete.json").read_bytes())
            if proof["job"] != run or proof["source"] != pin:
                raise ValueError("Missing or changed P50 worker receipt")


def worker(run, study, source, root, out):
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false",
    )
    start = time.perf_counter()
    folder(run)
    meta = verify(root, source, study)
    import numpy as np
    import torch
    import transformers
    import v6_prosem_qwen_gpu as qa
    import v6_reply_reduction as audit
    import v6_scope_fit as scope

    device = torch.cuda.get_device_name()
    if (
        "T4" not in device or torch.cuda.device_count() != 1
        or str(torch.__version__) != TORCH or transformers.__version__ != p48.MODEL["transformers"]
        or scope.TOKENS != TOKENS or scope.SEEDS != SEEDS or scope.ARMS != ARMS
    ):
        raise ValueError("Changed P50 backbone runtime or reader contract")
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Existing P50 worker output")
    lm = qa.load_model(meta["model"], meta)
    if audit.model_hash(lm) != p48.BASE:
        raise ValueError("Changed P48 backbone")
    embedding = scope._contract(lm)
    identity = scope._stamp([lm])
    states = {
        k: torch.load(root / k, map_location="cpu", weights_only=True)
        for k in WEIGHTS
    }

    def predict(rows):
        begin = time.perf_counter()
        current = scope._restore(states["grounded.pt"], states["cheap.pt"], embedding.device)
        previous = scope._restore(states["readers.pt"], states["reader.pt"], embedding.device)
        values, features = scope._predict(lm, embedding, rows, current, previous)
        torch.cuda.synchronize()
        if scope._stamp([lm]) != identity:
            raise ValueError("Qwen changed during frozen P50 inference")
        return values, features, time.perf_counter() - begin

    margins, stats = {}, {}
    for name in PANELS:
        data = table(root, name)
        values, tap, elapsed = predict(data)
        again, check, repeated = predict(data)
        replay(values, again, tap, check)
        stats[name] = summary(data) | {
            "features_sha256": tap, "seconds": elapsed, "replay_seconds": repeated,
            "exact": True,
        }
        margins[name] = values
        print("replayed", name, round(elapsed + repeated, 3), flush=True)
    if audit.model_hash(lm) != p48.BASE or verify(root, source, study) != meta:
        raise ValueError("P50 input or backbone changed")
    path = out / "margins.npz"
    with path.open("xb") as stream:
        np.savez(stream, **{f"{p}_{k}": x for p, t in margins.items() for k, x in t.items()})
    for p, values in read_margins(path).items():
        digest = stats[p]["features_sha256"]
        replay(values, margins[p], digest, digest)
    record = {
        "study": study, "job": run, "source": source, "device": device, "frozen": p48.BASE,
        "torch": str(torch.__version__), "transformers": transformers.__version__,
        "peak_bytes": torch.cuda.max_memory_allocated(), "seconds": time.perf_counter() - start,
        "seeds": list(SEEDS), "action_tokens": list(TOKENS), "tables": stats,
        "margins": sha(path),
    }
    with (out / "complete.json").open("x") as stream:
        json.dump(record, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print("complete", run, round(record["seconds"], 2), flush=True)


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
