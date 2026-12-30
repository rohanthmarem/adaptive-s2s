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
    from scripts import v6_scope_router_tables as packets
else:
    import run_v6_scope_transfer as p48
    import v6_scope_router_tables as packets


STUDY = "scope_router"
PROTOCOL = "e03301f9d16a5596c81896956f4160049f5ad94282d11cad14ff0344c5bfb767"
HERE = Path("scripts/run_v6_scope_router.py")
ROOT = Path("out/encoder_v6/scope_router")
PLAN = Path("experiments/encoder_v6/scope_router_plan.json")
PRED = PLAN.with_name("scope_router_predictions.json")
RESULT = PLAN.with_name("scope_router_validation.json")
LINK = PLAN.with_name("scope_router_p50.json")
TIMEOUT = 3600
TORCH = "2.14.1+cu130"
SEEDS = (296311, 296312, 296313)
TOKENS = (10533, 27083)
ARMS = ("routed", "outcome", "no_query", "polarity")
INTERVENTIONS = ("swap_values", "uniform", "drop_query")
TRACE = ("weights", "values")
ORIGINAL = "49940a8582f0437e9f7f2728efea56d7"
PINS = {
    **p48.CODE,
    "run_v6_scope_transfer.py": "c6a0f047186db6684e34f777b949d86781164d48301c6c60fc2f0c4047f04e92",
    "v6_scope_fit.py": "cf7a7cf0b7af971a7c4b1ff3db00f9378aad1f4c317950ffa8acc91d00635e94",
}
WEIGHTS = {
    "grounded.pt": "bb072a3dd46a795108e922a9f17fa6333d01c215831a9fa6976b757edfe6f0e9",
    "cheap.pt": "cf178d4f72b5d272a4b7d1af16772fcce0e612a85577ff0ffb6440315fa8b661",
    "readers.pt": p48.ASSETS["readers.pt"], "reader.pt": p48.ASSETS["reader.pt"],
}
FILES = {
    HERE.name: HERE, p48.HERE.name: p48.HERE,
    **{k: p48.FILES[k] for k in (*p48.CODE, "v6_scope_fit.py", "readers.pt", "reader.pt")},
    **{k: p48.folder(ORIGINAL) / k for k in ("grounded.pt", "cheap.pt")},
    **{f"v6_scope_router_{k}.py": HERE.with_name(f"v6_scope_router_{k}.py") for k in ("fit", "witness", "tables")},
    "inkling_duplex/scope_router.py": Path("src/inkling_duplex/scope_router.py"),
    **{f"{p}.npz": ROOT / "inputs" / f"{p}.npz" for p in packets.ROWS},
}
sha = p48.sha


def folder(run):
    if type(run) is not str or not re.fullmatch("[a-f0-9]{32}", run):
        raise ValueError("Invalid P53 run ID")
    return ROOT / "runs" / run


def header(files, pin):
    if (
        type(files) is not dict or files.keys() != FILES.keys()
        or any(files[k] != v for k, v in (PINS | WEIGHTS).items())
        or any(type(x) is not str or not re.fullmatch("[a-f0-9]{64}", x) for x in (*files.values(), pin))
    ):
        raise ValueError("Missing or changed registered P53 source")
    return {
        "study": STUDY, "protocol": PROTOCOL, "inputs": pin, "trainer": files[HERE.name],
        "files": files, "tokenizer": {"config.json": p48.CONFIG},
        "model": p48.MODEL, "backbone": p48.BASE,
    }


def signature():
    from scripts import v6_scope_router_inputs as inputs
    from scripts.v6_prosem import committed

    pin, receipt = inputs.frozen()
    files = {k: committed(p) if k.endswith(".py") else sha(p) for k, p in FILES.items()}
    if any(files[k + ".npz"] != receipt["tables"][k]["sha"] for k in packets.ROWS):
        raise ValueError("Unsealed P53 input table")
    return header(files, pin)


def verify(root, source, study):
    marker = root / "source.json"
    if marker.resolve() != marker or sha(marker) != source or study != STUDY:
        raise ValueError("Wrong P53 job signature")
    meta = json.loads(marker.read_bytes())
    if meta != header(meta["files"], meta["inputs"]):
        raise ValueError("Changed P53 header")
    for name, expected in meta["files"].items():
        path = root / name
        if path.resolve() != path or sha(path) != expected:
            raise ValueError(f"Unbound P53 asset {name}")
    return meta


def schema(panel):
    n = packets.ROWS[panel]
    shapes = {k: (len(SEEDS), n) for k in (*ARMS, *INTERVENTIONS)}
    shapes.update({k: (len(SEEDS), n, packets.N_SLOTS.get(panel, 3)) for k in TRACE})
    if panel in packets.PAIRED:
        shapes.update({k: (len(SEEDS), n) for k in packets.CONTROL})
    if panel in packets.PRIMARY:
        shapes.update({k: (count, n) for k, count in p48.ARMS.items()})
    return shapes


def validate(panel, scores):
    import numpy as np

    shapes = schema(panel)
    if scores.keys() != shapes.keys() or any(
        type(x) is not np.ndarray or x.shape != shapes[k] or x.dtype != np.float32 or not np.isfinite(x).all()
        for k, x in scores.items()
    ):
        raise ValueError("Invalid P53 scores, diagnostics or support")
    weights = scores["weights"].astype(np.float64)
    values = scores["values"].astype(np.float64)
    products = weights * values
    error = np.abs(products.sum(-1) - scores["routed"])
    limit = np.finfo(np.float32).eps * 8 * (1 + np.abs(products).sum(-1))
    if (
        (weights < 0).any() or (weights > 1).any() or (error > limit).any()
        or np.max(np.abs(weights.sum(-1) - 1)) > 1e-6
        or not np.allclose(values.mean(-1), scores["uniform"], rtol=1e-5, atol=1e-5)
    ):
        raise ValueError("Invalid routing weights or action reconstruction")


def verify_controls(table, scores):
    import numpy as np

    indices = packets.controls(table)
    if any(not np.array_equal(scores[name], scores["routed"][:, ix]) for name, ix in indices.items()):
        raise ValueError("Mismatched cue or topic intervention")
    if not np.allclose(scores["weights"], scores["weights"][:, indices["neutral"]], rtol=0, atol=1e-6):
        raise ValueError("Routing depended on delivery")
    for name in ("no_query", "drop_query", "uniform", "values"):
        if not np.allclose(scores[name], scores[name][:, indices["word_swap"]], rtol=1e-5, atol=1e-5):
            raise ValueError("Query reached a sentence value or query-free control")
    if not np.array_equal(scores["neutral"] > 0, scores["no_tag"] > 0):
        raise ValueError("Untagged requests must use the neutral action")


def read_margins(path):
    import numpy as np

    expected = {f"{p}_{k}" for p in packets.PANELS for k in schema(p)}
    if path.resolve() != path.absolute() or not 0 < path.stat().st_size <= 8_000_000:
        raise ValueError("Invalid P53 prediction archive")
    with np.load(path, allow_pickle=False) as archive:
        if len(archive.files) != len(expected) or set(archive.files) != expected:
            raise ValueError("Missing or duplicate P53 predictions")
        panels = {p: {k: archive[f"{p}_{k}"] for k in schema(p)} for p in packets.PANELS}
    for p, scores in panels.items():
        validate(p, scores)
    return panels


def replay(panel, current, again):
    validate(panel, current)
    validate(panel, again)
    if any(current[k].tobytes() != again[k].tobytes() for k in current):
        raise ValueError("P53 margin, diagnostic or intervention replay changed")


def launch(preview):
    from scripts import v6_crosswave_assignment as assignment
    from scripts import v6_frozen_job as remote

    if not preview and (
        any(p.exists() for p in (PRED, RESULT, LINK)) or any((ROOT / "runs").glob("*/complete.json"))
    ):
        raise FileExistsError("P53 already has a completed run or prediction seal")
    run = uuid.uuid4().hex
    meta = signature()
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "preview" if preview else folder(run)
        work = Path(directory) / "source"
        work.mkdir()
        cmd = remote.stage(
            work, target, "scoperouter", run, HERE, FILES, meta,
            p48.MODEL["transformers"], TIMEOUT,
        )
        pin = sha(target / "source.json")
        verify(work.resolve(), pin, STUDY)
        uploads = [cmd[i + 1] for i, token in enumerate(cmd) if token == "--upload"]
        allowed = sorted({Path(k).parts[0] for k in FILES} | {"source.json"})
        if (
            uploads != [f"{work / k}:/content/{k}" for k in allowed]
            or cmd[:6] != ["colab-pool", "run", "--account", "auto", "--gpu", "T4"]
            or cmd[-6:] != ["--job", run, "--study", STUDY, "--source", pin]
            or cmd[cmd.index("--timeout") + 1] != str(TIMEOUT)
            or cmd[cmd.index("--download") + 1] != f"/content/results:{target}"
            or "--download-on-fail" not in cmd
        ):
            raise ValueError("Unregistered P53 worker arguments")
        print(STUDY, run, len(uploads), pin, flush=True)
        if not preview:
            assignment.execute(cmd)
            record = json.loads((target / "complete.json").read_bytes())
            if record["job"] != run or record["source"] != pin:
                raise ValueError("Missing or unbound worker receipt")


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
    import v6_scope_router_fit as fit

    scope = fit.scope
    device = torch.cuda.get_device_name()
    if (
        "T4" not in device or torch.cuda.device_count() != 1 or str(torch.__version__) != TORCH
        or transformers.__version__ != p48.MODEL["transformers"] or scope.TOKENS != TOKENS
        or scope.SEEDS != SEEDS or scope.ARMS != p48.ARMS or fit.ARMS != ARMS
        or fit.EPOCHS != 12 or fit.BATCH != 64
    ):
        raise ValueError("Unexpected P53 runtime or reader contract")
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Existing P53 worker output")
    tables = {k: packets.read(root / f"{k}.npz", k) for k in packets.ROWS}
    packets.disjoint(tables)
    stats = {k: packets.validate(k, t) for k, t in tables.items()}
    lm = qa.load_model(meta["model"], meta)
    if scope.audit.model_hash(lm) != p48.BASE:
        raise ValueError("Changed Qwen backbone")
    embedding = scope._contract(lm)
    identity = scope._stamp([lm])
    checkpoint = out / "router.pt"
    margins = out / "margins.npz"

    def elapsed(since):
        torch.cuda.synchronize()
        if scope._stamp([lm]) != identity:
            raise ValueError("Backbone changed during the P53 run")
        return time.perf_counter() - since

    def train(table):
        inputs, y, shuffled, selected = packets.training(table)
        begin = time.perf_counter()
        features = fit.extract(lm, embedding, inputs)
        stats["train"]["features"] = {"router": features.fingerprint()}
        stats["train"]["seconds"] = elapsed(begin)
        begin = time.perf_counter()
        states, report = fit.fit(features, y, shuffled, selected)
        stats["train"]["fit_seconds"] = elapsed(begin)
        with checkpoint.open("xb") as stream:
            torch.save(states, stream)
        return report

    training = train(tables.pop("train"))
    print("trained", round(stats["train"]["fit_seconds"], 3), flush=True)
    old = {k: torch.load(root / k, map_location="cpu", weights_only=True) for k in WEIGHTS}

    def predict(panel):
        begin = time.perf_counter()
        states = torch.load(checkpoint, map_location="cpu", weights_only=True)
        values, stamps = fit.predict_panel(lm, tables[panel], panel, states, old)
        return values, stamps, elapsed(begin)

    panels = {}
    for panel in packets.PANELS:
        values, first, seconds = predict(panel)
        again, second, repeated = predict(panel)
        if first != second:
            raise ValueError("Changed P53 feature replay")
        replay(panel, values, again)
        if panel in packets.PAIRED:
            verify_controls(tables[panel], values)
        stats[panel].update(features=first, seconds=seconds, replay_seconds=repeated, exact=True)
        panels[panel] = values
        print("replayed", panel, round(seconds + repeated, 3), flush=True)
    if scope.audit.model_hash(lm) != p48.BASE or verify(root, source, study) != meta:
        raise ValueError("P53 backbone or assets changed")
    with margins.open("xb") as stream:
        np.savez(stream, **{f"{p}_{k}": v for p, scores in panels.items() for k, v in scores.items()})
    for panel, saved in read_margins(margins).items():
        replay(panel, saved, panels[panel])
    record = {
        "study": study, "job": run, "source": source, "device": device, "frozen": p48.BASE,
        "torch": str(torch.__version__), "transformers": transformers.__version__,
        "peak_bytes": torch.cuda.max_memory_allocated(), "seconds": time.perf_counter() - start,
        "seeds": list(SEEDS), "action_tokens": list(TOKENS), "tables": stats, "training": training,
        "outputs": {p.name: sha(p) for p in (margins, checkpoint)},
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
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--launch", action="store_true")
    mode.add_argument("--preview", action="store_true")
    launch(parser.parse_args().preview)


if __name__ == "__main__":
    main()
