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

import numpy as np

HERE = Path("scripts/v6_tone_memory_export.py")
WORK = Path("out/encoder_v6/tone_memory_export")
PLAN = Path("experiments/encoder_v6/tone_memory_plan.json")
SEALED = PLAN.with_name("tone_memory_export.json")
STUDY = "tone_memory_export"
COUNTS = {"train": 320, "p45": 42, "novel": 168}
WIDTH = 1024
TOKENS = (10533, 27083)
MODEL = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
VERSION = "5.27.1"
CONFIG = "b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204"
BASE = "e65b8cf77b76236bbe3b9e3c3e7c8826e849798ea4c46fff9d82e3a5d3cfdf6d"
CODE = {
    HERE.name: HERE,
    "v6_reply_reduction.py": Path("scripts/v6_reply_reduction.py"),
    "inkling_duplex/tone_memory.py": Path("src/inkling_duplex/tone_memory.py"),
}
NAMES = set(CODE) | {f"{k}.npz" for k in COUNTS}


def sha(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError("Expected a regular file")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def folder(job):
    if not re.fullmatch("[0-9a-f]{32}", job):
        raise ValueError("Invalid export identifier")
    return WORK / job


def header(files):
    if set(files) != NAMES or not all(
        re.fullmatch("[0-9a-f]{64}", x) for x in files.values()
    ):
        raise ValueError("Unexpected export inputs")
    return {"study": STUDY, "trainer": files[HERE.name], "files": files}


def sources():
    from scripts import v6_tone_memory_inputs as inputs
    from scripts.v6_prosem import committed

    manifest = inputs.frozen()
    plan = json.loads(PLAN.read_bytes())
    config = plan["backbone"]
    spec = plan["extraction"]
    if (
        config["model"] != MODEL
        or config["revision"] != REVISION
        or config["transformers"] != VERSION
        or config["hidden"] != WIDTH
        or spec["model_hash"] != BASE
        or spec["config_sha256"] != CONFIG
        or plan["prompts"]["counts"] != COUNTS
        or inputs.TOKENS != TOKENS
    ):
        raise ValueError("Frozen Qwen or prompt contract changed")
    files = CODE | {f"{k}.npz": inputs.WORK / f"{k}.npz" for k in COUNTS}
    pins = {k: committed(v) for k, v in CODE.items()}
    pins.update({f"{k}.npz": manifest["tables"][k]["sha"] for k in COUNTS})
    return files, header(pins)


def verify(root, source):
    path = root / "source.json"
    if sha(path) != source:
        raise ValueError("Changed source receipt")
    spec = header({k: sha(root / k) for k in NAMES})
    if json.loads(path.read_bytes()) != spec:
        raise ValueError("Mismatched anonymous packet")
    return spec


def read_table(root, split):
    with np.load(root / f"{split}.npz", allow_pickle=False) as table:
        if len(table.files) != 3 or set(table.files) != {"ids", "prior", "current"}:
            raise ValueError("Only tokens and two text masks may be exported")
        ids = table["ids"]
        if (
            ids.shape != (COUNTS[split], 192)
            or ids.dtype != np.int64
            or ids.min() < -1
            or ids.max() >= 248320
            or any(
                table[k].shape != ids.shape
                or table[k].dtype != np.bool_
                or (table[k] & (ids < 0)).any()
                for k in ("prior", "current")
            )
        ):
            raise ValueError("Unexpected token or mask layout")
        return ids


def validate(data):
    shapes = {k: (n, WIDTH) for k, n in COUNTS.items()}
    shapes.update(norm=(WIDTH,), eps=(), head=(2, WIDTH))
    if (
        set(data) != set(shapes)
        or any(
            v.dtype != (np.float64 if k == "eps" else np.float16)
            or v.shape != shapes[k]
            or not np.isfinite(v).all()
            for k, v in data.items()
        )
        or float(data["eps"]) != 1e-6
    ):
        raise ValueError("Invalid frozen text tensors")


def extract(model, ids, adapter):
    import torch
    from torch.nn import functional as F

    sizes = (ids >= 0).sum(1)
    if (
        not len(ids)
        or sizes.min() == 0
        or not np.array_equal(ids >= 0, np.arange(ids.shape[1]) < sizes[:, None])
    ):
        raise ValueError("Expected right-padded prompts")
    norm = model.model.norm
    head = model.get_output_embeddings()
    device = head.weight.device
    tokens = torch.tensor(TOKENS, device=device)
    rows = head.weight.index_select(0, tokens).float()
    raw = np.empty((len(ids), WIDTH), np.float16)
    pending = []
    max_error = 0.0
    margin_error = 0.0
    compact_changes = 0
    cpu_rows = rows.cpu()
    cpu_scale = 1 + norm.weight.detach().float().cpu()

    def save(module, args):
        pending.append(args[0].detach().clone())

    def normalize(value, scale):
        y = value.float()
        scaled = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + norm.eps)
        return (scaled * scale).half()

    with torch.inference_mode():
        handle = norm.register_forward_pre_hook(save)
        try:
            for n in np.unique(sizes):
                index = np.flatnonzero(sizes == n)
                for start in range(0, len(index), 16):
                    ix = index[start : start + 16]
                    x = torch.from_numpy(ids[ix, :n]).to(device)
                    grid = model.model(input_ids=x, use_cache=False).last_hidden_state
                    if len(pending) != 1:
                        raise ValueError("Expected a single final RMSNorm")
                    native = pending.pop()
                    if native.dtype != torch.float16 or native.shape != (
                        *x.shape,
                        WIDTH,
                    ):
                        raise ValueError("Unexpected text state")
                    if not torch.equal(
                        normalize(native, 1 + norm.weight.float()), grid
                    ):
                        raise ValueError(
                            "Native RMSNorm differs from exported reconstruction"
                        )
                    before = native[:, -1].contiguous().cpu()
                    raw[ix] = before.numpy()
                    final = grid[:, -1]
                    direct = head(final).index_select(1, tokens).float().cpu()
                    restored = normalize(before, cpu_scale)
                    compact_changes += (restored != final.cpu()).sum().item()
                    pair = F.linear(restored.float(), cpu_rows)
                    error = (direct - pair).abs()
                    if (
                        not torch.isfinite(error).all()
                        or (error > (direct.abs() + 1) / 1024).any()
                    ):
                        raise ValueError("Native token comparison failed")
                    max_error = max(max_error, error.max().item())
                    gap = (direct.diff(dim=1) - pair.diff(dim=1)).abs().max().item()
                    margin_error = max(margin_error, gap)
        finally:
            handle.remove()
        state = torch.from_numpy(raw).to(device)
        probe = torch.linspace(-1, 1, 5 * 192, device=device).reshape(1, 5, 192)
        probe = probe.expand(len(state), -1, -1)
        for enabled in (False, True):
            result = adapter(state, probe, enabled=enabled)
            if not torch.equal(result, state) or not torch.equal(
                norm(result), norm(state)
            ):
                raise ValueError("Non-identity audio bypass")
    return raw, {
        "rows": len(ids),
        "tokens": int(sizes.sum()),
        "zero": 0,
        "disabled": 0,
        "compact_changed_coordinates": compact_changes,
        "logit_error": max_error,
        "margin_error": margin_error,
    }


def load():
    import torch
    from huggingface_hub import snapshot_download
    from transformers import Qwen3_5ForCausalLM

    path = Path(
        snapshot_download(
            MODEL,
            revision=REVISION,
            allow_patterns=[
                "*.safetensors",
                "model.safetensors.index.json",
                "config.json",
                "generation_config.json",
            ],
        )
    )
    with (path / "config.json").open("rb") as f:
        if (
            path.name != REVISION
            or hashlib.file_digest(f, "sha256").hexdigest() != CONFIG
        ):
            raise ValueError("Unexpected Qwen revision")
    model, report = Qwen3_5ForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        attn_implementation="sdpa",
        dtype=torch.float16,
        output_loading_info=True,
    )
    if (
        report["missing_keys"]
        or report["mismatched_keys"]
        or model.get_input_embeddings().weight
        is not model.get_output_embeddings().weight
        or model.get_output_embeddings().bias is not None
    ):
        raise ValueError("Incomplete or untied Qwen checkpoint")
    return model.eval().requires_grad_(False).cuda()


def worker(job, study, source, root, out):
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    folder(job)
    if study != STUDY:
        raise ValueError("Wrong study")
    verify(root, source)
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Nonempty result location")
    start = time.perf_counter()
    import torch
    import transformers
    import v6_reply_reduction as audit

    from inkling_duplex.tone_memory import ToneAdapter

    device = torch.cuda.get_device_name()
    if "T4" not in device.split() or transformers.__version__ != VERSION:
        raise ValueError("Unexpected text export environment")
    torch.backends.cuda.matmul.allow_tf32 = False
    model = load()
    if audit.model_hash(model) != BASE:
        raise ValueError("Backbone identity mismatch")
    adapter = ToneAdapter(WIDTH, seed=296311).eval().requires_grad_(False).cuda()
    norm = model.model.norm
    weights = model.get_output_embeddings().weight
    data = {
        "eps": np.array(norm.eps, dtype=np.float64),
        "norm": norm.weight.cpu().numpy(),
        "head": weights[list(TOKENS)].cpu().numpy(),
    }
    stages = {}
    for k in COUNTS:
        ids = read_table(root, k)
        data[k], stages[k] = extract(model, ids, adapter)
        repeat, check = extract(model, ids, adapter)
        if check != stages[k] or not np.array_equal(
            repeat.view("u2"), data[k].view("u2")
        ):
            raise ValueError("State replay drift")
        print("replayed", k, stages[k], flush=True)
    validate(data)
    if audit.model_hash(model) != BASE:
        raise ValueError("Frozen model changed")
    verify(root, source)
    np.savez(out / "states.npz", **data)
    report = {
        "job": job,
        "source": source,
        "base": BASE,
        "study": STUDY,
        "device": device,
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "seconds": time.perf_counter() - start,
        "peak": torch.cuda.max_memory_allocated(),
        "panels": stages,
        "replay": True,
        "sha": sha(out / "states.npz"),
    }
    with (out / "complete.json").open("x") as f:
        json.dump(report, f, sort_keys=True, allow_nan=False)


def launch(preview):
    from scripts.v6_frozen_job import stage
    from scripts.v6_study_job import execute

    job = uuid.uuid4().hex
    files, meta = sources()
    if SEALED.exists() and not preview:
        raise FileExistsError("Export already sealed")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "upload"
        work.mkdir()
        target = Path(tmp) / "return" if preview else folder(job)
        cmd = stage(work, target, "toneexport", job, HERE, files, meta, VERSION, 1200)
        source = sha(target / "source.json")
        verify(work, source)
        dirs = sorted({Path(k).parts[0] for k in NAMES} | {"source.json"})
        if (
            [cmd[i + 1] for i, v in enumerate(cmd) if v == "--upload"]
            != [f"{work / k}:/content/{k}" for k in dirs]
            or cmd[:6] != ["colab-pool", "run", "--account", "auto", "--gpu", "T4"]
            or cmd[-6:] != ["--job", job, "--study", STUDY, "--source", source]
            or "--download-on-fail" not in cmd
        ):
            raise ValueError("Unexpected upload or worker")
        print(STUDY, job, source, flush=True)
        if not preview:
            execute(cmd)
            recover(job)


def recover(job):
    from scripts import v6_tone_memory_inputs as inputs
    from scripts.v6_prosem import committed

    root = folder(job)
    request = root / "source.json"
    states = root / "states.npz"
    path = root / "complete.json"
    if (
        root.resolve() != root.absolute()
        or {f.name for f in root.iterdir()}
        != {"source.json", "complete.json", "states.npz"}
        or json.loads(request.read_bytes()) != sources()[1]
        or states.stat().st_size > 2**21
    ):
        raise ValueError("Incomplete or unexpected text bundle")
    proof = json.loads(path.read_bytes())
    if (
        proof["source"] != sha(request)
        or proof["job"] != job
        or proof["study"] != STUDY
        or proof["base"] != BASE
        or proof["transformers"] != VERSION
        or proof["sha"] != sha(states)
        or proof["replay"] is not True
        or not 0 < proof["seconds"] <= 1200
        or not 0 < proof["peak"] <= 16 * 2**30
        or "T4" not in proof["device"].split()
        or set(proof["panels"]) != set(COUNTS)
    ):
        raise ValueError("Unverified export receipt")
    stats = json.loads(inputs.INPUTS.read_bytes())["tables"]
    for k, stage in proof["panels"].items():
        if (
            stage["rows"] != COUNTS[k]
            or stage["tokens"] != stats[k]["tokens"]
            or stage["zero"] != 0
            or stage["disabled"] != 0
            or type(stage["compact_changed_coordinates"]) is not int
            or not 0 <= stage["compact_changed_coordinates"] <= WIDTH * COUNTS[k]
            or not all(
                math.isfinite(stage[t]) and 0 <= stage[t] <= 0.0625
                for t in ("margin_error", "logit_error")
            )
        ):
            raise ValueError("Text parity not certified")
    with np.load(states, allow_pickle=False) as z:
        if len(z.files) != 6:
            raise ValueError("Unexpected tensor count")
        data = dict(z)
    validate(data)
    return {
        "job": job,
        "plan": committed(PLAN),
        "inputs": committed(inputs.INPUTS),
        "exporter": committed(HERE),
        "receipt": sha(path),
        "result": proof,
    }, data


def frozen():
    from scripts.v6_rav_ratings_data import committed

    proof = committed(SEALED)
    replay, values = recover(proof["job"])
    if replay != proof:
        raise ValueError("Text export changed after sealing")
    return values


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
    modes.add_argument("--freeze")
    modes.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        from scripts.v6_rav_ratings_data import write_once

        proof, _ = recover(args.freeze)
        write_once(SEALED, proof)
        print("sealed", sha(SEALED))
    elif args.verify:
        print("verified", {k: x.shape for k, x in frozen().items()}, sha(SEALED))
    else:
        launch(args.preview)


if __name__ == "__main__":
    main()
