import argparse
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import re
import tempfile
import time
import uuid


HERE = Path("scripts/run_v6_cue_prefill.py")
PLAN = Path("experiments/decode/cue_prefill/plan.json")
RESULT = PLAN.with_name("result.json")
ROOT = Path("out/decode/cue_prefill/runs")
PROTOCOL = "f2a0aa83869c1139101119e3ebfc7497b2aabab00f816a8590b1cc5eca4569d6"
STUDY = "cue_prefill"
P40 = "95745f20da32487683e621aaece0aa69"
CONTEXT = "0b9f682659ada1269e2b67e5ff0124a9d9b6165f3d6244bb17d284bb91154349"
DEV = "3dde47cd3d472bf4474bdbd597f25dc10688d6b10cf968259c96b8a8caeda372"
BASE = "e65b8cf77b76236bbe3b9e3c3e7c8826e849798ea4c46fff9d82e3a5d3cfdf6d"
VERSION = "5.27.1"
TIMEOUT = 1200
T4 = r"(?:NVIDIA )?(?:Tesla )?T4"
TONE = Path("out/encoder_v6/tone")
ARCHIVE = TONE / "dev_tone.npz"
ASSETS = Path("experiments/encoder_v6")
FILES = {
    HERE.name: HERE,
    **{name: HERE.parent / name for name in (
        "run_v6_prefix_reuse.py", "v6_prefix_reuse.py", "v6_reply_reduction.py",
        "v6_cue_prefill.py", "v6_cue_prefill_t4.py",
    )},
    "inkling_duplex/tone_attention.py": Path("src/inkling_duplex/tone_attention.py"),
    "context.pt": TONE / "attention" / "runs" / P40 / "context.pt",
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encode(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def folder(job):
    if type(job) is not str or not re.fullmatch("[0-9a-f]{32}", job):
        raise ValueError("Expected a D40 job")
    return ROOT / job


def selected(archive):
    import numpy as np
    from scripts import v6_cue_prefill as protocol

    if archive.resolve() != archive.absolute():
        raise ValueError("Redirected P40 inputs")
    raw = archive.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DEV:
        raise ValueError("Wrong P40 development archive")
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        if sorted(data.files) != ["prompts", "targets"]:
            raise ValueError("Unexpected P40 archive members")
        prompts = data["prompts"]
        if prompts.shape != (73, 224) or prompts.dtype != np.int64:
            raise ValueError("Invalid prompt matrix")
        packet = prompts[list(protocol.ROWS)].astype("<i8", copy=False).tobytes()
    protocol.panel(packet)
    return packet


def header(job, files):
    folder(job)
    if (
        set(files) != set(FILES) | {"prompts.bin"} or files["context.pt"] != CONTEXT
        or any(type(v) is not str or not re.fullmatch("[a-f0-9]{64}", v) for v in files.values())
    ):
        raise ValueError("Unexpected D40 upload set")
    return {
        "study": STUDY, "job": job, "protocol": PROTOCOL, "files": files, "trainer": files[HERE.name],
        "p40_job": P40, "archive": DEV, "backbone": BASE, "transformers": VERSION, "timeout_s": TIMEOUT,
    }


def registration():
    from scripts import run_v6_prefix_reuse as base
    from scripts import v6_cue_prefill as protocol
    from scripts.v6_prosem import committed

    if committed(PLAN) != PROTOCOL:
        raise ValueError("D40 plan changed")
    plan = json.loads(PLAN.read_bytes())
    for name, expected in plan["pins"].items():
        path = Path(name)
        if path.resolve() != path.absolute() or committed(path) != expected:
            raise ValueError(f"Changed D40 dependency {name}")
    source = json.loads((ASSETS / "tone_attention_predictions.json").read_bytes())
    inputs = json.loads((ASSETS / "tone_readout_inputs.json").read_bytes())
    if (
        source["job"] != P40 or source["worker"]["outputs"]["context.pt"] != CONTEXT
        or source["worker"]["model_sha"] != base.BASE or base.BASE != BASE
        or source["worker"]["unchanged"] is not True or inputs["files"]["dev"]["sha"] != DEV
        or tuple(inputs["stops"]) != protocol.STOPS or inputs["cap"] != protocol.CAP
        or tuple(plan["panel"]["rows"]) != protocol.ROWS or plan["timing"]["repetitions"] != protocol.REPEATS
        or plan["timing"]["budget_s"] != protocol.BUDGET or plan["timing"]["timeout_s"] != TIMEOUT
        or base.MODEL["transformers"] != VERSION or plan["runtime"] != base.RUNTIME
        or any(str(p) not in plan["pins"] for p in FILES.values() if p.suffix == ".py" and p != HERE)
    ):
        raise ValueError("D40 model, input or timing contract changed")
    return {name: committed(p) for name, p in FILES.items() if name.endswith(".py")}


def signature(job):
    sources = registration()
    checkpoint = FILES["context.pt"]
    if checkpoint.resolve() != checkpoint.absolute() or sha(checkpoint) != CONTEXT:
        raise ValueError("Expected the frozen P40 context weights")
    packet = selected(ARCHIVE)
    return header(job, sources | {"context.pt": CONTEXT, "prompts.bin": hashlib.sha256(packet).hexdigest()}), packet


def verify(root, job, study, source):
    path = root / "source.json"
    if study != STUDY or path.resolve() != path or sha(path) != source:
        raise ValueError("Unexpected D40 manifest")
    record = json.loads(path.read_bytes())
    if path.read_bytes() != encode(header(job, record["files"])):
        raise ValueError("Unbound D40 source")
    for name, digest in record["files"].items():
        path = root / name
        if path.resolve() != path or not path.is_file() or sha(path) != digest:
            raise ValueError(f"Changed D40 upload {name}")
    return record


def worker(job, study, source, root, out):
    start = time.perf_counter_ns()
    verify(root, job, study, source)
    out.mkdir(exist_ok=True)
    if out.resolve() != out or any(out.iterdir()):
        raise FileExistsError("Expected a new D40 result directory")
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false",
        OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
    )
    for name in FILES:
        if name.endswith(".py") and name != HERE.name:
            module = importlib.import_module(name[:-3].replace("/", "."))
            if Path(module.__file__).resolve() != root / name:
                raise ValueError("Shadowed D40 upload")
    import run_v6_prefix_reuse as base
    import torch
    import transformers
    import v6_cue_prefill as protocol
    import v6_cue_prefill_t4 as experiment
    import v6_reply_reduction as audit
    from inkling_duplex.tone_attention import ToneAttention

    device = torch.cuda.get_device_name()
    if (
        not re.fullmatch(T4, device) or transformers.__version__ != VERSION
        or any(sha(Path(transformers.__file__).parent / p) != pin for p, pin in base.RUNTIME.items())
        or base.BASE != BASE or tuple(base.MODEL["stops"]) != protocol.STOPS
    ):
        raise ValueError("Unregistered D40 runtime")
    raw = (root / "prompts.bin").read_bytes()
    protocol.panel(raw)
    before = time.perf_counter_ns()
    torch.set_float32_matmul_precision("highest")
    lm = base.load_model()
    if audit.model_hash(lm) != BASE:
        raise ValueError("Wrong P40 backbone")
    state = torch.load(root / "context.pt", map_location="cpu", weights_only=True)
    adapter = ToneAttention(lm, rank=4, seed=296209, layers=(19, 23))
    adapter.load_state_dict(state, strict=True)
    if any(state[k].dtype != torch.float32 or not torch.equal(t, state[k]) for k, t in adapter.state_dict().items()):
        raise ValueError("P40 adapter state mismatch")
    adapter.eval().requires_grad_(False).cuda()
    adapter.validate()
    original = audit.model_hash(adapter)
    load_ns = time.perf_counter_ns() - before
    print("loaded", job, load_ns, flush=True)
    receipt = experiment.run(lm, adapter, raw)
    if audit.model_hash(lm) != BASE or audit.model_hash(adapter) != original:
        raise ValueError("D40 changed frozen parameters")
    path = out / "receipt.json"
    base.write(path, receipt)
    record = {
        "job": job, "study": study, "source": source, "transformers": VERSION,
        "device": device, "torch": str(torch.__version__), "backbone": BASE, "context": CONTEXT,
        "load_ns": load_ns, "peak_bytes": torch.cuda.max_memory_allocated(),
        "reserved_bytes": torch.cuda.max_memory_reserved(), "receipt": sha(path),
        "elapsed_ns": time.perf_counter_ns() - start,
    }
    base.write(out / "complete.json", record)
    print("complete", job, receipt["summary"]["status"], record["elapsed_ns"], flush=True)


def replay(job):
    from scripts import v6_cue_prefill as protocol

    root = folder(job)
    names = {"source.json", "complete.json", "receipt.json"}
    if (
        root.resolve() != root.absolute() or {p.name for p in root.iterdir()} != names
        or any(p.is_symlink() or not p.is_file() for p in root.iterdir())
    ):
        raise ValueError("Unexpected D40 result directory")
    source, complete, report = (root / name for name in ("source.json", "complete.json", "receipt.json"))
    expected, raw = signature(job)
    if source.read_bytes() != encode(expected):
        raise ValueError("Unbound D40 inputs")
    record = json.loads(complete.read_bytes())
    receipt = json.loads(report.read_bytes())
    if (
        set(record) != {
            "job", "study", "source", "transformers", "device", "torch", "backbone", "context",
            "load_ns", "peak_bytes", "reserved_bytes", "receipt", "elapsed_ns",
        }
        or record["job"] != job or record["study"] != STUDY or record["source"] != sha(source)
        or record["receipt"] != sha(report) or record["transformers"] != VERSION
        or record["context"] != CONTEXT or record["backbone"] != BASE
        or not re.fullmatch(T4, record["device"])
        or not re.fullmatch(r"\d+\.\d+\.\d+[A-Za-z0-9.+_-]{0,48}", record["torch"])
        or any(type(record[k]) is not int or record[k] <= 0 for k in ("peak_bytes", "reserved_bytes", "load_ns", "elapsed_ns"))
        or not record["peak_bytes"] <= record["reserved_bytes"] < 16 * 2**30
        or not record["load_ns"] + receipt["wall_ns"] <= record["elapsed_ns"] <= TIMEOUT * 10**9
        or complete.read_bytes() != encode(record) or report.read_bytes() != encode(receipt)
    ):
        raise ValueError("Invalid D40 device, provenance or cost")
    summary = protocol.check(receipt, raw)
    return {
        "study": "D40", "protocol": PROTOCOL, "job": job, "p40_job": P40, "run": record,
        "complete_sha": sha(complete), "input_sha": receipt["input_sha"],
        "work": receipt["work"],
        "clocks": {k: receipt[k] for k in ("budget_s", "wall_ns", "warmup_ns", "cold_first_ns", "cancellation")},
        "summary": summary,
    }


def launch(preview):
    from scripts import v6_frozen_job as remote
    from scripts.v6_study_job import execute

    if not preview and (RESULT.exists() or RESULT.is_symlink()):
        raise FileExistsError("D40 already frozen")
    job = uuid.uuid4().hex
    meta, raw = signature(job)
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory) / "source"
        work.mkdir()
        packet = work.parent / "prompts.bin"
        packet.write_bytes(raw)
        target = work.parent / "preview" if preview else folder(job)
        if not preview and target.resolve() != target.absolute():
            raise ValueError("Redirected D40 job")
        cmd = remote.stage(
            work, target, "cueprefill", job, HERE, FILES | {"prompts.bin": packet}, meta, VERSION, TIMEOUT,
        )
        source = sha(target / "source.json")
        verify(work.resolve(), job, STUDY, source)
        uploads = [
            arg for name in sorted({"source.json"} | {Path(k).parts[0] for k in meta["files"]})
            for arg in ("--upload", f"{work / name}:/content/{name}")
        ]
        if cmd != [
            "colab-pool", "run", "--account", "auto", "--gpu", "T4", "--session", "cueprefill-" + job[:8],
            "--pip", "transformers==" + VERSION, *uploads,
            "--download", f"/content/results:{target}", "--download-on-fail", "--timeout", str(TIMEOUT),
            str(work / "colab_entry.py"), "--", "--job", job, "--study", STUDY, "--source", source,
        ]:
            raise ValueError("Unexpected D40 launch command")
        print("preview" if preview else "launch", job, source, flush=True)
        if not preview:
            execute(cmd)
            print("validated", job, replay(job)["summary"]["status"], flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    if not __package__:
        for name in ("job", "study", "source"):
            parser.add_argument("--" + name, required=True)
        args = parser.parse_args(argv)
        return worker(args.job, args.study, args.source, Path("/content"), Path("/content/results"))
    parser.add_argument("--device", choices=("t4",), default="t4")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--preview", action="store_true")
    modes.add_argument("--launch", action="store_true")
    modes.add_argument("--freeze")
    modes.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    if args.freeze is not None:
        if RESULT.exists() or RESULT.resolve() != RESULT.absolute():
            raise FileExistsError("Previous or redirected D40 result")
        proof = replay(args.freeze)
        with RESULT.open("xb") as handle:
            handle.write(encode(proof))
        print("frozen", proof["job"], proof["summary"]["status"], sha(RESULT))
    elif args.verify:
        from scripts.v6_prosem import committed

        if RESULT.resolve() != RESULT.absolute():
            raise ValueError("Redirected D40 result")
        digest = committed(RESULT)
        proof = replay(json.loads(RESULT.read_bytes())["job"])
        if RESULT.read_bytes() != encode(proof):
            raise ValueError("Committed D40 result differs from replay")
        print("verified", proof["job"], proof["summary"]["status"], digest)
    else:
        launch(args.preview)


if __name__ == "__main__":
    main()
