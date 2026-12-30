import argparse
import hashlib
import json
import os
import re
import tempfile
import time
import uuid
from pathlib import Path


HERE = Path("scripts/run_v6_prefix_reuse.py")
PLAN = Path("experiments/decode/prefix_reuse/plan.json")
RESULT = PLAN.with_name("result.json")
ROOT = Path("out/decode/prefix_reuse")
STUDY = "prefix_reuse"
TIMEOUT = 900
BUDGET = 300
PROTOCOL = "4d8572de6f45409f610ef49e3a0653a32f5a611d9254ef7de8b69f4211125ab8"
SEALED = "8ffd8469df49b1dbce822acac68cad0be71ce844f6a7142a85794220945faee1"
BASE = "e65b8cf77b76236bbe3b9e3c3e7c8826e849798ea4c46fff9d82e3a5d3cfdf6d"
CONFIG = "b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204"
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
RUNTIME = {
    "cache_utils.py": "ecba41a19b244632e40e74569747deaa3128ea3ac16c1271dd07da6e0dfb6a2f",
    "models/qwen3_5/modeling_qwen3_5.py": "b80d2f47135677c64482d49fd6d580bfc94ce3b4a64871bae955dea6d94f8be5",
}
LOCAL = {
    "run_v6_free_reply.py": "2a6d984e8938a461e2c56cc3fda711f91956b2a48fd2f340362e5e742210d703",
    "v6_frozen_job.py": "a9b8fa53a9095b2df73262dbba3b1ad4aaa6ea684f58f8dda45454f15936d400",
    "v6_study_job.py": "d77d42e9273e5d17cce0a2db7888c5a192906ef4029e545df964f2426cea38ad",
    "run_v6_colab.py": "5e56b046ba5f7c3f020c73fa71edf85cfbd6458332ca25ed78fcc2d275307b52",
    "v6_prosem.py": "097163dc07a9963cc33710f682c3b075fb6846defe00c73e9152e501b44597b4",
    "v6_cache.py": "5588492a1dce650ed5d553b12d740510ade608dc31e4df9ac6de3848e7dbad19",
    "v6_rav_ratings_data.py": "3a2ecbbaff0b1ca1c155387afd29032669b4261b3fb75606e325120a68eb8c32",
}
PINS = {
    "v6_prefix_reuse.py": "0affa2235be92449739bfd63a8dad375c581a593cfe28d7ffa993f737033aa2d",
    "v6_reply_reduction.py": "a0b17f91b347ab1c7ccf22666bc88093d3b908fa56b27be2abe9312b77cd630d",
    "dev.npz": "e3bcf855a22e2b6ec01f490c468d4dd5caae3e14ebcb6fc67e2f33b0820c08f3",
}
FILES = {
    HERE.name: HERE,
    "v6_prefix_reuse.py": Path("scripts/v6_prefix_reuse.py"),
    "v6_reply_reduction.py": Path("scripts/v6_reply_reduction.py"),
    "dev.npz": Path("out/encoder_v6/free_reply/dev.npz"),
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def encode(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def write(path, obj):
    raw = encode(obj)
    with path.open("xb") as f:
        f.write(raw)


def folder(job):
    if type(job) is not str or not re.fullmatch("[0-9a-f]{32}", job):
        raise ValueError("Invalid D35 job")
    return ROOT / "runs" / job


def header(job, trainer):
    folder(job)
    if not re.fullmatch("[0-9a-f]{64}", trainer):
        raise ValueError("Invalid D35 controller digest")
    return {
        "job": job, "study": STUDY, "protocol": PROTOCOL, "inputs": SEALED,
        "model": MODEL, "backbone": BASE, "tokenizer": {"config.json": CONFIG},
        "runtime": RUNTIME, "local": LOCAL, "trainer": trainer, "files": PINS | {HERE.name: trainer},
        "budget_s": BUDGET, "timeout_s": TIMEOUT,
    }


def signature(job):
    from scripts import run_v6_free_reply as p46
    from scripts import v6_free_reply_inputs as data
    from scripts.v6_prosem import committed

    if (
        committed(PLAN) != PROTOCOL or committed(data.INPUTS) != SEALED
        or (p46.MODEL, p46.BASE, p46.CONFIG, p46.SEALED) != (MODEL, BASE, CONFIG, SEALED)
        or any(committed(HERE.parent / k) != v for k, v in LOCAL.items())
    ):
        raise ValueError("D35 registration or launcher drift")
    for name, blob in json.loads(PLAN.read_bytes())["sources"]["git_blobs"].items():
        path = Path(name)
        committed(path)
        raw = path.read_bytes()
        if hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest() != blob:
            raise ValueError(f"Changed D35 dependency {name}")
    lock = data.frozen()
    if (
        data.WORK / "dev.npz" != FILES["dev.npz"] or lock["tables"]["dev"]["sha"] != PINS["dev.npz"]
        or lock["tokenizer"]["config.json"] != CONFIG
        or any(committed(FILES[k]) != v for k, v in PINS.items() if k.endswith(".py"))
    ):
        raise ValueError("Changed D35 source or input")
    return header(job, committed(HERE))


def verify(root, job, study, source):
    marker = root / "source.json"
    if study != STUDY or marker.resolve() != marker or sha(marker) != source:
        raise ValueError("Wrong D35 study or manifest")
    expected = header(job, sha(root / HERE.name))
    if marker.read_bytes() != encode(expected):
        raise ValueError("D35 source mismatch")
    for name, digest in expected["files"].items():
        path = root / name
        if path.resolve() != path or not path.is_file() or sha(path) != digest:
            raise ValueError(f"Changed D35 upload {name}")
    return expected


def plain(path):
    import numpy as np

    if path.is_symlink() or sha(path) != PINS["dev.npz"]:
        raise ValueError("Changed P46 development archive")
    with np.load(path, allow_pickle=False) as z:
        if sorted(z.files) != ["cue", "current", "direct", "ids", "permission", "plain", "prior"]:
            raise ValueError("Unexpected D35 development keys")
        return z["plain"]


def load_model():
    import torch
    from huggingface_hub import snapshot_download
    from transformers import Qwen3_5ForCausalLM

    snapshot = Path(snapshot_download(
        MODEL["model"], revision=MODEL["revision"],
        allow_patterns=["*.safetensors", "model.safetensors.index.json", "config.json", "generation_config.json"],
    ))
    if snapshot.name != MODEL["revision"] or sha(snapshot / "config.json") != CONFIG:
        raise ValueError("Changed Qwen snapshot")
    lm, info = Qwen3_5ForCausalLM.from_pretrained(
        snapshot, local_files_only=True, attn_implementation="sdpa",
        dtype=torch.float16, output_loading_info=True,
    )
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError("Incomplete Qwen weights")
    return lm.eval().requires_grad_(False).cuda()


def worker(job, study, source, root, out):
    start = time.perf_counter_ns()
    os.environ.update(
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false",
    )
    verify(root, job, study, source)
    out.mkdir(exist_ok=True)
    if out.resolve() != out or any(out.iterdir()):
        raise FileExistsError("Previous or redirected D35 output")
    import torch
    import transformers
    import v6_prefix_reuse as reuse
    import v6_reply_reduction as audit

    device = torch.cuda.get_device_name()
    if (
        Path(reuse.__file__).resolve() != root / "v6_prefix_reuse.py"
        or Path(audit.__file__).resolve() != root / "v6_reply_reduction.py"
        or not re.fullmatch(r"(?:NVIDIA )?(?:Tesla )?T4", device)
        or transformers.__version__ != MODEL["transformers"]
        or any(sha(Path(transformers.__file__).parent / k) != v for k, v in RUNTIME.items())
    ):
        raise ValueError("Unregistered T4 or transformers source")
    rows = plain(root / "dev.npz")
    before = time.perf_counter_ns()
    lm = load_model()
    if audit.model_hash(lm) != BASE:
        raise ValueError("Expected the original unadapted P46 base")
    load_ns = time.perf_counter_ns() - before
    receipt = reuse.run(lm, rows, stops=MODEL["stops"], budget_s=BUDGET)
    if audit.model_hash(lm) != BASE:
        raise ValueError("D35 weights changed")
    report = out / "receipt.json"
    write(report, receipt)
    record = {
        "study": STUDY, "job": job, "source": source, "receipt": sha(report),
        "device": device, "torch": str(torch.__version__), "transformers": transformers.__version__,
        "backbone": BASE, "load_ns": load_ns, "peak_bytes": torch.cuda.max_memory_allocated(),
        "elapsed_ns": time.perf_counter_ns() - start,
    }
    write(out / "complete.json", record)
    print("complete", job, receipt["summary"]["status"], record["elapsed_ns"], flush=True)


def replay(job):
    from scripts import v6_prefix_reuse as reuse

    root = folder(job)
    names = {"source.json", "complete.json", "receipt.json"}
    if (
        root.resolve() != root.absolute() or {p.name for p in root.iterdir()} != names
        or any(p.is_symlink() or not p.is_file() for p in root.iterdir())
    ):
        raise ValueError("Unexpected D35 run directory")
    source, complete, report = (root / k for k in ("source.json", "complete.json", "receipt.json"))
    if source.read_bytes() != encode(signature(job)):
        raise ValueError("Unbound D35 run")
    record = json.loads(complete.read_bytes())
    receipt = json.loads(report.read_bytes())
    if (
        set(record) != {
            "study", "job", "source", "receipt", "device", "torch", "transformers",
            "backbone", "load_ns", "peak_bytes", "elapsed_ns",
        }
        or record["study"] != STUDY or record["job"] != job or record["source"] != sha(source)
        or record["receipt"] != sha(report) or record["backbone"] != BASE
        or record["transformers"] != MODEL["transformers"] or receipt["budget_s"] != BUDGET
        or not re.fullmatch(r"(?:NVIDIA )?(?:Tesla )?T4", record["device"])
        or not re.fullmatch(r"\d+\.\d+\.\d+[A-Za-z0-9.+_-]{0,48}", record["torch"])
        or any(type(record[k]) is not int or record[k] <= 0 for k in ("load_ns", "peak_bytes", "elapsed_ns"))
        or record["peak_bytes"] >= 16 * 2**30
        or not record["load_ns"] + receipt["wall_ns"] <= record["elapsed_ns"] <= TIMEOUT * 10**9
        or complete.read_bytes() != encode(record) or report.read_bytes() != encode(receipt)
    ):
        raise ValueError("Unbound receipt, device or timing budget")
    summary = reuse.check(receipt, plain(FILES["dev.npz"]), stops=MODEL["stops"])
    lengths = [row["prefix_tokens"] for row in receipt["histories"]]
    return {
        "study": "D35", "job": job, "protocol": PROTOCOL, "inputs": SEALED,
        "complete_sha": sha(complete), "run": record, "selection": receipt["selection"],
        "prefix_tokens": {"min": min(lengths), "max": max(lengths), "distinct": len(set(lengths))},
        "clocks": {k: receipt[k] for k in (
            "budget_s", "upload_ns", "warmup_ns", "warmup_forwards", "forward_calls", "wall_ns",
        )},
        "summary": summary,
    }


def launch(preview):
    from scripts import v6_frozen_job as remote
    from scripts.v6_study_job import execute

    if not preview and (RESULT.exists() or RESULT.is_symlink()):
        raise FileExistsError("D35 already frozen")
    job = uuid.uuid4().hex
    meta = signature(job)
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory) / "source"
        work.mkdir()
        target = Path(directory) / "preview" if preview else folder(job)
        if not preview and target.resolve() != target.absolute():
            raise ValueError("Redirected D35 job")
        cmd = remote.stage(
            work, target, "prefixreuse", job, HERE, FILES, meta, MODEL["transformers"], TIMEOUT,
        )
        source = sha(target / "source.json")
        verify(work.resolve(), job, STUDY, source)
        uploads = [
            arg for k in sorted({*FILES, "source.json"})
            for arg in ("--upload", f"{work / k}:/content/{k}")
        ]
        if cmd != [
            "colab-pool", "run", "--account", "auto", "--gpu", "T4", "--session", "prefixreuse-" + job[:8],
            "--pip", "transformers==" + MODEL["transformers"], *uploads,
            "--download", f"/content/results:{target}", "--download-on-fail", "--timeout", str(TIMEOUT),
            str(work / "colab_entry.py"), "--", "--job", job, "--study", STUDY, "--source", source,
        ]:
            raise ValueError("Unexpected D35 launch command")
        print("preview" if preview else "launch", job, source, flush=True)
        if not preview:
            execute(cmd)
            print("validated", job, replay(job)["summary"]["status"], flush=True)


def freeze(job):
    if RESULT.exists() or RESULT.resolve() != RESULT.absolute():
        raise FileExistsError("Previous or redirected D35 result")
    proof = replay(job)
    write(RESULT, proof)
    print("frozen", job, proof["summary"]["status"], sha(RESULT))


def verify_result():
    from scripts.v6_prosem import committed

    if RESULT.resolve() != RESULT.absolute():
        raise ValueError("Redirected D35 result")
    digest = committed(RESULT)
    raw = RESULT.read_bytes()
    proof = replay(json.loads(raw)["job"])
    if raw != encode(proof):
        raise ValueError("Committed D35 result differs from replay")
    print("verified", proof["job"], proof["summary"]["status"], digest)


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    if not __package__:
        for name in ("job", "study", "source"):
            parser.add_argument("--" + name, required=True)
        args = parser.parse_args(argv)
        return worker(args.job, args.study, args.source, Path("/content"), Path("/content/results"))
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--preview", action="store_true")
    modes.add_argument("--launch", action="store_true")
    modes.add_argument("--freeze")
    modes.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    if args.freeze is not None:
        return freeze(args.freeze)
    if args.verify:
        return verify_result()
    launch(args.preview)


if __name__ == "__main__":
    main()
