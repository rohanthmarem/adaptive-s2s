import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
import uuid
import zipfile
from pathlib import Path

SOURCES = frozenset(
    [
        "src/adaptive_s2s/audio_hnet.py",
        "src/adaptive_s2s/utterance_tokens.py",
        "src/inkling_duplex/qwen_audio_bridge.py",
        "src/inkling_duplex/tone_readout.py",
        "src/inkling_duplex/utterance_bridge.py",
        "scripts/v6_decoder_device.py",
        "scripts/v6_prosem_qwen_gpu.py",
        "scripts/v6_reply_reduction.py",
        "scripts/v6_tone_cache.py",
        "scripts/v6_tone_gpu.py",
        "src/inkling_duplex/tone_branch.py",
        "scripts/v6_tone_rollout_gpu.py",
        "experiments/encoder_v6/tone_branch_plan.json",
        "scripts/v6_cache.py",
        "scripts/v6_prosem.py",
        "scripts/v6_translate_corpus.py",
        "scripts/v6_translate_metrics.py",
        "scripts/v6_tone_branch_data.py",
        "experiments/encoder_v6/prosem_plan.json",
        "experiments/encoder_v6/prosem_translation_plan.json",
        "scripts/v6_tone_branch_fit.py",
        "scripts/run_v6_tone_cpu.py",
    ]
)
ASSETS = {"paths.npz", "teacher.npz", "train_tone.npz", "settings.json", "inputs.json"}
VOCAB = {"tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "config.json"}
ALLOWED = SOURCES | ASSETS | {"tokenizer/" + k for k in VOCAB} | {"proof.json"}
NAMES = ("initial", "branch", "rotated")
EXP = Path("experiments/encoder_v6")
DESIGN = EXP / "tone_cpu_plan.json"
FIT = EXP / "tone_branch_fit.json"
WORK = Path("out/encoder_v6/tone/branch_cpu")
ORIGINAL = "da1210d3d6054330964787284ac9a54a"
ENTRY = Path("scripts/run_v6_tone_cpu.py")


def sha(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular file")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def allowed(names):
    ordered = list(names)
    if len(ordered) != len(ALLOWED) or set(ordered) != ALLOWED:
        raise ValueError("Unexpected CPU transfer")


def extract(z, root):
    allowed(z.namelist())
    for item in z.infolist():
        p = root / item.filename
        if item.file_size > 55_000_000 or not p.resolve().is_relative_to(root.resolve()):
            raise ValueError("Unregistered file path or size")
        p.parent.mkdir(parents=True, exist_ok=True)
        with z.open(item) as inp, p.open("xb") as out:
            shutil.copyfileobj(inp, out)
    proof = json.loads((root / "proof.json").read_bytes())
    if {k: sha(root / k) for k in ALLOWED - {"proof.json"}} != proof["payload"]:
        raise ValueError("CPU training source mismatch")
    return proof


def attest(record, expected, archive, root):
    impl = record["implementation"]
    if (
        any(record[k] != v for k, v in expected.items())
        or record["study"] != "tone_branch_fit"
        or record["archive"] != archive
        or record["independent_replay"] is not True
        or record["development_accessed"] is not False
        or record["promote"] is not False
        or impl["device"] != "cpu"
        or impl["threads"] != 1
        or impl["deterministic"] is not True
        or set(record["checkpoints"]) != set(NAMES)
        or set(record["training"]["arms"]) != set(NAMES[1:])
    ):
        raise ValueError("Unmatched CPU fit")
    for arm in NAMES:
        item = record["checkpoints"][arm]
        path = root / (arm + ".pt")
        if sha(path) != item["sha256"] or not 0 < path.stat().st_size == item["bytes"] <= 500_000:
            raise ValueError("CPU checkpoint mismatch")
        if arm == "initial":
            continue
        report = record["training"]["arms"][arm]
        if (
            report["steps"] != 48
            or report["accepted"] + report["blocked"] != 48
            or not 0 <= report["accepted"] <= 48
            or not report["max_nll_excess"] <= 0
            or report["state"] != item["state"]
        ):
            raise ValueError("Invalid acceptance trace")
    json.dumps(record, allow_nan=False)


def command(root, tag, key):
    return [
        "colab-pool",
        "run",
        "--account",
        "auto",
        "--session",
        "branchcpu-" + tag[:8],
        "--pip",
        "transformers==5.27.1",
        "--upload",
        f"{root / 'payload.zip'}:/content/payload.zip",
        "--download",
        f"/content/results:{root / 'results'}",
        "--download-on-fail",
        "--timeout",
        "1800",
        str(ENTRY),
        "--",
        "--compute",
        key,
    ]


def manifest(work):
    from scripts import run_v6_tone_rollout as job
    from scripts import v6_prosem as ps

    spec = json.loads(DESIGN.read_bytes())
    if (
        spec["collection"] != ORIGINAL
        or set(spec["sources"]) != SOURCES
        or spec["training_replays"] != 2
    ):
        raise ValueError("CPU design mismatch")
    receipt = job.outputs(ORIGINAL)
    directory = job.folder(ORIGINAL)
    paths = {name: Path(name) for name in SOURCES}
    pins = {n: ps.committed(p) for n, p in paths.items()}
    pins[str(DESIGN)] = ps.committed(DESIGN)
    prior, _ = job.signature(work)
    for k in ("settings.json", "inputs.json", "train_tone.npz"):
        paths[k] = prior[k]
    for k in ("paths.npz", "teacher.npz"):
        paths[k] = job.exact(directory / k, receipt["outputs"][k])
    vocab = Path("out/encoder_v6/qwen/0.8B") / job.CFG["hardware"]["model"]["revision"]
    for k, expected in json.loads(job.INPUTS.read_bytes())["tokenizer"].items():
        paths["tokenizer/" + k] = job.exact(vocab / k, expected)
    allowed([*paths, "proof.json"])
    expected = {
        "collection": ORIGINAL,
        "worker": receipt,
        "worker_sha256": sha(directory / "complete.json"),
        "sources": pins,
        "payload": {k: sha(p) for k, p in paths.items()},
    }
    if (
        expected["worker_sha256"] != spec["receipt"]
        or expected["payload"]["train_tone.npz"] != spec["train_sha"]
    ):
        raise ValueError("Unexpected CPU inputs")
    return paths, expected


def pack(root, paths, expected):
    allowed([*paths, "proof.json"])
    output = root / "payload.zip"
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_STORED) as z:
        for name, p in sorted(paths.items()):
            if sha(p) != expected["payload"][name] or p.stat().st_size > 55_000_000:
                raise ValueError("Changed CPU asset")
            z.write(p, name)
        z.writestr("proof.json", json.dumps(expected, sort_keys=True, allow_nan=False))
    return sha(output)


def launch(preview):
    if FIT.exists():
        raise FileExistsError(FIT)
    with tempfile.TemporaryDirectory() as work:
        paths, expected = manifest(Path(work))
        tag = uuid.uuid4().hex
        root = Path(work) / "dry" if preview else WORK / tag
        root.mkdir(parents=True)
        key = pack(root, paths, expected)
        print("branch_cpu", tag, key, len(paths), (root / "payload.zip").stat().st_size, flush=True)
        if not preview:
            os.execvpe(
                "colab-pool",
                command(root, tag, key),
                os.environ
                | {
                    "COLAB_CLI_ASSIGN_RETRIES": "0",
                    "PYTHONUNBUFFERED": "1",
                    "COLAB_CLI_REQUEST_TIMEOUT": "120",
                },
            )


def replay(root, proof, out, verify):
    import torch
    from transformers import AutoTokenizer

    from scripts import v6_tone_branch_fit as fit

    fit.policy(fit.PLAN)
    roll = fit.rollout
    cfg = roll.settings(
        *(json.loads((root / p).read_bytes()) for p in ("settings.json", "inputs.json"))
    )
    vocab = AutoTokenizer.from_pretrained(
        root / "tokenizer", local_files_only=True, trust_remote_code=False
    )
    if [vocab.convert_tokens_to_ids(n) for n in ("<|im_end|>", "<|endoftext|>")] != cfg["stops"]:
        raise ValueError("Changed stop tokens")

    def decode(seq):
        return vocab.decode(seq, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    data = roll.parent.tensors(root, roll.INPUTS["train"])
    roll.parent.validate(data, "train", cfg)
    source = proof["worker"]
    arrays = [
        roll.parent.qa.verified(root / k, source["outputs"][k])
        for k in ("teacher.npz", "paths.npz")
    ]
    batch, summary = fit.training_data(
        source, *arrays, data["targets"].numpy(), decode, cfg["stops"], fit.token_mask(vocab, cfg)
    )
    if len(batch.anchor) != fit.PLAN["population"]["train"]:
        raise ValueError("Changed training population")
    models, report = fit.solve(batch)
    saved = {k: fit.checkpoint(out / (k + ".pt"), m, verify=verify) for k, m in models.items()}
    print(
        "replayed" if verify else "trained",
        summary["queries"],
        {k: a["accepted"] for k, a in report["arms"].items()},
        flush=True,
    )
    return {
        "checkpoints": saved,
        "training": report,
        "input_summary": summary,
        "implementation": {
            "device": "cpu",
            "threads": torch.get_num_threads(),
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            "torch": str(torch.__version__),
            "numpy": fit.np.__version__,
            "python": sys.version,
        },
    }


def compute(key):
    import resource

    archive = Path("/content/payload.zip")
    root = archive.parent / "branch_study"
    out = archive.parent / "results"
    start = time.monotonic()
    if sha(archive) != key:
        raise ValueError("Training source mismatch")
    root.mkdir()
    with zipfile.ZipFile(archive) as z:
        proof = extract(z, root)
    os.chdir(root)
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        TOKENIZERS_PARALLELISM="false",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_DISABLE_TELEMETRY="1",
    )
    sys.path[:0] = [str(root), str(root / "src")]
    import torch

    from scripts import v6_tone_branch_fit as fit

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Nonempty CPU output")
    first = replay(root, proof, out, False)
    elapsed = time.monotonic() - start
    second = replay(root, proof, out, True)
    fit.compare(first, second)
    record = (
        proof
        | first
        | {
            "archive": key,
            "study": "tone_branch_fit",
            "independent_replay": True,
            "development_accessed": False,
            "promote": False,
            "runtime": {
                "first_seconds": elapsed,
                "seconds": time.monotonic() - start,
                "peak_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
            },
        }
    )
    attest(record, proof, key, out)
    fit.ps.write_json(out / "fit.json", record)
    print("verified", sha(out / "fit.json"), flush=True)


def audit(tag, seal):
    from scripts import run_v6_tone_branch as application
    from scripts import v6_prosem as ps

    if not re.fullmatch("[a-f0-9]{32}", tag):
        raise ValueError("Invalid CPU session")
    root = WORK / tag
    results = root / "results"
    with tempfile.TemporaryDirectory() as scratch:
        _, proof = manifest(Path(scratch))
    key = sha(root / "payload.zip")
    if {p.name for p in results.iterdir()} != {"fit.json", *(n + ".pt" for n in NAMES)}:
        raise ValueError("Unexpected remote exports")
    record = json.loads((results / "fit.json").read_bytes())
    attest(record, proof, key, results)
    application.controllers(record)
    directory = application.learner.folder(ORIGINAL) / "fit"
    if seal:
        if FIT.exists() or FIT.is_symlink():
            raise FileExistsError(FIT)
        directory.mkdir()
        for name in NAMES:
            with (
                (results / (name + ".pt")).open("rb") as f,
                (directory / (name + ".pt")).open("xb") as dst,
            ):
                shutil.copyfileobj(f, dst)
        attest(record, proof, key, directory)
        ps.write_json(FIT, record)
    else:
        ps.committed(FIT)
        attest(record, proof, key, directory)
        if record != json.loads(FIT.read_bytes()):
            raise ValueError("CPU fit record changed")
    print("frozen" if seal else "verified", tag, sha(FIT), flush=True)


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--preview", action="store_true")
    action.add_argument("--launch", action="store_true")
    action.add_argument("--compute")
    action.add_argument("--freeze")
    action.add_argument("--verify")
    args = parser.parse_args()
    if args.compute:
        compute(args.compute)
    elif args.freeze or args.verify:
        audit(args.freeze or args.verify, bool(args.freeze))
    else:
        launch(args.preview)


if __name__ == "__main__":
    main()
