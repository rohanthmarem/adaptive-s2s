from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

PLAN = Path("experiments/encoder_v6/crosswave_plan.json")
ROOT = Path("out/encoder_v6/crosswave")
CHECK = PLAN.with_name("crosswave_check.json")
STEM = PLAN.with_name("crosswave_stem.json")
ADAPTED = PLAN.with_name("crosswave_adapted_check.json")
PLAN_SHA = "b6a16e0b38c16f75475304283c78ef79543a5ca768fb5d4db34bef5fcb90e090"
PROGRAM = "v6_crosswave_check.py"
TESTS = ["tests/test_crosswave.py", "tests/test_crosswave_hf.py"]
SOURCE = (
    "crosswave",
    "crosswave_hf",
    "crosswave_weights",
    "causal_frontend",
    "chunk_acoustics",
    "chunk_teacher",
)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def specification():
    if digest(PLAN) != PLAN_SHA:
        raise ValueError("Unexpected XLS-R study")
    return json.loads(PLAN.read_bytes())


def assets(adapter):
    files = {PROGRAM: Path("scripts") / PROGRAM, str(PLAN): PLAN}
    for module in SOURCE:
        name = f"adaptive_s2s/{module}.py"
        files[name] = Path("src") / name
    files.update({name: Path(name) for name in TESTS})
    if adapter is not None:
        files["updates/adapter.pt"] = adapter
    return files


def location(job):
    if not re.fullmatch("[0-9a-f]{32}", job):
        raise ValueError("Invalid check ID")
    return ROOT / "checks" / job


def limits(spec):
    tol = spec["checks"]
    result = {"stem": (1, tol["stem_atol"])}
    for key in ("teacher", "teacher_padded", "teacher_single"):
        result[key] = (4, tol["teacher_atol"])
    for key in ("merged", "single", "prefix", "cached", "waveform"):
        result[key] = (3 if key == "waveform" else 4, tol["student_atol"])
    for key in ("reloaded", "future", "reset", "waveform_reset"):
        result[key] = (3 if key == "waveform_reset" else 4, 0)
    return result


def validate(value, adapter_sha):
    spec = specification()
    fields = {
        "base": spec["base"]["sha"],
        "plan": PLAN_SHA,
        "adapter": adapter_sha,
        "config": spec["base"]["config_sha"],
        "precision": "cpu_float32_binary16_stem_boundary_for_student",
        "transformers": "5.27.1",
        "parameters": {
            "stem": 4210176,
            "causal_context": spec["context"][
                "expected_merged_acoustic_parameters_before_anchors"
            ]
            - 4210176,
            "trainable": spec["training"]["expected_parameters"],
        },
    }
    if (
        set(value) != set(fields) | {"torch", "checks"}
        or any(value[k] != v for k, v in fields.items())
        or not isinstance(value["torch"], str)
        or not value["torch"]
    ):
        raise ValueError("Unexpected conversion receipt")
    expected = limits(spec)
    if set(value["checks"]) != {"48", "260"}:
        raise ValueError("Incomplete parity lengths")
    for stages in value["checks"].values():
        if set(stages) != set(expected):
            raise ValueError("Incomplete comparison")
        for name, (width, tol) in expected.items():
            measurements = stages[name]
            if (
                not isinstance(measurements, list)
                or len(measurements) != width
                or any(
                    type(v) not in (float, int) or not 0 <= v <= tol
                    for v in measurements
                )
            ):
                raise ValueError(f"Invalid parity measurements in {name}")


def validate_stem(path):
    import zipfile

    import numpy as np

    shapes = {}
    for i, n in enumerate((10, 3, 3, 3, 3, 2, 2)):
        for name in ("convs", "norms"):
            shapes[f"{name}.{i}.bias"] = (512,)
            shapes[f"{name}.{i}.weight"] = (
                (512, 1 if i == 0 else 512, n) if name == "convs" else (512,)
            )
    with zipfile.ZipFile(path) as z:
        entries = z.infolist()
        if (
            sorted(e.filename for e in entries) != sorted(k + ".npy" for k in shapes)
            or any(e.compress_type != zipfile.ZIP_STORED for e in entries)
            or sum(e.file_size for e in entries) > 17_000_000
        ):
            raise ValueError("Unexpected feature extractor archive")
    with np.load(path, allow_pickle=False) as z:
        for key, shape in shapes.items():
            v = z[key]
            if v.shape != shape or v.dtype != np.float32 or not np.isfinite(v).all():
                raise ValueError(f"Invalid feature extractor tensor {key}")
    return digest(path)


def request(job, files):
    from scripts.v6_prosem import committed

    specification()
    location(job)
    hashes = {
        name: digest(p) if name == "updates/adapter.pt" else committed(p)
        for name, p in files.items()
    }
    return {"job": job, "files": hashes, "adapter": hashes.get("updates/adapter.pt")}


def adapter_file(adapted):
    if adapted:
        from scripts.run_v6_crosswave import trained

        return trained()
    return None


def launch(stage, preview):
    from scripts.v6_study_job import assemble, execute

    adapted = stage == "adapted"
    if not preview and (ADAPTED if adapted else CHECK).exists():
        raise ValueError("Parity output already frozen")
    files = assets(adapter_file(adapted))
    job = uuid.uuid4().hex
    manifest = request(job, files)
    with tempfile.TemporaryDirectory() as temp:
        base = Path(temp).resolve()
        target = base / "preview" if preview else location(job)
        args = assemble(
            base,
            target,
            "crosscheck",
            PROGRAM,
            files,
            manifest,
            packages=("transformers==5.27.1", "pytest==9.0.2"),
            timeout=1200,
        )
        source = digest(target / "request.json")
        args.extend(["--source", source])
        print(
            "preview" if preview else "launch",
            stage,
            job,
            source,
            len(files),
            flush=True,
        )
        if not preview:
            execute(args)


def evaluate(spec, out, job, adapter):
    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download

    from adaptive_s2s import crosswave as wave
    from adaptive_s2s import crosswave_hf as hf

    torch.set_num_threads(1)
    path = out.parent / "backbone"
    cfg = spec["base"]
    for key in ("config_file", "filename"):
        hf_hub_download(
            repo_id=cfg["repo"],
            filename=cfg[key],
            revision=cfg["revision"],
            local_dir=path,
        )
    print("downloaded", job, flush=True)
    result = hf.check(path, Path("updates/adapter.pt") if adapter else None, adapter)
    validate(result, adapter)
    sha = None
    if not adapter:
        stem = wave.load_stem(path)
        extractor = out / "stem.npz"
        np.savez(
            extractor,
            **{k: v.detach().cpu().numpy() for k, v in stem.state_dict().items()},
        )
        sha = validate_stem(extractor)
    return result, sha


def worker(job, source):
    location(job)
    start = time.monotonic()
    out = Path("results")
    out.mkdir(exist_ok=True)
    marker = Path("request.json")
    if digest(marker) != source:
        raise ValueError("Unexpected request")
    manifest = json.loads(marker.read_bytes())
    expected = assets(Path("updates/adapter.pt") if manifest["adapter"] else None)
    if manifest != {
        "job": job,
        "files": {name: digest(Path(name)) for name in expected},
        "adapter": manifest["files"].get("updates/adapter.pt"),
    }:
        raise ValueError("Mismatched parity assets")
    spec = specification()
    env = os.environ | {
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    with (out / "tests.txt").open("x") as dest:
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "pytest",
                "-p",
                "no:cacheprovider",
                "--tb=short",
                "-q",
                "--strict-markers",
                *TESTS,
            ],
            check=False,
            stdout=dest,
            stderr=subprocess.STDOUT,
            env=env,
        )
    output = (out / "tests.txt").read_text()
    print(output[-1600:], flush=True)
    result.check_returncode()
    count = passed(output)
    report, stem = evaluate(spec, out, job, manifest["adapter"])
    receipt = {
        "job": job,
        "request": source,
        "stem": stem,
        "tests": count,
        "result": report,
    }
    with (out / "complete.json").open("x") as h:
        json.dump(receipt, h, allow_nan=False, indent=2)
    print("complete", job, round(time.monotonic() - start, 3), flush=True)


def passed(output):
    match = re.search(
        r"(?m)^([1-9][0-9]*) passed(?:, [0-9]+ warnings?)? in [^\n]+$", output
    )
    if not match:
        raise ValueError("Synthetic XLS-R checks incomplete")
    return int(match[1])


def verify_job(job):
    folder = location(job)
    manifest = json.loads((folder / "request.json").read_bytes())
    adapted = manifest["adapter"] is not None
    if request(job, assets(adapter_file(adapted))) != manifest:
        raise ValueError("Changed conversion input")
    complete = json.loads((folder / "complete.json").read_bytes())
    result = complete["result"]
    validate(result, manifest["adapter"])
    tests = passed((folder / "tests.txt").read_text())
    sha = None if adapted else validate_stem(folder / "stem.npz")
    expected = {
        "job": job,
        "request": digest(folder / "request.json"),
        "stem": sha,
        "tests": tests,
        "result": result,
    }
    if complete != expected:
        raise ValueError("Parity outputs do not match this experiment")
    proof = {k: v for k, v in expected.items() if k != "result"}
    return (ADAPTED if adapted else CHECK), result, proof


def receipt(path):
    return path.with_name("crosswave_adapted_proof.json") if path == ADAPTED else STEM


def freeze(job):
    from scripts.v6_nv_hold import write_once

    path, result, proof = verify_job(job)
    write_once(receipt(path), proof)
    write_once(path, result)
    print("frozen", path, job, proof["tests"], digest(path))


def verify(path):
    from scripts.v6_prosem import committed

    proof = receipt(path)
    committed(path)
    committed(proof)
    summary = json.loads(proof.read_bytes())
    job = summary["job"]
    if verify_job(job) != (path, json.loads(path.read_bytes()), summary):
        raise ValueError("Changed XLS-R check")
    return location(job)


def main():
    cli = argparse.ArgumentParser()
    if not __package__:
        cli.add_argument("--job", required=True)
        cli.add_argument("--source", required=True)
        cli.add_argument("--worker", action="store_true")
        args = cli.parse_args()
        if args.worker:
            worker(args.job, args.source)
        else:
            env = os.environ | {
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                "CUDA_VISIBLE_DEVICES": "",
            }
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    PROGRAM,
                    "--worker",
                    "--job",
                    args.job,
                    "--source",
                    args.source,
                ],
                env=env,
                cwd="/content",
                check=True,
            )
        return
    mode = cli.add_mutually_exclusive_group(required=True)
    for name in ("preview", "launch", "verify"):
        mode.add_argument("--" + name, choices=("base", "adapted"))
    mode.add_argument("--freeze")
    args = cli.parse_args()
    if args.freeze:
        freeze(args.freeze)
    elif args.verify:
        path = ADAPTED if args.verify == "adapted" else CHECK
        print("verified", verify(path), digest(path))
    else:
        launch(args.preview or args.launch, args.preview is not None)


if __name__ == "__main__":
    main()
