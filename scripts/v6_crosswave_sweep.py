import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from zipfile import ZipFile, ZipInfo

SHAPES = ((1280, 5120), (5120, 1280), (1280, 1280), (512, 1280))
ROOT = Path("out/encoder_v6")
SCRIPT = "scripts/v6_crosswave_sweep.py"
SOURCES = {
    name: Path(name)
    for name in (
        SCRIPT,
        "scripts/v6_crosswave_aligned.py",
        "scripts/v6_crosswave_pool.py",
        "scripts/v6_crosswave_export.py",
        "scripts/v6_crosswave_precision.py",
    )
}
RUNTIME = {"device": "Tesla T4", "cuda": "13.0", "torch": "2.14.1+cu130"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package(path):
    with ZipFile(path, "x") as bundle:
        for name, source in SOURCES.items():
            bundle.writestr(ZipInfo(name), source.read_bytes())
    return sha(path)


def inspect(result, variant):
    rows = result["comparisons"]
    if (
        result["variant"] != variant
        or any(result[k] != v for k, v in RUNTIME.items())
        or type(result["peak_bytes"]) is not int
        or not 0 < result["peak_bytes"] < 17 * 2**30
        or [tuple(row[:3]) for row in rows] != [(k, n, 256) for k, n in SHAPES]
        or any(
            len(row) != 5
            or type(row[3]) is not float
            or not 0 <= row[3] < 1e-6
            or type(row[4]) is not float
            or not math.isfinite(row[4])
            or row[4] <= 0
            for row in rows
        )
    ):
        raise ValueError("Missing shape, mismatched runtime or FP64 discrepancy")


def parse(log):
    records = [
        line.partition(" ")[::2]
        for line in log.splitlines()
        if line.startswith(("sweep ", "fault "))
    ]
    if (
        len(records) != 2
        or records[0][0] != "sweep"
        or "[colab] Session terminated." not in log
    ):
        raise ValueError("Missing aligned results or session release")
    aligned, diagnostic = (json.loads(row) for _, row in records)
    inspect(aligned, "pad")
    if records[1][0] == "sweep":
        inspect(diagnostic, "diagnose")
    elif (
        diagnostic["variant"] != "diagnose"
        or diagnostic["stage"] not in {"packing", "multiply", "restore"}
        or (diagnostic["k"], diagnostic["n"]) not in SHAPES
        or diagnostic["m"] not in range(4, 1025, 4)
        or diagnostic["product"] not in range(6)
        or not diagnostic["exc"]
    ):
        raise ValueError("Invalid original-kernel fault")
    return {
        "passed": True,
        "aligned": aligned,
        "diagnostic": diagnostic,
        "comparisons": sum(row[2] for row in aligned["comparisons"]),
        "max_abs": max(row[3] for row in aligned["comparisons"]),
    }


def sweep(variant):
    import torch

    from scripts import v6_crosswave_aligned as aligned
    from scripts import v6_crosswave_precision as kernel

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.mkldnn.enabled = False
    device = torch.device("cuda:0")
    runtime = {
        "device": torch.cuda.get_device_name(device),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
    }
    if runtime != RUNTIME:
        raise ValueError("Expected the P66 runtime")
    torch.manual_seed(296502)
    probe = aligned.FixedRows if variant == "pad" else kernel.Packed
    state = {"variant": variant}

    def product(x, w):
        if variant == "diagnose":
            torch.cuda.synchronize()
            state["stage"] = "multiply"
            state["product"] += 1
        value = torch._int_mm(x, w)
        if variant == "diagnose":
            torch.cuda.synchronize()
            state["stage"] = "restore"
        return value

    rows = []
    with torch.inference_mode():
        for k, n in SHAPES:
            x = torch.randn((1024, k), device=device, dtype=torch.float64)
            w = torch.randn((n, k), device=device, dtype=torch.float64) / k**0.5
            bias = torch.randn(n, device=device, dtype=torch.float64)
            layer = (
                torch.nn.Linear(k, n, device=device, dtype=torch.float64)
                .requires_grad_(False)
                .eval()
            )
            layer.weight.copy_(w)
            layer.bias.copy_(bias)
            projection = probe(layer, product).eval()
            truth = torch.nn.functional.linear(x, w, bias)
            torch.cuda.synchronize()
            delta = 0.0
            start = time.monotonic()
            total = 0
            for m in range(1024, 0, -4):
                state.update(stage="packing", k=k, n=n, m=m, product=0)
                try:
                    out = projection(x[:m])
                    d = float((out - truth[:m]).abs().max())
                except torch.AcceleratorError as exc:
                    print(
                        "fault",
                        json.dumps(state | {"exc": type(exc).__name__}),
                        flush=True,
                    )
                    raise
                if not d < 1e-6:
                    raise ValueError(m, k, n, d)
                delta = max(delta, d)
                total += 1
            rows.append([k, n, total, delta, time.monotonic() - start])
            print("shape", variant, *rows[-1], flush=True)
    record = runtime | {
        "variant": variant,
        "peak_bytes": torch.cuda.max_memory_allocated(),
        "comparisons": rows,
    }
    inspect(record, variant)
    print("sweep", json.dumps(record), flush=True)


def isolated(pin):
    root = Path("/content")
    path = root / "precision.zip"
    if sha(path) != pin:
        raise ValueError("Invalid synthetic payload")
    with ZipFile(path) as bundle:
        if set(bundle.namelist()) != set(SOURCES):
            raise ValueError("Unexpected synthetic payload")
        bundle.extractall(root)
    env = os.environ | {
        "PYTHONPATH": str(root),
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    }
    for variant in ("pad", "diagnose"):
        proc = subprocess.run(
            [sys.executable, "-B", "-u", str(root / SCRIPT), "--probe", variant],
            stdin=subprocess.DEVNULL,
            cwd=root,
            env=env,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for line in proc.stdout.splitlines():
            if line.startswith(("sweep ", "shape ", "fault ")):
                print(line, flush=True)
        if proc.returncode:
            print(
                "\n".join(
                    line
                    for line in proc.stdout.splitlines()
                    if not line.startswith(("sweep ", "shape ", "fault "))
                )[-1600:],
                flush=True,
            )
            proc.check_returncode()


def proof(run):
    from scripts import run_v6_crosswave_aligned as job

    if not re.fullmatch(r"kernel69[a-zA-Z0-9]+", run):
        raise ValueError("Unexpected preflight log")
    log = ROOT / (run + ".log")
    source = ROOT / run / "precision.zip"
    with ZipFile(source) as bundle:
        if set(bundle.namelist()) != set(SOURCES) or any(
            bundle.read(k) != v.read_bytes() for k, v in SOURCES.items()
        ):
            raise ValueError("Changed preflight program")
    log_text = log.read_text()
    pin = sha(source)
    if (
        f"payload {run} {pin}" not in log_text
        or f"Releasing session '{run.lower()}' on 'mac'" not in log_text
    ):
        raise ValueError("Mismatched preflight identity")
    return parse(log_text) | {
        "study": "P69",
        "protocol": job.PROTOCOL,
        "run": run,
        "log_sha256": sha(log),
        "trainer": job.committed(job.HERE),
        "kernel": job.committed(Path(job.ALIGNED)),
        "program": {k: job.committed(v) for k, v in SOURCES.items()},
        "payload": pin,
        "history": job.history(),
    }


def main():
    cli = argparse.ArgumentParser()
    stage = cli.add_mutually_exclusive_group(required=True)
    stage.add_argument("--probe", choices=("pad", "diagnose"))
    stage.add_argument("--isolated")
    stage.add_argument("--launch")
    stage.add_argument("--freeze")
    args = cli.parse_args()
    if args.probe:
        return sweep(args.probe)
    if args.isolated:
        return isolated(args.isolated)
    from scripts import run_v6_crosswave_aligned as job

    if args.freeze:
        report = proof(args.freeze)
        job.write(job.REPORTS / job.GATE, report)
        print("verified", report["comparisons"], report["max_abs"], flush=True)
        return
    run = args.launch
    if (
        not re.fullmatch(r"kernel69[a-zA-Z0-9]+", run)
        or (job.REPORTS / job.GATE).exists()
    ):
        raise ValueError("Unregistered or completed preflight")
    job.history()
    for source in SOURCES.values():
        job.committed(source)
    root = ROOT / run
    root.mkdir()
    path = root / "precision.zip"
    pin = package(path)
    print("payload", run, pin, flush=True)
    subprocess.run(
        [
            "colab-pool",
            "run",
            "--account",
            "auto",
            "--gpu",
            "T4",
            "--session",
            run.lower(),
            "--timeout",
            "360",
            "--upload",
            f"{path}:/content/precision.zip",
            SCRIPT,
            "--",
            "--isolated",
            pin,
        ],
        stdin=subprocess.DEVNULL,
        check=True,
    )


if __name__ == "__main__":
    main()
