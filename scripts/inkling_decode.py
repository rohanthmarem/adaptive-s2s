import argparse
import hashlib
import platform
import re
import subprocess
import tarfile
import tempfile
from pathlib import Path

from local_gpu import local_server

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "out/decode"
RELEASE = "b13718"
REFERENCE_SERVER = Path.home() / "inkling-work/llama.cpp/build/bin/llama-server"
SERVER = ARTIFACTS / f"llama-{RELEASE}/llama-server"
SERVER_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{RELEASE}/llama-{RELEASE}-bin-macos-arm64.tar.gz"
SERVER_SHA256 = "51e7cdb802fd2cf885bee0ef85ae0af97c4d39527b25d0cc19825ac86fbfd852"
ADAPTER = ROOT / "out/phase4c_converged/tinker_mini/paired/inkling2-mini-phase4-paired-lora-f16.gguf"
REVISION = "8078d149286eec7193795413b9e0643da6d11fa1"
Q4_NAME = "Inkling-2-Mini-UD-Q4_K_M.gguf"
Q2 = ARTIFACTS / "models/Inkling-2-Mini-UD-Q2_K_XL.gguf"
Q2_SHA256 = "b42841608ea380ddde5a3f1125081357128a3c71b80d006246de4e31292fc6c1"


def download(url, sha256, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".partial")
    if not destination.exists():
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--connect-timeout",
                "5",
                "--retry",
                "2",
                "--max-time",
                "2400",
                "--speed-limit",
                "100000",
                "--speed-time",
                "20",
                "-C",
                "-",
                "-o",
                str(partial),
                url,
            ],
            stdin=subprocess.DEVNULL,
            check=True,
        )
    candidate = destination if destination.exists() else partial
    with candidate.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != sha256:
        raise ValueError(f"SHA-256 mismatch for {candidate}: {actual}")
    if candidate == partial:
        partial.replace(destination)


def install_server():
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        raise SystemExit("This pinned Metal build requires Apple Silicon.")
    archive = ARTIFACTS / f"{RELEASE}.tar.gz"
    download(SERVER_URL, SERVER_SHA256, archive)
    if not SERVER.exists():
        with tempfile.TemporaryDirectory(dir=ARTIFACTS) as staging, tarfile.open(archive) as package:
            package.extractall(staging, filter="data")
            (Path(staging) / SERVER.parent.name).rename(SERVER.parent)
    print(SERVER)


def cached_model():
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download("unsloth/Inkling-2-Mini-GGUF", Q4_NAME, revision=REVISION, local_files_only=True))


def add_server_options(parser):
    parser.add_argument("--server-bin", type=Path)
    parser.add_argument("--base-gguf", type=Path)
    parser.add_argument("--lora-gguf", type=Path, default=ADAPTER)
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--ctx", type=int, default=2048)
    parser.add_argument(
        "--profile",
        choices=("loop", "cache", "resident", "reference"),
        default="loop",
        help="Pin repeated blocks on Metal, cache every block, load an explicit GGUF on Metal, or replay the old build.",
    )
    parser.add_argument(
        "--cache-mib", type=int, help="Expert cache size in MiB, 1024 in loop mode or 4096 in cache mode."
    )
    parser.add_argument(
        "--reference-cpu-layers",
        type=int,
        choices=range(20, 25),
        default=20,
        help="Force more experts to CPU on the older reference build (default 20, its NVFP4 fallback).",
    )
    placement = parser.add_mutually_exclusive_group()
    placement.add_argument(
        "--loop-layers",
        type=int,
        choices=range(1, 13),
        default=4,
        help="Number of repeated Inkling blocks to keep on Metal, starting at block 6 (default 4).",
    )
    placement.add_argument(
        "--host-expert-layers",
        type=int,
        nargs="+",
        metavar="BLOCK",
        help="Override loop placement with the exact physical blocks whose experts stay on the host. Requires --base-gguf.",
    )


def loop_placement(count, host_layers):
    layers = host_layers if host_layers is not None else [i for i in range(24) if not 6 <= i < 6 + count]
    if not 0 < len(set(layers)) == len(layers) < 24 or not set(layers).issubset(range(24)):
        raise ValueError("--host-expert-layers requires 1–23 distinct physical blocks from 0 to 23")
    cpu_layers = "|".join(map(str, sorted(layers)))
    return rf"blk\.({cpu_layers})\.ffn_.*_exps\.weight=CPU"


def server_command(args, *, append_prefill=False):
    if args.ctx <= 0:
        raise ValueError("Specify a positive context length")
    if append_prefill and args.profile == "reference":
        raise ValueError("Append prefill needs the b13718 server")
    if args.host_expert_layers is not None and (args.profile != "loop" or not args.base_gguf):
        raise ValueError("--host-expert-layers requires --profile loop and explicit --base-gguf")
    if args.profile == "resident" and not args.base_gguf:
        raise ValueError("Specify a GGUF that fits entirely on Metal with --base-gguf")
    model = args.base_gguf or cached_model()
    server = args.server_bin or (REFERENCE_SERVER if args.profile == "reference" else SERVER)
    for path in (server, model, args.lora_gguf):
        if not path.is_file():
            raise FileNotFoundError(path)
    command = [
        str(server),
        "-m",
        str(model),
        "--lora",
        str(args.lora_gguf),
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "-np",
        "1",
        "-c",
        str(args.ctx),
        "-ngl",
        "999",
        "--special",
        "-b",
        "256",
        "-ub",
        "256",
        "--no-repack",
        "--load-mode",
        "mmap",
        "--fit",
        "off",
        "--no-warmup",
        "--cache-ram",
        "0",
        "--sleep-idle-seconds",
        "600",
    ]
    if args.profile in {"cache", "loop"}:
        cache_mib = args.cache_mib if args.cache_mib is not None else (1024 if args.profile == "loop" else 4096)
        if cache_mib <= 0:
            raise ValueError("An expert cache requires a positive --cache-mib")
        placement = (
            ["-ot", loop_placement(args.loop_layers, args.host_expert_layers)]
            if args.profile == "loop"
            else ["--cpu-moe"]
        )
        command = [
            "env",
            "LLAMA_MOE_CACHE_DIRECT_IO=1",
            "LLAMA_MOE_CACHE_WARMUP=0",
            *command,
            *placement,
            "--moe-cache-mib",
            str(cache_mib),
        ]
    elif args.profile == "reference":
        command.extend(["--n-cpu-moe", str(args.reference_cpu_layers)])
    if append_prefill:
        command.extend(["--ctx-checkpoints", "0"])
    return command


def memory_sample():
    swap = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True, timeout=5)
    pressure = subprocess.check_output(["memory_pressure", "-Q"], text=True, timeout=5)
    level = subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], text=True, timeout=5)
    used = re.search(r"used =\s*([0-9.]+)M", swap)
    free = re.search(r"free percentage:\s*(\d+)%", pressure)
    if not used or not free:
        raise RuntimeError("Unable to read macOS memory pressure")
    return {
        "swap_mib": float(used[1]),
        "free_pct": int(free[1]),
        "pressure": int(level),
    }


def check_sample(sample, starting_swap=None, previous_free_pct=0):
    low_memory = sample["free_pct"] <= 25 or max(previous_free_pct, sample["free_pct"]) <= 28
    rising_swap = starting_swap is not None and sample["swap_mib"] > starting_swap + 128
    if sample["pressure"] != 1 or sample["swap_mib"] >= 7300 or low_memory or rising_swap:
        raise RuntimeError(f"Stopping the decoder under memory pressure: {sample}")


def monitor_memory(proc, initial, record=None):
    previous = initial
    while proc.poll() is None:
        try:
            sample = memory_sample()
            if record is not None:
                record(sample)
            check_sample(sample, initial["swap_mib"], previous["free_pct"])
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            raise
        previous = sample
        try:
            proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass


def serve(args):
    command = server_command(args, append_prefill=args.append_prefill)
    initial = memory_sample()
    check_sample(initial)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    log_path = ARTIFACTS / f"server-{args.port}.log"
    print(f"Starting http://127.0.0.1:{args.port}, logs in {log_path}", flush=True)
    with local_server(command, log_path) as proc:
        monitor_memory(proc, initial)
        raise SystemExit(proc.returncode)


def main():
    parser = argparse.ArgumentParser(description="Run the local Inkling voice adapter on a single Metal slot.")
    parser.add_argument("action", choices=("install", "fetch-q2", "serve"))
    add_server_options(parser)
    parser.add_argument(
        "--append-prefill",
        action="store_true",
        help="Pair with Inkling(append_prefill=True) for one committed prefix per turn. Revisions require a full prefill.",
    )
    args = parser.parse_args()
    if args.action == "install":
        install_server()
    elif args.action == "fetch-q2":
        download(f"https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/{REVISION}/{Q2.name}", Q2_SHA256, Q2)
        print(Q2)
    else:
        serve(args)


if __name__ == "__main__":
    main()
