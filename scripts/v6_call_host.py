import argparse
import os
import re
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out/encoder_v6/calls"
PORT = 18094
URL = f"http://127.0.0.1:{PORT}"


def busy():
    with socket.socket() as probe:
        probe.settimeout(0.5)
        return probe.connect_ex(("127.0.0.1", PORT)) == 0


@contextmanager
def decoder(attach):
    if attach:
        if not busy():
            raise RuntimeError("No existing local Inkling decoder")
        yield
        return
    if busy():
        raise RuntimeError(f"Port {PORT} in use. Use --attach only for the matching local decoder.")
    OUT.mkdir(parents=True, exist_ok=True)
    name = "inkling-call-" + uuid4().hex[:12]
    log = OUT / f"{name}.log"
    args = [
        "daemon-run",
        "--name",
        name,
        "--port",
        str(PORT),
        "--url",
        URL + "/health",
        "--timeout",
        "80",
        "--log",
        str(log),
        "--",
        sys.executable,
        str(Path(__file__).resolve()),
        str(os.getpid()),
    ]
    try:
        subprocess.run(
            args,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            check=True,
            timeout=90,
            cwd=ROOT,
        )
        yield
    finally:
        subprocess.run(
            ["daemon-run", "stop", name],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            timeout=12,
            check=True,
        )


def sample():
    from inkling_decode import memory_sample

    vm = subprocess.check_output(["vm_stat"], text=True, timeout=3)
    pages = {k: int(n) for k, n in re.findall(r"^(.+?):\s+(\d+)\.", vm, re.MULTILINE)}
    unit = os.sysconf("SC_PAGE_SIZE") / 2**20
    swap = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True, timeout=3)
    return memory_sample() | {
        "out": pages["Swapouts"],
        "budget": float(re.search(r"free =\s*([.0-9]+)M", swap)[1]),
        "ram": round((pages["Pages free"] + pages["Pages inactive"]) * unit),
        "backing": round((pages["Pages free"] + pages["File-backed pages"]) * unit),
    }


def check(first, current, loading):
    if (
        current["pressure"] != 1
        or current["out"] > first["out"]
        or current["swap_mib"] > first["swap_mib"] + 8
        or current["free_pct"] < (63 if loading else 34)
        or current["budget"] < (700 if loading else 604)
        or current["ram"] < (10800 if loading else 4700)
        or (loading and current["backing"] < 6800)
    ):
        raise RuntimeError(f"Insufficient headroom for local speech decoding {current}")


def server(owner):
    from guard_spoken_reasoning import usage
    from inkling_decode import Q2, add_server_options, server_command
    from local_gpu import local_server

    parser = argparse.ArgumentParser()
    add_server_options(parser)
    args = parser.parse_args(
        [
            "--base-gguf",
            str(Q2),
            "--port",
            str(PORT),
            "--ctx",
            "1024",
            "--profile",
            "loop",
            "--loop-layers",
            "8",
            "--cache-mib",
            "512",
        ]
    )
    command = server_command(args, append_prefill=True)
    initial = sample()
    check(initial, initial, True)
    until = time.monotonic() + 5
    while time.monotonic() < until:
        os.kill(owner, 0)
        time.sleep(0.5)
        check(initial, sample(), True)
    with local_server(command, Path(os.devnull)) as proc:
        while proc.poll() is None:
            os.kill(owner, 0)
            current = sample()
            if proc.poll() is not None:
                break
            check(initial, current, False)
            size = usage(proc.pid)
            if max(size.resident_bytes, size.physical_bytes) > 6336 * 2**20:
                raise RuntimeError("Decoder exceeded local memory limit")
            try:
                proc.wait(timeout=0.4)
            except subprocess.TimeoutExpired:
                pass
        raise SystemExit(proc.returncode)


if __name__ == "__main__":
    server(int(sys.argv[1]))
