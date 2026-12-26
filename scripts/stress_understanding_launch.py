import argparse
import os
import shlex
import signal
import subprocess
import uuid
from pathlib import Path

from scripts.stress_understanding_gpu import ENDS, PAYLOAD, VERSION, load_requests
from scripts.stress_understanding_lm import PUBLIC, prepare
from scripts.stress_understanding_source import checked

RUNNER = Path(__file__).with_name("stress_understanding_gpu.py").resolve()
RUNNER_SHA = "8f500307e7c06adcc308edafd039b324490d693eae8375bac0eb346b5456fa88"


def command(session):
    return [
        "colab-pool",
        "run",
        "--account",
        "auto",
        "--gpu",
        "T4",
        "--session",
        session,
        "--upload",
        f"{PUBLIC / 'requests.jsonl'}:/content/requests.jsonl",
        "--download",
        f"/content/scores.jsonl:{PUBLIC / 'scores.jsonl'}",
        "--download-on-fail",
        "--timeout",
        "600",
        "--pip",
        f"transformers=={VERSION} accelerate==1.12.0",
        str(RUNNER),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args()
    layout = prepare()
    if layout["payload_sha256"] != PAYLOAD or tuple(layout["tiers"]) != ENDS:
        raise ValueError("Release did not reproduce")
    load_requests((PUBLIC / "requests.jsonl").read_bytes())
    checked(RUNNER, RUNNER_SHA)
    session = "stress-" + uuid.uuid4().hex[:10]
    cmd = command(session)
    print(shlex.join(cmd), flush=True)
    if not args.launch:
        return
    if (PUBLIC / "scores.jsonl").exists():
        raise FileExistsError("Keep the prior run before launching")
    with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, start_new_session=True) as proc:
        try:
            code = proc.wait(timeout=3180)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            os.killpg(proc.pid, signal.SIGINT)
            try:
                proc.wait(timeout=90)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGTERM)
            raise
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    main()
