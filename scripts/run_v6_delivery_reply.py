import argparse
import hashlib
import os
import re
import subprocess
import tempfile
import time
import uuid
from contextlib import redirect_stdout
from pathlib import Path

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np

from scripts import v6_crosswave_assignment as remote
from scripts import v6_delivery_reply_gpu as gpu
from scripts import v6_delivery_reply_inputs as data
from scripts.v6_delivery_reply_inputs import expect, local, read, write
from scripts.v6_frozen_job import stage


ATTEMPTS = data.WORK / "attempts"
PREFIX = "deliveryreply"
LIMIT = 720
SOURCES = {
    name: Path("scripts") / name for name in (gpu.WORKER, *gpu.LIBRARIES)
} | {"prompts.npy": data.PACKET}


def request(job, receipt):
    files = dict(gpu.LIBRARIES) | {
        gpu.WORKER: receipt["code"][str(SOURCES[gpu.WORKER])], "prompts.npy": receipt["sha"],
    }
    expect(read(data.INPUTS) == receipt, "Changed D43 manifest")
    return gpu.header(job, data.committed(data.INPUTS), files)


def command(temp, target, header):
    job = header["job"]
    cmd = stage(
        temp, target, PREFIX, job, SOURCES[gpu.WORKER], SOURCES, header, gpu.VERSION, LIMIT,
    )
    expected = [
        "colab-pool", "run", "--account", "auto", "--gpu", "T4", "--session", PREFIX + "-" + job[:8],
        "--pip", "transformers==" + gpu.VERSION,
    ]
    for name in sorted({*SOURCES, "source.json"}):
        expected.extend(["--upload", f"{temp / name}:/content/{name}"])
    expected.extend([
        "--download", f"/content/results:{target}", "--download-on-fail", "--timeout", str(LIMIT),
        str(temp / "colab_entry.py"), "--", "--job", job, "--study", gpu.STUDY,
        "--source", gpu.sha(target / "source.json"),
    ])
    expect(cmd == expected and read(target / "source.json") == header, "Unexpected D43 transport")
    return cmd


def preflight():
    def output(*args):
        return subprocess.check_output(["colab-pool", *args], stdin=subprocess.DEVNULL, timeout=15)

    status = output("status")
    expect(status and output("pick", "--account", "auto").strip() == b"mac", "D43 requires auto to pick mac")
    return {"pool": hashlib.sha256(status).hexdigest(), "pick": "mac"}


def check_transport(log, job, refusal=None):
    with local(log).open("rb") as stream:
        start = stream.read(16385)
    expect(
        start.startswith(b"[colab-pool] Account: mac ") and re.match(remote.ACCOUNT, start),
        "Unconfirmed mac transport",
    )
    if refusal is not None:
        expect(
            0 < len(start) <= 16384 and hashlib.sha256(start).hexdigest() == refusal
            and remote.refused(start, PREFIX + "-" + job[:8], "T4"),
            "Refusal did not prove preassignment failure",
        )


def outcome(slot, status, seconds):
    return {
        "status": status, "reservation": gpu.sha(slot / "reservation.json"),
        "transport": gpu.sha(slot / "transport.log"), "seconds": seconds,
        "results": {p.name: gpu.sha(p) for p in sorted(local(slot / "t4").iterdir())},
    }


def history(receipt):
    if not local(ATTEMPTS).exists():
        return [], None
    attempts, admitted = [], None
    for i, slot in enumerate(sorted(ATTEMPTS.iterdir())):
        expect(
            admitted is None and local(slot).name == f"{i:06d}" and slot.is_dir()
            and {p.name for p in slot.iterdir()} == {"reservation.json", "transport.log", "t4", "outcome.json"},
            "An incomplete or duplicate D43 assignment blocks new attempts",
        )
        target = local(slot / "t4")
        record = read(slot / "reservation.json")
        head = read(target / "source.json")
        job = head["job"]
        expect(
            head == request(job, receipt) and record["job"] == job and record["pick"] == "mac"
            and re.fullmatch("[0-9a-f]{64}", record["pool"]) and record["index"] == i
            and record["previous"] == (attempts[-1]["sha"] if attempts else None)
            and record["source"] == gpu.sha(target / "source.json")
            and all(a["job"] != job for a in attempts), "Changed admission chain",
        )
        result = read(slot / "outcome.json")
        status = result["status"]
        expect(
            status in ("NoCapacity", "returned") and result["seconds"] > 0
            and result == outcome(slot, status, result["seconds"]), "Modified D43 transport evidence",
        )
        refusal = status == "NoCapacity"
        names = {"source.json"} if refusal else {"source.json", "complete.json", "replies.npy"}
        expect(set(result["results"]) == names, "Unexpected D43 worker return")
        check_transport(slot / "transport.log", job, result["transport"] if refusal else None)
        if not refusal:
            admitted = target
        attempts.append({
            "job": job, "status": status, "sha": gpu.sha(slot / "outcome.json"),
            "transport": result["transport"], "controller_s": result["seconds"],
        })
    return attempts, admitted


def launch(receipt, preview):
    job = uuid.uuid4().hex
    header = request(job, receipt)
    with tempfile.TemporaryDirectory(prefix="d43-") as directory:
        temp = Path(directory).resolve()
        if preview:
            uploads = temp / "uploads"
            uploads.mkdir()
            cmd = command(uploads, temp / "preview", header)
            print("D43 preview", cmd.count("--upload"), receipt["rows"], receipt["bytes"], LIMIT)
            return
        prior, started = history(receipt)
        expect(
            started is None and all(not local(p).exists() for p in (data.PRED, data.SCORE)),
            "D43 already admitted",
        )
        ATTEMPTS.mkdir(mode=0o700, parents=True, exist_ok=True)
        slot = ATTEMPTS / f"{len(prior):06d}"
        target = slot / "t4"
        log = slot / "transport.log"
        route = preflight()
        slot.mkdir(mode=0o700)
        cmd = command(temp, target, header)
        write(slot / "reservation.json", route | {
            "source": gpu.sha(target / "source.json"), "job": job, "index": len(prior),
            "previous": prior[-1]["sha"] if prior else None,
        })
        print("D43 reserved", job, flush=True)
        start = time.perf_counter()
        try:
            with log.open("x") as stream:
                log.chmod(0o600)
                with redirect_stdout(stream):
                    remote.execute(cmd)
            check_transport(log, job)
            status = "returned"
        except remote.NoCapacity as error:
            expect(
                {p.name for p in target.iterdir()} == {"source.json"} and read(target / "source.json") == header,
                "Assignment may have reached a worker",
            )
            check_transport(log, job, str(error))
            status = "NoCapacity"
        except BaseException as error:
            write(slot / "stopped.json", {"error": type(error).__name__})
            raise RuntimeError("Retained D43 reservation, no replay permitted") from None
        write(slot / "outcome.json", outcome(slot, status, time.perf_counter() - start))
        attempts, _ = history(receipt)
        if status == "NoCapacity":
            raise SystemExit(f"NoCapacity {attempts[-1]['transport']}")
        print("D43 returned", job, attempts[-1]["controller_s"], flush=True)


def predictions(receipt, prompts):
    attempts, target = history(receipt)
    expect(target is not None, "No admitted D43 worker result")
    record = read(target / "complete.json")
    path = target / "replies.npy"
    expect(
        gpu.sha(path) == record["replies"] and path.stat().st_size < 300000,
        "Unexpected D43 completion bytes",
    )
    with path.open("rb") as stream:
        replies = np.load(stream, allow_pickle=False)
        expect(not stream.read(1), "Trailing reply data")
    gpu.validate(record, attempts[-1]["job"], gpu.sha(target / "source.json"), prompts, replies)
    seal = {
        "study": "D43", "plan": gpu.PROTOCOL, "inputs": data.committed(data.INPUTS),
        "attempts": attempts, "complete": gpu.sha(target / "complete.json"), "record": record,
    }
    return seal, replies


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    for flag in ("prepare", "preview", "launch", "seal", "score", "verify"):
        group.add_argument("--" + flag, action="store_true")
    args = parser.parse_args()
    receipt, prompts, positions, tables, codec = data.build(args.prepare)
    if args.prepare:
        print("D43 inputs", gpu.sha(data.INPUTS), receipt["rows"], receipt["longest"])
        return
    if args.preview or args.launch:
        launch(receipt, args.preview)
        return
    seal, replies = predictions(receipt, prompts)
    if args.seal:
        write(data.PRED, seal)
        print("D43 predictions", gpu.sha(data.PRED), seal["record"]["seconds"])
        return
    pin = data.committed(local(data.PRED))
    expect(read(data.PRED) == seal, "D43 completions differ from the committed receipt")
    from scripts import v6_delivery_reply_score as scoring

    result = scoring.score(pin, positions, tables, codec, replies)
    expect(
        predictions(receipt, prompts)[0] == seal and data.committed(data.PRED) == pin
        and data.registered()[1] == receipt["code"], "Changed capture during D43 grading",
    )
    if args.score:
        write(data.SCORE, result)
    else:
        data.committed(local(data.SCORE))
        expect(read(data.SCORE) == result, "D43 score replay drift")
    print("D43", "scored" if args.score else "verified", gpu.sha(data.SCORE), "promotion", False)


if __name__ == "__main__":
    main()
