from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import uuid
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns

from scripts import run_v6_sentence_preview as original
from scripts import v6_crosswave_assignment as assignment
from scripts.v6_sentence_preview_record import digest, encode, fields, numbers, read, require, sha, write


HERE = Path("scripts/run_v6_sentence_preview_b.py")
TEST = Path("tests/test_run_v6_sentence_preview_b.py")
PLAN = Path("experiments/decode/sentence_preview_b/plan.json")
PROTOCOL = "ff4e1d02219d54e46b8095b8ce86381c365d815151ddb26e79a8e42041959093"
ROOT = Path("out/decode/sentence_preview_b")
LOG = Path("out/encoder_v6/d39realB.log")


@dataclass(frozen=True)
class Context:
    plan: dict
    original_job: str
    original_log: str
    controller: str


def local(path):
    require(path.resolve() == path.absolute() and not path.is_symlink(), "Redirected D39B evidence")
    return path


def exact(folder, names):
    require(local(folder).is_dir() and {p.name for p in folder.iterdir()} == set(names)
            and all(local(p).is_file() for p in folder.iterdir()), "Incomplete or extra evidence")


def source(folder, plan):
    header = read(local(folder / "source.json"))
    require(header == original.signature(plan, "t4", header["job"], header["pool"]),
            "Changed D39 T4 source")
    return header


def controller_exit(folder, success):
    info = read(local(folder / "exit.json"))
    fields(info, "source success controller_ns")
    numbers(info, "controller_ns", 1)
    require(info["source"] == sha(folder / "source.json") and info["success"] is success,
            "Invalid controller exit evidence")


def no_capacity(raw, job, pin):
    require(
        0 < len(raw) <= 16384 and digest(pin) and hashlib.sha256(raw).hexdigest() == pin
        and assignment.refused(raw, "sentencepreview-" + job[:8], "T4"),
        "Unproven preassignment failure",
    )


def previous_failure(plan, proof):
    folder = original.ROOT / "t4"
    exact(folder, {"source.json", "exit.json"})
    require(sha(folder / "exit.json") == proof["exit"] and sha(folder / "source.json") == proof["source"]
            and sha(local(LOG)) == proof["controller"], "Changed original D39 failure")
    job = source(folder, plan)["job"]
    controller_exit(folder, False)
    lines = LOG.read_bytes().splitlines(keepends=True)
    no_capacity(b"".join(lines[:proof["assignment_lines"]]), job, proof["assignment"])
    require(lines[-1].endswith(b"returned non-zero exit status 1.\n"), "Missing D39 controller error")
    return job


def registered():
    require(local(HERE).resolve() == Path(__file__).resolve() and sha(local(PLAN)) == PROTOCOL,
            "Changed D39B registration")
    config = json.loads(PLAN.read_bytes())
    paths = [str(HERE), str(PLAN), str(TEST), *config["pins"]]
    options = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "check": True, "timeout": 8}
    subprocess.run(["git", "ls-files", "--error-unmatch", "--", *paths], **options)
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *paths], **options)
    require(all(sha(local(Path(k))) == pin for k, pin in config["pins"].items()), "Changed D39B dependency")
    plan = original.registered()
    require(
        config["study"] == "D39B" and config["device"] == "t4" and config["m5"] is False
        and config["authority"] == plan["authority"]
        and config["local_result"] == str(local(ROOT / "t4.json"))
        and all(config[k] == plan["t4"][k] for k in ("budget_s", "timeout_s"))
        and all(config[k] == plan["panel"][k] for k in ("trials", "matched_triples")),
        "Unbound D39B experiment",
    )
    proof = config["original_failure"]
    return Context(plan, previous_failure(plan, proof), proof["controller"], sha(HERE))


def reservation(context, index, previous, header):
    return {
        "study": "D39B", "protocol": PROTOCOL, "controller": context.controller,
        "index": index, "previous": previous, "job": header["job"],
        "source": hashlib.sha256(encode(header)).hexdigest(),
    }


def outcome(slot, status):
    return {
        "status": status, "reservation": sha(local(slot / "reservation.json")),
        "transport": sha(local(slot / "transport.log")), "exit": sha(local(slot / "t4/exit.json")),
    }


def refusal_files(slot):
    return (
        slot / "reservation.json", slot / "transport.log", slot / "outcome.json",
        slot / "t4/source.json", slot / "t4/exit.json",
    )


def history(context):
    previous, used = context.original_log, {context.original_job}
    refusals = []
    admitted = None
    if local(ROOT).exists():
        slots = sorted(p for p in ROOT.iterdir() if p.name != "t4.json")
        for index, slot in enumerate(slots):
            require(
                admitted is None and slot.name == f"{index:06d}" and local(slot).is_dir()
                and {p.name for p in slot.iterdir()} == {"reservation.json", "transport.log", "outcome.json", "t4"},
                "D39B attempt missing, incomplete or already spent",
            )
            folder = local(slot / "t4")
            header = source(folder, context.plan)
            job = header["job"]
            require(job not in used and read(local(slot / "reservation.json")) ==
                    reservation(context, index, previous, header), "Changed D39B reservation")
            used.add(job)
            status = read(local(slot / "outcome.json"))
            require(
                status["status"] in {"NoCapacity", "returned"}
                and status == outcome(slot, status["status"]), "Modified D39B attempt evidence",
            )
            controller_exit(folder, status["status"] == "returned")
            previous = sha(slot / "outcome.json")
            if status["status"] == "NoCapacity":
                exact(folder, {"source.json", "exit.json"})
                require(all(p.stat().st_mode & 0o777 == 0o400 for p in refusal_files(slot)),
                        "Refusal evidence must remain owner-read-only")
                no_capacity((slot / "transport.log").read_bytes(), job, status["transport"])
                refusals.append({"job": job, "proof": previous, "assignment": status["transport"]})
            else:
                admitted = folder
    return refusals, previous, admitted


def launch(context):
    refusals, previous, admitted = history(context)
    require(admitted is None and not local(ROOT / "t4.json").exists(), "D39B already attempted or frozen")
    job = uuid.uuid4().hex
    require(job != context.original_job and all(r["job"] != job for r in refusals), "Repeated job")
    header = original.signature(context.plan, "t4", job, original.pool_status())
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    slot = ROOT / f"{len(refusals):06d}"
    slot.mkdir(mode=0o700)
    folder = slot / "t4"
    write(slot / "reservation.json", reservation(context, len(refusals), previous, header))
    start = perf_counter_ns()
    status = "stopped"
    proof = None
    log = slot / "transport.log"
    try:
        with tempfile.TemporaryDirectory(prefix="d39b-") as temp:
            cmd = original.remote_command(Path(temp).resolve(), folder, context.plan, header)
            require(source(folder, context.plan) == header, "Unexpected staged D39 header")
            with open(log, "x", opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
                with redirect_stdout(stream):
                    assignment.execute(cmd)
        status = "returned"
    except assignment.NoCapacity as error:
        proof = str(error)
        exact(folder, {"source.json"})
        no_capacity(log.read_bytes(), job, proof)
        status = "NoCapacity"
    except BaseException as error:
        write(slot / "stopped.json", {"error": type(error).__name__})
        raise RuntimeError("D39B stopped with a retained reservation") from None
    finally:
        if (folder / "source.json").is_file() and local(folder / "source.json").read_bytes() == encode(header):
            write(folder / "exit.json", {
                "source": sha(folder / "source.json"), "success": status == "returned",
                "controller_ns": perf_counter_ns() - start,
            })
    require(source(folder, context.plan) == header, "Changed controller source")
    controller_exit(folder, status == "returned")
    final = outcome(slot, status)
    if status == "NoCapacity":
        require(final["transport"] == proof, "Changed refusal before seal")
    write(slot / "outcome.json", final)
    if status == "NoCapacity":
        for path in refusal_files(slot):
            local(path).chmod(0o400)
    history(context)
    if status == "NoCapacity":
        raise assignment.NoCapacity(proof)
    return job


def verified(context):
    refusals, pin, folder = history(context)
    require(folder is not None, "No admitted D39B result")
    return {
        "study": "D39B", "protocol": PROTOCOL, "controller": context.controller,
        "original_failure": context.original_log, "refusals": refusals, "admission": pin,
        "evaluation": original.verify("t4", context.plan, folder),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("t4",), default="t4")
    action = parser.add_mutually_exclusive_group(required=True)
    for option in ("preview", "launch", "freeze", "verify"):
        action.add_argument("--" + option, action="store_true")
    args = parser.parse_args()
    context = registered()
    result = local(ROOT / "t4.json")
    if args.preview:
        refusals, _, admitted = history(context)
        print(json.dumps({
            "study": "D39B", "protocol": PROTOCOL, "device": "t4",
            "original_failed": True, "refusals": len(refusals), "spent": admitted is not None,
            "frozen": result.exists(), "packages": context.plan["t4"]["packages"],
            "uploads": sorted([*context.plan["uploads"], *original.INPUTS, "plan.json", "source.json"]),
        }))
        return
    if args.launch:
        try:
            print("returned", launch(context))
        except assignment.NoCapacity as exc:
            raise SystemExit(f"NoCapacity {exc}") from None
        return
    sys.path.insert(0, str(Path("src").resolve()))
    receipt = verified(context)
    if args.freeze:
        write(result, receipt)
    require(result.read_bytes() == encode(receipt), "Changed local D39B result")
    summary = receipt["evaluation"]["worker"]["result"]["summary"]
    print(json.dumps({k: summary[k] for k in ("trials", "triples", "status", "matched_accepted", "failures")}))


if __name__ == "__main__":
    main()
