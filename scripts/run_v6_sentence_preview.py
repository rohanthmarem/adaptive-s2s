from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from time import perf_counter_ns, time_ns

from scripts.v6_sentence_preview_record import compact, digest, encode, fields, numbers, read, replay, require, sha, write


HERE = Path("scripts/run_v6_sentence_preview.py")
TRAINER = Path("scripts/v6_sentence_preview_t4.py")
PLAN = Path("experiments/decode/sentence_preview/plan.json")
PROTOCOL = "67cf33236e3777a2ac9dc17d516b49f46b264751c193f8e8823ea1fd11e41bde"
ROOT = Path("out/decode/sentence_preview")
P40 = Path("experiments/encoder_v6/tone_attention_predictions.json")
DEV = Path("out/encoder_v6/tone/dev_tone.npz")
JOB = "95745f20da32487683e621aaece0aa69"
ORIGINAL = DEV.parent / "attention/runs" / JOB
INPUTS = {"dev_tone.npz": DEV, "context.pt": ORIGINAL / "context.pt"}
STUDY = "sentence_preview"


def registered():
    require(HERE.resolve() == Path(__file__).resolve() and sha(PLAN) == PROTOCOL, "Expected sealed D39 plan")
    plan = read(PLAN)
    launcher = re.sub(rb"(?m)^PROTOCOL = .*$", b"", HERE.read_bytes(), count=1)
    require(hashlib.sha256(launcher).hexdigest() == plan["launcher_without_protocol"], "Changed D39 launcher")
    paths = [str(HERE), str(PLAN), *plan["sources"]]
    options = {"stdin": subprocess.DEVNULL, "timeout": 8, "check": True}
    subprocess.run(["git", "ls-files", "--error-unmatch", "--", *paths], stdout=subprocess.DEVNULL, **options)
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *paths], **options)
    for name, expected in plan["sources"].items():
        path = Path(name)
        require(path.resolve() == path.absolute() and sha(path) == expected, f"Changed source {name}")
    prior = json.loads(P40.read_bytes())
    worker = prior["worker"]
    dev = json.loads(P40.with_name("tone_readout_inputs.json").read_bytes())["files"]["dev"]
    qwen = json.loads(P40.with_name("qwen_lock.json").read_bytes())
    require(
        prior["job"] == worker["job"] == JOB and worker["study"] == "tone_attention"
        and worker["model_sha"] == plan["backbone"] and worker["unchanged"] is True
        and worker["validation"]["replay"] is True
        and prior["plan"] == worker["plan"] == plan["sources"][str(P40.with_name("tone_attention_plan.json"))]
        and plan["inputs"] == {"context.pt": worker["outputs"]["context.pt"], dev["file"]: dev["sha"]}
        and qwen["inputs"]["tokenizer"] == plan["tokenizer"], "Changed P40 authority",
    )
    for name, path in INPUTS.items():
        require(path.resolve() == path.absolute() and 0 < path.stat().st_size <= 4_000_000
                and sha(path) == plan["inputs"][name], "Changed P40 input")
    return plan


def cached(plan):
    prior = json.loads(P40.read_bytes())["worker"]
    require(
        sha(ORIGINAL / "source.json") == prior["source"]
        and json.loads((ORIGINAL / "complete.json").read_bytes()) == prior
        and {p.name for p in ORIGINAL.iterdir()} == set(prior["outputs"]) | {"complete.json", "source.json"},
        "Missing original P40 receipt",
    )
    home = Path(os.environ.get("HF_HOME", Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "huggingface"))
    hub = Path(os.environ.get("HF_HUB_CACHE", os.environ.get("HUGGINGFACE_HUB_CACHE", home / "hub")))
    snapshot = hub / "models--Qwen--Qwen3.5-0.8B/snapshots" / plan["revision"]
    tokenizer = Path("out/encoder_v6/qwen/0.8B") / plan["revision"]
    assets = [
        *(tokenizer / name for name in plan["tokenizer"]),
        *(snapshot / name for name in [*plan["weights"], "config.json"]),
        *(Path("out/synthesis/accelerate") / name for name in plan["m5"]["kokoro"]),
        Path("out/encoder_v6/speech_home/.cache/adaptive-s2s/kokoro/voices-v1.0.bin"),
    ]
    for path in assets:
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(path.name)
    return {
        "cached_files": len(assets), "weights_hashed_at_guarded_launch": True,
        "x86_initialization_fallback": (DEV.parent / "attention/initial/seedt429.npz").is_file(),
    }


def pool_status():
    stdout = subprocess.check_output(["colab-pool", "status"], stdin=subprocess.DEVNULL, timeout=15)
    lines = re.sub(r"\x1b\[[0-9;]*m", "", stdout.decode())
    states = re.findall(
        r"(?m)^[ \t]*\|?[ \t]*(mac|vm)[ \t]*\|[ \t]*(FREE|BUSY(?: \([1-9][0-9]* active\))?)[ \t]*\|",
        lines,
    )
    rows = [(account, state.split()[0]) for account, state in states]
    require(len(rows) == 2 and len(dict(rows)) == 2, "Expected both Colab account states")
    return {"accounts": dict(rows), "checked_ns": time_ns(), "status_sha": hashlib.sha256(stdout).hexdigest()}


def signature(plan, device, job, status):
    fields(status, "accounts checked_ns status_sha")
    numbers(status, "checked_ns", 1)
    accounts = status["accounts"]
    require(
        re.fullmatch("[0-9a-f]{32}", job) and device in {"t4", "m5"}
        and digest(status["status_sha"]) and set(accounts) == {"mac", "vm"}
        and set(accounts.values()) <= {"FREE", "BUSY"}
        and (device == "m5" or "FREE" in accounts.values()), "Missing pool status or invalid D39 job",
    )
    files = plan["inputs"] | {"plan.json": PROTOCOL}
    if device == "t4":
        files.update({key: plan["sources"][name] for key, name in plan["uploads"].items()})
    return {
        "job": job, "study": STUDY, "device": device, "protocol": PROTOCOL,
        "launcher": sha(HERE), "pool": status, "files": files,
        "trainer": plan["sources"][str(TRAINER if device == "t4" else Path("scripts/v6_sentence_preview_m5.py"))],
    }


def remote_command(temp, target, plan, header):
    from scripts.v6_frozen_job import stage

    paths = {key: Path(name) for key, name in plan["uploads"].items()} | INPUTS | {"plan.json": PLAN}
    timeout = plan["t4"]["timeout_s"]
    command = stage(temp, target, "sentencepreview", header["job"], TRAINER, paths, header, "5.27.1", timeout)
    require(command[8:10] == ["--pip", "transformers==5.27.1"], "Unexpected package arguments")
    command[9] = " ".join(plan["t4"]["packages"])
    uploads = sorted({Path(k).parts[0] for k in paths} | {"source.json"})
    expected = [
        "colab-pool", "run", "--account", "auto", "--gpu", "T4", "--session", "sentencepreview-" + header["job"][:8],
        "--pip", command[9],
    ]
    for item in uploads:
        expected.extend(["--upload", f"{temp / item}:/content/{item}"])
    expected.extend([
        "--download", f"/content/results:{target}", "--download-on-fail", "--timeout", str(timeout),
        str(temp / "colab_entry.py"), "--", "--job", header["job"], "--study", STUDY,
        "--source", sha(target / "source.json"),
    ])
    require(expected == command, "D39 must use the registered single auto-release T4 request")
    return command


def launch(device, plan, folder):
    require(not folder.exists() and not folder.is_symlink(), "D39 attempt already exists")
    if device == "m5":
        from scripts import v6_sentence_preview_m5 as mac

        mac.fresh()
        cached(plan)
    header = signature(plan, device, uuid.uuid4().hex, pool_status())
    start = perf_counter_ns()
    success = False
    try:
        if device == "m5":
            mac.launch(folder, header, plan)
        else:
            from scripts.v6_study_job import execute

            with tempfile.TemporaryDirectory(prefix="d39-") as temp:
                command = remote_command(Path(temp), folder, plan, header)
                execute(command)
        success = True
    finally:
        source = folder / "source.json"
        if source.is_file() and source.read_bytes() == encode(header):
            write(folder / "exit.json", {
                "source": sha(source), "success": success, "controller_ns": perf_counter_ns() - start,
            })


def validate_resources(device, plan, record, guard):
    info = record["resources"]
    result = record["result"]
    conf = plan[device]
    packages = result["packages"]
    fields(packages, "onnxruntime kokoro-onnx numpy")
    require(
        packages["onnxruntime"] == "1.32.0" and packages["kokoro-onnx"] == "0.6.1"
        and re.fullmatch(r"\d+\.\d+\.\d+", packages["numpy"])
        and record["guards"] == conf["guards"] and record["elapsed_ns"] < conf["budget_s"] * 10**9,
        "Unexpected D39 versions, timing or guard checks",
    )
    if device == "t4":
        fields(info, "hardware runtime torch cuda before after fetch_ns load_ns peak_bytes reserved_bytes threads interop")
        numbers(info, "fetch_ns load_ns peak_bytes reserved_bytes threads interop", 1)
        require(
            guard is None and re.fullmatch(r"(?:NVIDIA )?(?:Tesla )?T4", info["hardware"])
            and info["runtime"] == "5.27.1" and info["before"] == info["after"] == plan["backbone"]
            and info["threads"] == info["interop"] == 1 and info["peak_bytes"] <= info["reserved_bytes"]
            and info["fetch_ns"] + info["load_ns"] + result["setup_ns"] + result["panel_ns"] <= record["elapsed_ns"]
            and re.fullmatch(r"\d+\.\d+\.\d+(?:\+cu\d+)?", info["torch"])
            and re.fullmatch(r"\d+\.\d+", info["cuda"]), "Invalid T4 environment",
        )
    else:
        from scripts.v6_sentence_preview_m5 import validate

        fields(info, "hardware MLX_ENABLE_TF32 packages")
        fields(info["packages"], "torch transformers mlx mlx-lm")
        require(all(re.fullmatch(r"\d+\.\d+\.\d+(?:[.+-][\w.-]+)?", v) for v in info["packages"].values()),
                "Invalid M5 package versions")
        facts = ("samples peak_bytes growth_mib worker_threads pressure initial_swapouts swapouts "
                 "min_free_inactive_gib min_file_backed_gib min_free_swap_mib stable_s")
        fields(guard, facts + " admission completed wall_s hardware")
        fields(guard["admission"], facts)
        for part in (guard, guard["admission"]):
            numbers(part, "worker_threads pressure initial_swapouts swapouts")
            require(all(type(part[k]) in (float, int) for k in facts.split()), "Non-numeric M5 counters")
        validate(guard, conf["limits"], True)
        validate(guard["admission"], conf["limits"], False)
        require(
            guard["completed"] is True and guard["worker_threads"] > 0
            and conf["limits"]["stable_s"] <= guard["admission"]["stable_s"] == guard["stable_s"]
            and guard["admission"]["initial_swapouts"] == guard["initial_swapouts"]
            and guard["admission"]["samples"] < guard["samples"]
            and record["elapsed_ns"] / 1e9 <= guard["wall_s"] <= conf["budget_s"]
            and guard["hardware"] == info["hardware"] and re.fullmatch(r"Apple M5(?: Max| Pro)?", info["hardware"])
            and info["MLX_ENABLE_TF32"] == "0", "Invalid M5 guard evidence",
        )


def verify(device, plan, folder):
    from inkling_duplex.sentence_preview import _ids
    from scripts.v6_sentence_preview_native import _prompts

    expected = {"source.json", "exit.json", "complete.json", "requests.jsonl"}
    if device == "m5":
        expected.add("guard.json")
    require({p.name for p in folder.iterdir()} == expected and all(
        p.resolve() == p.absolute() and p.is_file() and 0 < p.stat().st_size <= 8_000_000 for p in folder.iterdir()
    ), "Incomplete, redirected or extraneous D39 artifact")
    source = folder / "source.json"
    header = read(source)
    require(header == signature(plan, device, header["job"], header["pool"]), "Changed launch identity")
    exit_info = read(folder / "exit.json")
    fields(exit_info, "source success controller_ns")
    numbers(exit_info, "controller_ns", 1)
    record = read(folder / "complete.json")
    require(exit_info["success"] is True and record["source"] == exit_info["source"] == sha(source)
            and exit_info["controller_ns"] >= record["elapsed_ns"], "Inconsistent worker/controller receipt")
    rows = replay(folder / "requests.jsonl", record)
    prompts = {index: _ids(ids) for index, ids in _prompts(DEV.read_bytes()).items()}
    require(all(r["prompt"] == prompts[r["row"]] for r in rows), "Changed issued prompt")
    guard = read(folder / "guard.json") if device == "m5" else None
    validate_resources(device, plan, record, guard)
    result = record["result"]
    identity = {
        "study": "D39", "scope": "P40_exposed_development_context", "device": plan[device]["native"],
        "p40": plan["sources"][str(P40)], "checkpoint": plan["inputs"]["context.pt"],
        "backbone": plan["backbone"], "inputs": plan["inputs"]["dev_tone.npz"],
        "voice": plan["t4"]["kokoro"]["voices-v1.0.bin"],
        "kokoro": plan["m5"]["kokoro"] if device == "m5" else plan["t4"]["kokoro"]["kokoro-v1.0.onnx"],
        "sample_rate": 24000, "gap": 4320, "cap": 192, "stops": [248046, 248044],
        "timing_evidence": True, "origin": "fresh_stream_start",
    }
    require(encode({k: result[k] for k in identity}) == encode(identity), "Unexpected D39 backend or pins")
    return {
        "study": "D39", "device": device, "protocol": PROTOCOL, "job": header["job"],
        "launcher": header["launcher"], "pool": header["pool"], "guard": guard, "controller": exit_info,
        "complete_sha": sha(folder / "complete.json"), "worker": record, **compact(rows),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", required=True, choices=("t4", "m5"))
    options = parser.add_mutually_exclusive_group(required=True)
    for option in ("preview", "launch", "freeze", "verify"):
        options.add_argument("--" + option, action="store_true")
    args = parser.parse_args()
    plan = registered()
    device = args.device
    folder = ROOT / device
    result = PLAN.with_name(device + ".json")
    require(result.as_posix() == plan[device]["result"] and folder.resolve() == folder.absolute()
            and result.resolve() == result.absolute(), "Unexpected D39 destination")
    if args.preview:
        report = cached(plan) if device == "m5" else {
            "uploads": sorted([*plan["uploads"], *INPUTS, "plan.json", "source.json"]),
            "packages": plan["t4"]["packages"],
        }
        print(encode(report | {
            "study": "D39", "device": device, "protocol": PROTOCOL, "inputs": plan["inputs"],
            "attempt_exists": folder.exists(), "frozen": result.exists(), "result": str(result),
        }).decode(), end="")
        return
    if args.launch:
        require(not result.exists(), "D39 result already frozen")
        launch(device, plan, folder)
        print("Worker exited. Replay and freeze with --freeze.")
        return
    sys.path.insert(0, str(Path("src").resolve()))
    receipt = verify(device, plan, folder)
    if args.freeze:
        write(result, receipt)
    require(result.read_bytes() == encode(receipt), "Changed frozen D39 receipt")
    summary = receipt["worker"]["result"]["summary"]
    print(json.dumps({k: summary[k] for k in ("trials", "triples", "status", "matched_accepted", "failures")}))


if __name__ == "__main__":
    main()
