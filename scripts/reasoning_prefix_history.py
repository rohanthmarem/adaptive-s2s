from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from scripts import reasoning_prefix_reply as base


p97 = base.p97
require = p97.require
CONTRACT = {
    "study": "P103H", "version": 1, "scope": "isolated_file_with_prior_text_no_playback",
    "promotion": False,
}
PLAN = p97.RECORDS / "prefix_history_plan.json"
LOCK = p97.RECORDS / "prefix_history_sources.json"
PLAN_SHA = "16c378122921e2959a524d2d2224e5d6a70862cb9eba41fa67e48de52a2db9ee"
FILES = {
    "scripts/reasoning_prefix_history.py",
    "src/inkling_duplex/prefix_history.py",
    "tests/test_reasoning_prefix_history.py",
}


def options(argv=None):
    cli = argparse.ArgumentParser(description="P103H reply with caller history", allow_abbrev=False)
    cli.add_argument("--file", type=Path, required=True)
    cli.add_argument("--history-file", type=Path, required=True, action="append")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--control", choices=("audio", "text"), required=True)
    cli.add_argument("--audit", action="store_true")
    cli.add_argument("--compare", type=Path, metavar="PRIOR_DIRECTORY")
    args = cli.parse_args(argv)
    if len(args.history_file) != 1:
        cli.error("Supply exactly one history file")
    args.history_file = args.history_file[0]
    args.asr, args.mode = "stream", "complete"
    return args


def source_lock():
    p97.committed(PLAN, PLAN_SHA)
    sha = p97.committed(LOCK)
    plan = json.loads(PLAN.read_bytes())
    lock = json.loads(LOCK.read_bytes())
    require(all(plan[key] == value for key, value in CONTRACT.items())
            and plan["base"]["p97_plan_sha256"] == p97.PLAN_SHA
            and lock["study"] == CONTRACT["study"] and lock["version"] == CONTRACT["version"]
            and lock["plan"] == PLAN_SHA and set(lock["files"]) == FILES,
            "Different P103H protocol or incomplete source lock")
    p97.committed(Path("scripts/reasoning_prefix_reply_sources.py"), plan["base"]["source_pins_sha256"])
    for path, digest in lock["files"].items():
        require(p97.committed(Path(path)) == digest, "P103H source changed")
    require(p97.digest(LOCK) == sha and p97.digest(PLAN) == PLAN_SHA, "Source lock changed")
    return sha


def authorization():
    return (source_lock(), *base.auth.authorized())


def validate(info, folder):
    require(all(info[key] == value for key, value in CONTRACT.items()) and info["promotion"] is False
            and info["error"] is None and re.fullmatch("[0-9a-f]{64}", info["sources"]),
            "Invalid caller-history receipt")
    speech = info["speech"]
    proof = base.validate(speech, folder)
    row = speech["request"]
    history = info["history"]
    count = history["count"]
    require(type(count) is int and count >= 1 and set(history) == {"count", "sha256", "support"}
            and history["support"] == ("training_format" if count == 1 else "extrapolation")
            and re.fullmatch("[0-9a-f]{64}", history["sha256"]) and row["history"] == history
            and re.fullmatch("[0-9a-f]{64}", row["text_prompt_sha256"])
            and 1 <= row["text_prompt_tokens"] <= 224 and speech["error"] is None,
            "Missing or inconsistent prompt history")
    span = row["audio_span"]
    if speech["control"] == "audio":
        require(type(span) is list and len(span) == 2 and all(type(x) is int for x in span)
                and 0 < span[0] < span[1] < row["prompt_tokens"] - 1
                and span[1] - span[0] == row["audio_tokens"],
                "Invalid bound audio span")
    else:
        require(span is None and row["text_prompt_sha256"] == row["prompt_sha256"]
                and row["text_prompt_tokens"] == row["prompt_tokens"], "Text bypass changed")
    return proof | {
        "history": history, "sources": info["sources"], "audio_span": span,
        "text_prompt_sha256": row["text_prompt_sha256"], "text_prompt_tokens": row["text_prompt_tokens"],
    }


def compare(path, proof):
    report = path / "model.json"
    require(report.is_file() and not report.is_symlink() and 0 < report.stat().st_size <= 1_000_000,
            "Invalid P103H replay receipt")
    prior = json.loads(report.read_bytes())
    require(prior["speech"]["pid"] != os.getpid() and prior["speech"]["audio"] == proof["audio"]
            and p97.encoded(validate(prior, path)) == p97.encoded(proof),
            "New process replay changed the caller history or speech chain")
    return {"exact": True, "prior_sha256": p97.digest(report)}


def run(args, authorized, start):
    from inkling_duplex.prefix_history import History, bind_history
    from scripts import v6_attention_reply as app
    from scripts import v6_call as calls

    app.fresh_process()
    sources, sha, binding = authorized
    args.file = args.file.expanduser().resolve(strict=True)
    args.out = args.out.expanduser().resolve()
    history_path = args.history_file.expanduser()
    for sealed in (p97.ROOT, app.parity.job.WORK / "runs", p97.RECORDS):
        require(not any(path.is_relative_to(sealed.resolve())
                        for path in (args.file, args.out, history_path.resolve())),
                "Choose unsealed caller files and a new output directory")
    history = History.from_file(history_path)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    speech = {
        **base.CONTRACT, "control": args.control, "audit": args.audit, "pid": os.getpid(),
        "binding": sha, "g960": binding["g960"], "scientific_gate": binding["scientific_gate"],
        "latency_eligible": not args.audit, "audio": None, "error": None,
    }
    info = {**CONTRACT, "sources": sources, "history": history.identity(), "speech": speech, "error": None}
    with TemporaryDirectory(dir=args.out) as temp:
        folder = Path(temp)
        try:
            with base.serving(args, binding) as (owner, source, record, pins), calls.speech_environment():
                agent = bind_history(owner, history=history)
                speech.update(startup_s=perf_counter() - start, pins=pins)
                began = perf_counter()
                try:
                    timing, produced = app.tone.isolated(args, record, agent, source, folder)
                finally:
                    speech["isolated_s"] = perf_counter() - began
                    agent.invalidate()
                    agent.generator = None
                    if agent.measurements:
                        (speech["request"],) = agent.measurements
                speech["timing"] = timing
            require(produced, "No speech approved")
            proof = validate(info, folder)
            if args.compare:
                info["replay"] = compare(args.compare.expanduser().resolve(strict=True), proof)
            require(authorization() == authorized, "Changed P103H sources or P103 authorization")
            os.link(folder / "reply.wav", args.out / "reply.wav")
            speech["audio"] = proof["audio"]
        except BaseException as exc:
            info["error"] = speech["error"] = type(exc).__name__
            raise
        finally:
            info["wall_s"] = perf_counter() - start
            info["peak_rss_bytes"] = p97.peak()
            app.tone.save(args.out / "model.json", info)
    return info


def main(argv=None):
    start = perf_counter()
    args = options(argv)
    os.chdir(base.ROOT)
    p97.one_thread()
    sys.path[:0] = [str(base.ROOT / name) for name in (
        "src", "scripts", "out/e2v_study/lib", "out/encoder_v6/lib", "out/encoder_v6/apple_inference/lib",
    )]
    authorized = authorization()
    from guard_spoken_reasoning import environment, preflight

    preflight()
    os.environ.update(environment())
    import torch

    torch.set_num_threads(1)
    info = run(args, authorized, start)
    print(json.dumps({"audio": info["speech"]["audio"], "wall_s": info["wall_s"]}))


if __name__ == "__main__":
    main()
