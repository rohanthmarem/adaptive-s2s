from __future__ import annotations

import argparse
import json
import os
import re

import spoken_reasoning as study


def check_protocol(release, local):
    current = json.loads(local.read_text())
    if current != release | {"calibration_sha256": current["calibration_sha256"]}:
        raise ValueError("The replication must retain all frozen conditions, methods and contrasts")


def main():
    stages = [f"{role}-{split}" for split in ("calibration", "held") for role in ("render", "recognize")]
    parser = argparse.ArgumentParser(description="Replay the archived study or run a separate CPU replication")
    parser.add_argument("action", choices=["verify", "prepare", "run", *stages])
    parser.add_argument("--name", help="Store a separate replication under out/synthesis/spoken_reasoning/replays")
    args = parser.parse_args()
    if args.name is not None:
        if not re.fullmatch(r"[\w-]+", args.name):
            parser.error("Use letters, digits, underscores or hyphens for the replication name")
        study.OUT = study.OUT / "replays" / args.name
        study.RESULT = study.OUT / "summary.json"
    elif args.action != "verify":
        parser.error("Use --name to keep the archived run unchanged")

    import format_spoken_reasoning as formatting
    from benchmark_spoken_reasoning import dataset_path, worker
    from guard_spoken_reasoning import guarded
    from summarize_spoken_reasoning import calibrated, summarize_run, validate_baseline

    reference = json.loads(formatting.FROZEN.read_text())
    if args.name:
        formatting.FROZEN = study.OUT / "format_protocol.json"
        formatting.REPORT = study.OUT / "format.json"
    os.setpriority(os.PRIO_PROCESS, 0, max(18, os.getpriority(os.PRIO_PROCESS, 0)))
    records = study.frozen()
    validate_baseline()
    if args.action == "prepare":
        print(study.OUT / "stimuli.jsonl", len(records), study.digest(study.OUT / "stimuli.jsonl"))
        return

    def run_stage(stage):
        guarded(stage, replay=args.name)
        if stage == "recognize-calibration":
            calibrated(create=True)
            formatting.protocol(freeze=True)
            check_protocol(reference, formatting.FROZEN)

    if args.action in stages:
        if args.action.endswith("-held"):
            formatting.protocol()
            check_protocol(reference, formatting.FROZEN)
        if os.environ.get("SPOKEN_REASONING_PARENT") == str(os.getppid()):
            worker(args.action)
        else:
            run_stage(args.action)
        return
    if args.action == "run":
        for stage in stages:
            run_stage(stage)
        summarize_run()
        formatting.run()
    check_protocol(reference, formatting.FROZEN)
    report = summarize_run(verify=True)
    formatted = formatting.run(verify=True)
    for condition in ("spoken", "three_rates", "both_noise_levels", "literal"):
        before = report["conditions"][condition]
        after = formatted["arms"]["spacing"]["outcomes"][condition]
        print(condition, study.encode(dict(
            n=before["n"], strict_direct=[before["strict_direct"], after["strict_direct"]],
            wrong=[before["wrong"], after["wrong"]], abstain=[before["abstain"], after["abstain"]],
        )))
    for path in (dataset_path("held"), study.RESULT, formatting.REPORT):
        print(path, study.digest(path))


if __name__ == "__main__":
    main()
