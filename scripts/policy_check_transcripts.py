from __future__ import annotations

import argparse
import json
from itertools import groupby
from pathlib import Path

from policy_check_data import digest
from policy_check_hidden import FrozenCache, cpu
from policy_check_live_data import (
    BASE,
    OUT,
    PROTOCOL,
    RESULTS,
    assign_donors,
    paired,
    signals,
)
from policy_check_live_eval import panel, question_scores, recognition
from policy_check_projection import write
from threadpoolctl import threadpool_limits

from inkling_duplex.policy_check_live import CheckPolicy


def transcripts(data=OUT, results=RESULTS):
    reference = json.loads(results.read_text())
    path = data / "accepted.jsonl"
    if digest(path) != reference["accepted_sha256"] or digest(PROTOCOL) != reference["protocol_sha256"]:
        raise ValueError("Endpoints or transcripts changed")
    if json.loads((data / "recognizer.json").read_text()) != reference["recognizer"]:
        raise ValueError("Recognizer changed")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != reference["coverage"]["accepted"] or len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Incomplete or duplicate endpoint sample")
    if any(paired(r["key"]) != ("reference_text" in r) for r in rows):
        raise ValueError("Changed recognition pairs")
    observed = recognition([r for r in rows if "reference_text" in r])
    if any(v != reference["same_whisper_recognizer"][k] for k, v in observed.items()):
        raise ValueError("Changed transcript metrics")
    return rows, {
        "n": len(rows),
        "accepted_sha256": reference["accepted_sha256"],
        "protocol_sha256": reference["protocol_sha256"],
        "same_whisper_recognizer": observed,
    }


def transfer(planner, rows, blocks, hidden):
    for row, frames, ticks in zip(rows, blocks, hidden, strict=True):
        if len(ticks) != row["check"]["speech_ticks"] or len(frames) // 4 != len(ticks):
            raise ValueError("Encoder endpoint changed")
        text, evidence = row["text"], row["check"]["evidence"]
        active, scores = question_scores(planner, text, evidence, {"hidden": (frames, ticks)})
        plan = planner.plan(text, ticks, frames=frames, evidence=evidence)
        if active != row["active"] or scores["text"] != row["scores"]["text"]:
            raise ValueError("Changed lexical control")
        if (plan.action == "answer_check") != (active and scores["hidden"] >= planner.base.threshold):
            raise ValueError("Planner and score disagree")
        scores.update(missing=scores["text"], contour=row["scores"]["contour"])
        yield row | {"scores": scores}


def rescore(data, rows, bundle, sidecar):
    policy = CheckPolicy.load("check-hidden", sidecar, BASE, bundle)
    cache = FrozenCache(bundle)
    if cache.info["encoder_sha256"] != policy.graph:
        raise ValueError("Graph changed")
    updated = []
    for _, members in groupby(rows, key=lambda r: r["meeting"]):
        group = list(members)
        blocks = [signals(data, row)[0] for row in group]
        updated.extend(transfer(policy.projection, group, blocks, cache.steps(blocks)))
    donors = assign_donors(updated)
    by_key = {row["key"]: row for row in updated}
    matched = []
    for row in updated:
        donor = donors.get(row["key"])
        if donor != row["donor"]:
            raise ValueError("Changed matched utterances")
        if donor:
            other = by_key[donor]["scores"]
            scores = row["scores"]
            scores["shuffled"] = scores["text"] + (other["hidden"] - other["text"])
            matched.append(row)
    threshold = policy.base.threshold
    return policy.identity() | {
        "mark_or_hint": panel(updated, threshold, ("text", "contour", "hidden", "missing")),
        "matched_speaker_and_word_count": panel(
            matched, threshold, ("text", "contour", "shuffled", "hidden")
        ),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(
        description="Verify frozen Whisper text and optionally rescore saved live acoustic frames."
    )
    cli.add_argument("--data", type=Path, default=OUT)
    cli.add_argument("--bundle", type=Path)
    cli.add_argument("--sidecar", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    if bool(args.bundle) != bool(args.sidecar):
        cli.error("Supply both --bundle and --sidecar to rescore saved frames")
    if args.out and (args.out.suffix != ".json" or args.out.exists()):
        cli.error("Use a fresh JSON output path")
    rows, report = transcripts(args.data)
    if args.bundle:
        cpu()
        with threadpool_limits(limits=1):
            report.update(rescore(args.data, rows, args.bundle, args.sidecar))
    if args.out:
        write(args.out, report)
    print(json.dumps(report, indent=2, allow_nan=False))
