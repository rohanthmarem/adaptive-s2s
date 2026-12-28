import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from scripts import v6_delivery_score as primary
from scripts.v6_delivery_score import data, infer, measures, probe, src

REVISION = Path("experiments/encoder_v6/delivery_duplicate_check.json")
MARGIN = data.PLAN["decoding"]["margin"]


def views(rows, schedule, jobs, panel, stops):
    if len(rows) != 2 * len(panel):
        raise ValueError("Incomplete delivery archive")
    outputs = {}
    duplicates = []
    distinct = []
    pairs = []
    for i, (row, keys) in enumerate(zip(rows, schedule, strict=True)):
        if not row or set(keys) != set(row):
            raise ValueError("Arm schedule and results disagree")
        a, b = panel[i // 2]
        same = a["teacher_response"] == b["teacher_response"]
        variants = ({}, {})
        for name, ident in keys.items():
            if ident not in jobs:
                raise ValueError("Unknown physical request")
            prediction = row[name]
            first = ident not in outputs
            if outputs.setdefault(ident, prediction) != prediction:
                raise ValueError("Inconsistent copies of one physical response")
            left, right = jobs[ident]["answers"]
            if same != (left == right):
                raise ValueError("Reference bytes and token identity disagree")
            if prediction == {"failure": "interrupted"}:
                variants[0][name] = variants[1][name] = prediction
                continue
            infer.validate(prediction, stops)
            x, y = prediction["scores"]
            if first:
                (duplicates if same else distinct).append(abs(x - y))
            for variant, value in zip(variants, (x, y), strict=True):
                variant[name] = prediction | {"scores": [value, value]} if same else prediction
        pairs.append(variants)
    if set(outputs) != set(jobs) or not duplicates or not distinct:
        raise ValueError("Missing physical requests or reference groups")
    high = max(duplicates)
    low = min(distinct)
    if high > 8 * MARGIN or low <= 32 * high:
        raise ValueError("Duplicate differences are too large or overlap real comparisons")
    stats = {
        "physical": len(jobs),
        "interrupted": len(jobs) - len(duplicates) - len(distinct),
        "duplicates": len(duplicates),
        "duplicate_above_margin": sum(g > MARGIN for g in duplicates),
        "duplicate_max": high,
        "closest_distinct": low,
    }
    return [[r[k] for r in pairs] for k in (0, 1)], stats


def archived(oracle, panel):
    rows = infer.ledger(oracle)
    _, jobs, schedule, stamp = infer.plan(oracle)
    return views(rows, schedule, jobs, panel, stamp["stops"])


def score():
    from transformers import AutoTokenizer

    locks = {
        k: data.ps.committed(data.receipt(k)) for k in ("predictions", "requested", "posteriors")
    }
    files = data.pins(primary.CHECKS + ["scripts/v6_duplicate_score.py", str(REVISION)])
    issue = json.loads(REVISION.read_bytes())
    panel = infer.roster()
    rows, main = archived(False, panel)
    oracle, control = archived(True, panel)
    if [main, control] != issue["trial_counts"] or issue["distinct_margin"] != MARGIN:
        raise ValueError("Sealed reference audit changed")
    language = data.read("language")
    excluded = set(language["inputs"]["train"]["over_limit"])
    groups = src.pairs(src.read_index(), src.DATA["totals"])
    training = {
        x["teacher_response"].strip()
        for p in groups["train"]
        for x in p
        if x["utterance_id"] not in excluded
    }
    tok = AutoTokenizer.from_pretrained(data.reply.qd.TOKENIZER, local_files_only=True)

    @lru_cache(maxsize=8192)
    def words(tokens):
        if any(i >= len(tok) for i in tokens):
            raise ValueError("Generated ID outside vocabulary")
        return tok.decode(
            list(tokens), skip_special_tokens=False, clean_up_tokenization_spaces=False
        )

    def join(k):
        return primary.grade(
            rows[k],
            oracle[k],
            panel,
            lambda ids: words(tuple(ids)),
            training,
            set(tok.all_special_ids),
            language["stops"],
        )

    result = join(0)
    if result != join(1):
        raise ValueError("Alternative duplicate canonicalization changed a reported outcome")
    y = np.array([probe.NAMES.index(m["delivery"]) for pair in panel for m in pair])
    recognition = {k: measures.recognition(y, q) for k, q in probe.posteriors().items()}
    result.update(
        recognition=recognition,
        locks=locks,
        code={name: files[name] for name in primary.CHECKS},
        score_audit={
            "code": {name: sha for name, sha in files.items() if name not in primary.CHECKS},
            "original_guard_passed": False,
            "status": issue["revision"],
            "slot_invariant": True,
            "observations": [main, control],
        },
    )
    data.seal("test", result)
    for name, r in result["arms"].items():
        print(name, r["both"], r["reversed"], r["free"], r["finished"], r["failed"])
    print(result["effects"][primary.WIDE + "_vs_" + primary.CONTROL]["both"])
    print(result["gate"])


if __name__ == "__main__":
    argparse.ArgumentParser().parse_args()
    score()
