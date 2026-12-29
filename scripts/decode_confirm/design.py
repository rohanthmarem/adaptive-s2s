from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from decode_kernels.analysis import valid

ROOT = Path("experiments/decode/qwen_conv/d17")
BASE = ROOT.parent / "d16e" / "pilot"
PRIOR_IDS = (0, 44, 21, 32, 12, 45, 7, 42)
IDS = tuple(i for i in range(50) if i not in PRIOR_IDS)
ARMS = ("d15", "sme")
COLD = {"cold0": (1, "d15"), "cold1": (1, "sme"), "cold2": (49, "sme"), "cold3": (49, "d15")}
ROLES = {"checks": ["checks"], "audit": ["audit"], "warm": ["warm"], "cold": list(COLD)}
STAGES = tuple(ROLES)
HISTOGRAM = {(111, 6): 6, (112, 7): 4, (113, 8): 10, (114, 9): 4, (115, 7): 4,
             (115, 10): 2, (116, 8): 7, (117, 9): 3, (118, 10): 2}


def ordering(mirror):
    valid(mirror in (0, 1), "unknown_mirror")
    ranks = range(len(IDS))
    for rank in reversed(ranks) if mirror else ranks:
        arms = ARMS[::-1] if (rank % 4 in (1, 2)) != bool(mirror) else ARMS
        for arm in arms:
            yield mirror, IDS[rank], arm


def duplicates(signatures, previous):
    valid(len(signatures) == len(IDS) and len(previous) == len(PRIOR_IDS), "signature_inventory")
    rows = [tuple(x) for x in signatures]
    old = {tuple(x) for x in previous}
    valid(all(len(pair) == 2 and all(isinstance(h, str) and len(h) == 64 for h in pair)
              for pair in [*rows, *old]), "signature_fields")
    seen = set(old)
    first = []
    for index, pair in zip(IDS, rows, strict=True):
        if pair not in seen:
            first.append(index)
            seen.add(pair)
    old_ids = {a for a, _ in old}
    old_slots = {b for _, b in old}
    return dict(unique_ids=len({a for a, _ in rows}), unique_slots=len({b for _, b in rows}),
                prior_prompt_matches=sum(a in old_ids for a, _ in rows),
                prior_slot_matches=sum(b in old_slots for _, b in rows),
                unique_pairs=len(set(rows)), repeated_from_prior=sum(pair in old for pair in rows),
                first_new_ids=first, all_distinct=len(first) == len(IDS))


def admit(stage, window, now):
    valid(stage in STAGES and window["stage"] == stage, "unexpected_stage")
    start, end = (datetime.fromisoformat(window[key]).timestamp() for key in ("opens", "closes"))
    valid(all(window[key].endswith("+00:00") for key in ("opens", "closes")), "timezone")
    valid(start <= now < end and datetime.fromtimestamp(start, timezone.utc).date().isoformat() == "2026-12-29",
          "outside_window")
    return end


def require_fallback(outcome, ref):
    valid(outcome["index"] == ref["index"] == 1 and outcome["attempts"] == 150
          and outcome["projections"] == 0 and outcome["updates"] == (ref["steps"] - 1) * 18
          and outcome["ids_sha256"] == ref["ids_sha256"] and outcome["limited"] == ref["limited"]
          and outcome["stop"] == ref["stop"] and outcome["steps"] == ref["steps"]
          and outcome["restored"] is True, "forced_fallback")


def verify_signatures(manifest):
    new = manifest["current"]
    old = manifest["prior"]
    valid([r["index"] for r in new] == list(IDS) and [r["index"] for r in old] == list(PRIOR_IDS),
          "cohort_identity")
    valid(Counter(tuple(r["shape"]) for r in new) == HISTOGRAM, "unexpected_shapes")

    def signatures(rows):
        return [(r["prompt_sha256"], r["slots_sha256"]) for r in rows]

    return duplicates(signatures(new), signatures(old))


def check_routes(audits, manifest, stopping, limit):
    valid([r["index"] for r in audits] == list(IDS), "audit_incomplete")
    for row, source in zip(audits, manifest["current"], strict=True):
        valid(row["shape"] == source["shape"] and row["index"] == source["index"], "audit_source")
        valid(0 < row["steps"] <= limit and len(row["ids_sha256"]) == 64, "audit_result")
        valid((row["stop"] in stopping and not row["limited"])
              or (row["stop"] is None and row["limited"] and row["steps"] == limit), "termination")


def geometry(spec, manifest):
    shapes = {row["index"]: row["shape"] for row in manifest["current"]}
    return spec | {"validation_order": {"shapes": shapes}}
