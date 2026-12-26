from __future__ import annotations

import json
import math
from collections import Counter
from statistics import fmean

from scripts.maptask_download import checksum, read_checked, save
from scripts.maptask_eval import load_records, match
from scripts.maptask_open_report import ABSTAIN, ACK, OPEN, REQUEST, decide
from scripts.maptask_report import DIR, encode, rounded

LOCK_SHA = "eebee4e7ad16851f1a7d59732ca917db265d674973533520cc68716d87d81633"
LOCK = json.loads(read_checked(DIR / "maptask_open_lock.json", LOCK_SHA))
CONFIG = json.loads(read_checked(DIR / "maptask_open_protocol.json", LOCK["protocol"]))


def raw_scores(source, head, fold):
    key = f"{source}/{fold}/{head}.json"
    item = json.loads(read_checked(OPEN / key, LOCK["fits"][key]))
    if (item["input"], item["head"], item["held"], item["protocol"]) != (
        source,
        head,
        fold,
        LOCK["protocol"],
    ):
        raise ValueError("Changed frozen fold")
    return item


def oof(rows, source, head):
    scores = {}
    for fold in CONFIG["cross_fit"]["held_out_train_quads"]:
        data = raw_scores(source, head, fold)["oof"]
        ids = [r["id"] for r in rows if int(r["group"][1]) == fold]
        if list(data) != ids or any(not math.isfinite(value) for value in data.values()):
            raise ValueError("Unexpected calibration row")
        scores.update(data)
    if len(scores) != len(rows):
        raise ValueError("Missing cross-fitted predictions")
    return scores


def calibrated(rows, source, head):
    raw = oof(rows, source, head)
    params = LOCK["heads"][source][head]
    return {k: 1 / (1 + math.exp(-params["slope"] * value - params["bias"])) for k, value in raw.items()}


def incidence(rows, scope, actions, req, ack):
    ids = [r["id"] for r in rows]
    if not ids:
        return None
    calls = Counter(actions[i] for i in ids)
    return [
        len(ids),
        fmean(r["target"] is not None for r in rows),
        fmean(scope[i] for i in ids),
        fmean(req[i] for i in ids),
        fmean(ack[i] for i in ids),
        calls[REQUEST] / len(ids),
        calls[ACK] / len(ids),
        calls[ABSTAIN] / len(ids),
    ]


def diagnose(rows):
    scope = calibrated(rows, "alpha157", "scope")
    paired = calibrated(rows, "alpha157", "paired")
    main = CONFIG["main"]
    cuts = LOCK["policies"][main["input"] + "/" + main["policy"]]["cuts"][str(main["budget"])]
    pairs = match(rows)
    ids = {k for pair in pairs for k in pair}
    members = [r for r in rows if r["id"] in ids]
    request = {i: s * paired[i] for i, s in scope.items()}
    ack = {i: s * (1 - paired[i]) for i, s in scope.items()}
    actions = {i: decide(request[i], ack[i], cuts) for i in request}

    def profile(sample):
        return incidence(sample, scope, actions, request, ack)

    def buckets(sample):
        return {
            "all": profile(sample),
            "by_act": {
                k: profile([r for r in sample if r["act"] == k]) for k in sorted({r["act"] for r in sample})
            },
            "by_words": {
                str(n): profile([r for r in sample if len(r["text"].split()) == n]) for n in range(1, 9)
            },
            "by_label_words": {
                name: {
                    str(n): profile(
                        [r for r in sample if r["target"] == label and len(r["text"].split()) == n]
                    )
                    for n in range(1, 9)
                }
                for label, name in ((REQUEST, "request"), (ACK, "acknowledge"), (None, "other"))
            },
        }

    return {
        "part": "train_out_of_fold_at_fitted_thresholds",
        "base_lock": LOCK_SHA,
        "cuts": cuts,
        "columns": [
            "count",
            "scope_fraction",
            "mean_scope",
            "mean_request",
            "mean_ack",
            "call_request",
            "call_ack",
            "abstain",
        ],
        "all": buckets(rows),
        "matched": buckets(members),
        "pairs": {
            "n": len(pairs),
            "both_explicit": sum(actions[a] != ABSTAIN and actions[b] != ABSTAIN for a, b in pairs),
            "both_right": sum(actions[a] == REQUEST and actions[b] == ACK for a, b in pairs),
            "request_correct": sum(actions[a] == REQUEST for a, b in pairs),
            "ack_correct": sum(actions[b] == ACK for a, b in pairs),
        },
    }


if __name__ == "__main__":
    result = rounded(diagnose(load_records("train")))
    path = DIR / "maptask_open_oof.json"
    save(path, encode(result))
    print(path.name, checksum(path))
    print(result["pairs"])
    print(result["cuts"])
    print(result["matched"]["by_act"])
    print(result["all"]["by_words"])
