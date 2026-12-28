import argparse
import math
import sys
from statistics import median

from scripts import policy_retention as old
from scripts import policy_retention_review as previous
from scripts.policy_focus import (
    ARMS, BALLOT, CALLS, FIT, GRADING, GUARD, OLD_COUNT, RECEIPT, RESULT, STUDY, registration,
)
from scripts.policy_focus_capture import fitted, journal, seal
from scripts.policy_focus_metrics import (
    CONTROLS, fresh_targets, gates, historical_targets, panel, read_vote,
)
from scripts.policy_ground_capture import records
from scripts.policy_ground_inputs import canonical, committed, digest, parse, require, sha, write_once
from scripts.policy_ground_review import Answer


def prior():
    receipt = committed(old.RECEIPT)
    raw = committed(old.CALLS)
    manifest = previous.seal(old.registration(), raw, committed(old.RESOURCES))
    require(parse(receipt) == manifest, "Prior capture drift")
    header = manifest["header"]
    rows = records(raw, header)
    cases = old.inputs()
    arms = previous.outputs(cases, rows, header["runtime"]["stops"])
    page = previous.blind(cases, arms, sha(receipt))
    grades = parse(committed(old.BALLOT))
    require(grades == previous.ballot(page, sha(receipt), grades["codes"]), "Prior votes changed")
    votes = {key: grades["codes"][code] for code, key in page.items()}
    return arms, votes, previous.timing(cases, rows, header["runtime"]["prompt_lengths"])


def outputs(ledger, archived):
    n = len(ledger.cases)
    replies = {name: [None] * n for name in ARMS + CONTROLS}
    for arm in old.ARMS:
        for i in range(OLD_COUNT):
            replies[arm][i] = archived[arm][i]
    for i, turns in enumerate(ledger.cases):
        replies["copy_user"][i] = Answer(turns[-1], "complete")
        replies["copy_assistant"][i] = Answer(turns[-2], "complete")
        replies["ask"][i] = Answer("Could you clarify that?", "complete")
    for k, (i, name) in enumerate(ledger.jobs):
        answer = ledger.answer(k)
        require(replies[name][i] is None, "Unexpected control overlap")
        replies[name][i] = Answer(
            answer["text"] if answer else "", previous.technical(answer, ledger.header["runtime"]["stops"]),
        )
    require(all(all(table) for table in replies.values()), "Missing arm")
    return replies


def mask(cases, replies, prior_votes, seed):
    unseen = {
        (tuple(cases[i]), reply.text) for table in replies.values() for i, reply in enumerate(table)
        if reply.status in ("complete", "limited")
    } - set(prior_votes)
    ordered = sorted(unseen, key=lambda item: digest(["focus-blind-1", seed, item]))
    return {f"F{i:04d}": entry for i, entry in enumerate(ordered, 1)}


def ballot(page, seed, codes):
    require(page.keys() == codes.keys(), "Incomplete masked review")
    for code in codes.values():
        read_vote(code)
    return {"capture": seed, "masked": digest(page), "codes": codes}


def distribution(values):
    if not values:
        return {"n": 0}
    v = sorted(values)
    return {"n": len(v), "median": median(v), "p95": v[math.ceil(0.95 * len(v)) - 1]}


def timing(ledger, prior_times):
    report = {"archived_retention": prior_times}
    for name, subset in (("fresh", range(OLD_COUNT, len(ledger.cases))), ("retention", range(OLD_COUNT))):
        metrics = {}
        for arm in ARMS:
            indices = [j for j, (i, a) in enumerate(ledger.jobs) if i in subset and a == arm]
            if not indices:
                continue
            runs = []
            for k in indices:
                entry = ledger.rows[k]
                if entry is None:
                    continue
                decoded = ledger.answer(k)
                prep = entry["tokenize"] + entry["readout"] + entry["prefix"]
                runs.append({
                    "input_tokens": entry["inputs"], "output_tokens": len(decoded["tokens"]),
                    "tokenize_s": entry["tokenize"], "prefix_s": entry["prefix"],
                    "readout_s": entry["readout"], "first_s": prep + decoded["first"],
                    "full_s": prep + decoded["elapsed"], "decode_s": decoded["elapsed"],
                    "alias": "alias" in entry,
                })
            metrics[arm] = {
                "logical": len(indices), "delivered": len(runs),
                "aliases": sum(r["alias"] for r in runs),
                **({key: distribution([r[key] for r in runs]) for key in runs[0] if key != "alias"}
                   if runs else {}),
            }
        report[name] = metrics
    return report


def compare(ledger, replies, votes):
    pins = parse(committed(STUDY))["pins"]
    new_keys = fresh_targets(ledger.cases[OLD_COUNT:], parse(committed(GRADING, pins[str(GRADING)])))
    old_keys = historical_targets(previous.targets(ledger.cases[:OLD_COUNT], previous.references()))
    decisions = [{} for _ in ledger.cases]
    for j, (case, name) in enumerate(ledger.jobs):
        if name == "focus" and ledger.rows[j] is not None:
            decisions[case] = ledger.rows[j]["prediction"]["labels"]

    def subset(region, gold, core):
        return panel(
            ledger.cases[region], gold, {name: items[region] for name, items in replies.items()},
            votes, decisions[region], core,
        )

    retired = subset(slice(0, OLD_COUNT), old_keys, 32)
    fresh = subset(slice(OLD_COUNT, None), new_keys, len(new_keys))
    original = parse(committed(old.RESULT))
    for name in (*old.ARMS, "copy_user", "copy_assistant"):
        sealed = original["arms"][name]
        current = retired["arms"][name]
        for was, now in ((sealed["core"], current["core"]), (sealed["overrides"], current["groups"]["switch"])):
            require(all(was[k] == now[k] for k in ("usable", "unsupported", "role_error", "stale")),
                    "Archived review mismatch")
        require(sealed["pair_ids"] == current["pair_ids"], "Archived pair signs changed")
    checks = gates(fresh, retired)
    return {"retention": retired, "fresh": fresh, "gate": checks, "eligible": all(checks.values())}


def review():
    locked = committed(RECEIPT)
    raw = committed(CALLS)
    resources = committed(GUARD)
    ledger = journal(fitted(registration()), raw)
    require(parse(locked) == seal(ledger, raw, resources), "Unsealed predictions")
    archived, votes, times = prior()
    replies = outputs(ledger, archived)
    seed = sha(locked)
    page = mask(ledger.cases, replies, votes, seed)
    return ledger, replies, votes, times, seed, page


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("view", "seal", "score", "verify"))
    args = parser.parse_args()
    ledger, replies, votes, prior_times, seed, page = review()
    if args.action == "view":
        print(canonical({"count": len(page), "masked": digest(page)}))
        for ident, (turns, reply) in page.items():
            print(canonical({"id": ident, "turns": turns, "reply": reply}))
        return
    if args.action == "seal":
        write_once(BALLOT, ballot(page, seed, previous.read_codes(sys.stdin.read())))
        return
    stored = committed(BALLOT)
    grades = parse(stored)
    require(grades == ballot(page, seed, grades["codes"]), "Modified review")
    votes.update({item: grades["codes"][k] for k, item in page.items()})
    fit = parse(committed(FIT))
    resources = [parse(r) for r in committed(GUARD).splitlines()]
    result = {
        "capture": seed, "grades": sha(stored), "unique_new": len(page),
        "timings": timing(ledger, prior_times),
        "seconds": {
            "fit_prefill": fit["prefill_seconds"], "fit_heads": fit["fit_seconds"],
            "fit_worker": resources[0]["ended"] - resources[0]["started"],
            "capture_workers": sum(r["ended"] - r["started"] for r in resources[1:]),
        },
        **compare(ledger, replies, votes),
    }
    if args.action == "verify":
        locked = committed(RESULT)
        require(parse(locked) == result, "Changed score")
        print(canonical({"verified": sha(locked), "eligible": result["eligible"]}))
    else:
        write_once(RESULT, result)
        print(canonical(result["gate"]))


if __name__ == "__main__":
    main()
