import argparse
import os
import secrets
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from scripts import policy_reply_bound as review
from scripts import policy_reply_bound_metrics as metrics
from scripts import policy_reply_score as frozen
from scripts import policy_reply_small as previous
from scripts import policy_reply_small_export as ancestor
from scripts import policy_reply_small_metrics as prior_metrics
from scripts.policy_reply_mask import (
    PHASES,
    PLAN,
    AuditError,
    canonical,
    display,
    fingerprint,
    parse,
    require,
    sha,
    validate_panel,
)
from scripts.policy_reply_small import digest, encoded

RELEASE = review.RULES["release"]


@dataclass(frozen=True)
class Evidence:
    data: dict
    historical_outputs: dict
    past: dict
    origins: dict
    locks: dict


def donors(panel):
    groups = defaultdict(list)
    for i, j in panel["pairs"]:
        groups[i].append(j)
    n = len(panel["clips"])
    require(
        sorted([*groups, *(j for group in groups.values() for j in group)]) == list(range(n)),
        "Disconnected, missing or repeated donor index",
    )
    result = [None] * n
    for source, others in groups.items():
        cycle = sorted([source, *others], key=lambda i: sha(f"p24:{i}".encode()))
        for i, j in zip(cycle, cycle[1:] + cycle[:1], strict=True):
            a, b = panel["clips"][i], panel["clips"][j]
            require(
                i != j and (a["speaker"], a["script_id"]) == (b["speaker"], b["script_id"]),
                "Donor crosses speaker or context",
            )
            result[i] = j
    return result


def projection(raw, record, panel):
    require(sha(raw) == record["free_sha256"], "Free generation archive changed")
    validate_panel(panel, PLAN["cohort"]["test"])
    require(fingerprint(donors(panel)) == record["donors_sha256"], "Donor mapping mismatch")
    value = parse(raw.decode("utf-8"))
    require(
        set(value) == {"schema", "arms"} and value["schema"] == review.SCHEMA
        and set(value["arms"]) == set(review.ARMS),
        "Wrong arm set or schema",
    )
    for output in value["arms"].values():
        require(
            set(output) == {"texts", "limited"}
            and all(isinstance(v, list) and len(v) == len(panel["clips"]) for v in output.values())
            and all(isinstance(t, str) for t in output["texts"])
            and all(type(flag) is bool for flag in output["limited"]),
            "Unexpected generation or cap flags",
        )
    contexts = {}
    text = value["arms"]["text"]
    for row, reply, limit in zip(panel["clips"], text["texts"], text["limited"], strict=True):
        require(
            contexts.setdefault(row["script_id"], (reply, limit)) == (reply, limit),
            "Text-only control varies within script",
        )
    return value["arms"]


def recount(record, data, grades, origins, baseline):
    panel, training = data["test"], data["train"]
    validate_panel(panel, PLAN["cohort"]["test"])
    require(
        set(data["replies"]) == set(prior_metrics.ARMS)
        and len(training) == PLAN["cohort"]["train"]["replies"]
        and training == sorted(set(training)) and all(frozen.words(t) for t in training),
        "Changed P18 panel, arm set or training vocabulary",
    )
    _, _, exposure = prior_metrics.coverage(panel, data["replies"], origins)
    require(all(record[k] == v for k, v in exposure.items()), "Changed P18 grade provenance")
    train = {frozen.words(t) for t in training}
    spans = {span for words in train for span in frozen.runs(words)}
    units = prior_metrics.strata(panel)
    for name, output in data["replies"].items():
        groups, _, totals, independent = prior_metrics.arm_rows(
            panel, output, grades, training, train, spans,
            baseline if name == prior_metrics.BASE else None,
        )
        totals["strata"] = prior_metrics.stratified(groups, units)
        require(
            totals == record["arms"][name] and independent == record["independent_recount"][name],
            "P18 semantic recount drift",
        )


def prior():
    raw = review.original.committed(previous.DIRECTORY / "score.json")
    record = parse(raw)
    receipt_sha = record["binding"]["receipt"]
    packet = previous.receipt(receipt_sha)
    binding, fresh, anonymous = previous.joined(receipt_sha, packet, "verify")
    require(
        binding == record["binding"]
        and previous.commitment(record["reveal"]) == packet["commitment"],
        "P18 grade or reveal binding changed",
    )
    reveal = previous.verified_file("reveal", record["reveal"])
    data, earlier, origins, baseline, locks = ancestor.replay(reveal)
    novel, carried = previous.prior.partition(data, earlier)
    rebuilt = previous.packets(reveal, novel, carried, packet["sources"])
    require(
        set(novel) == fresh.keys() and not earlier.keys() & fresh.keys()
        and rebuilt["receipt"] == packet and rebuilt["carried"] == anonymous
        and record["upstream"] == fingerprint(locks) and earlier.keys() == origins.keys(),
        "Changed P18 history or masked identity",
    )
    recount(record, data, carried | fresh, {k: origins[k] for k in carried}, baseline)
    return data, earlier | fresh, origins | dict.fromkeys(fresh, "small"), sha(raw)


def load(predictions_sha):
    require(digest(predictions_sha), "Missing prediction digest")
    raw = review.original.committed(Path(RELEASE["predictions"]))
    require(sha(raw) == predictions_sha, "Wrong prediction receipt")
    record = parse(raw)
    data, past, origins, prior_sha = prior()
    replies = projection(Path(RELEASE["input"]).read_bytes(), record, data["test"])
    locks = {
        "prior": prior_sha,
        "predictions": predictions_sha,
        **{k: record[k] for k in RELEASE["digests"]},
    }
    return Evidence(data | {"replies": replies}, data["replies"], past, origins, locks)


def packets(evidence, nonce, pins):
    require(digest(nonce), "Missing mask entropy")
    novel, carried = previous.prior.partition(evidence.data, evidence.past)
    salt = fingerprint([review.SCHEMA, "masks", nonce])
    masked = {phase: list(display(previous.mask(novel, phase, salt))) for phase in PHASES}
    masked["carried"] = sorted(previous.anonymous(k, v) for k, v in carried.items())
    reveal = {
        "schema": review.SCHEMA,
        "nonce": nonce,
        "locks": evidence.locks,
        "assignment": fingerprint(evidence.data["replies"]),
    }
    receipt = {
        "schema": review.SCHEMA,
        "sources": pins,
        "commitment": review.commitment(sha(encoded(reveal))),
        "novel": len(novel),
        "files": {k: sha(encoded(v)) for k, v in masked.items()},
    }
    return {**masked, "receipt": receipt, "reveal": reveal}


def publish(pool):
    require(set(pool) == set(RELEASE["files"]), "Unexpected projection")
    review.ROOT.mkdir(mode=0o700, exist_ok=False)
    digests = {}
    for name in RELEASE["files"]:
        path = review.ROOT / f"{name}.json"
        raw = encoded(pool[name])
        with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as stream:
            stream.write(raw)
        require(path.read_bytes() == raw, "Private export changed")
        digests[name] = sha(raw)
    return {
        "receipt_sha256": digests["receipt"],
        "withhold_reveal_sha256": digests["reveal"],
        "novel": pool["receipt"]["novel"],
        "displays_per_phase": len(pool["content"]),
    }


def released(receipt_sha, reveal_sha, mode):
    packet, binding, fresh, anonymous = review.joined(receipt_sha, mode)
    require(review.commitment(reveal_sha) == packet["commitment"], "Reveal not released")
    reveal = review.read("reveal", reveal_sha)
    evidence = load(reveal["locks"]["predictions"])
    expected = packets(evidence, reveal["nonce"], packet["sources"])
    require(
        expected["receipt"] == packet and expected["reveal"] == reveal
        and expected["carried"] == anonymous,
        "Changed mapping or carryover",
    )
    return {
        "binding": binding,
        "reveal": reveal_sha,
        "locks": evidence.locks,
        **metrics.score(evidence, fresh),
    }


def main():
    parser = argparse.ArgumentParser()
    release = parser.add_mutually_exclusive_group(required=True)
    release.add_argument("--predictions-sha")
    release.add_argument("--receipt-sha")
    actions = parser.add_subparsers(dest="action")
    for action in ("score", "verify"):
        actions.add_parser(action).add_argument("--reveal-sha", required=True)
    args = parser.parse_args()
    if args.predictions_sha is not None:
        require(not args.action and not review.ROOT.exists(), "Invalid or existing export")
        pins = review.sources()
        print(canonical(publish(packets(load(args.predictions_sha), secrets.token_hex(32), pins))))
        return
    require(args.action, "Score or verify required")
    result = released(args.receipt_sha, args.reveal_sha, args.action)
    if args.action == "score":
        review.save("score", result)
    else:
        raw = review.original.committed(review.DIRECTORY / "score.json")
        require(encoded(result) == raw, "Changed semantic score")
        print(canonical({"verified": sha(raw)}))


if __name__ == "__main__":
    try:
        main()
    except AuditError as error:
        sys.exit(str(error))
    except (OSError, ValueError, IndexError, KeyError, TypeError, subprocess.CalledProcessError):
        sys.exit("Missing committed input, changed archive, invalid release or existing output")
