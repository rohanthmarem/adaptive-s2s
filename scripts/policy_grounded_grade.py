import argparse
import json
import sys
from collections import Counter

from scripts import policy_grounded as study
from scripts import policy_grounded_mask as mask
from scripts import policy_reply_mask as original
from scripts.policy_grounded_author import DELIVERIES, digest, encoded, require, stamp


def grade_rows(rows, phase, codes):
    require(phase in mask.PHASES and codes.keys() == rows.keys(), "Missing or surplus grade")
    require(all(isinstance(code, str) for code in codes.values()), "Expected grade strings")
    if phase == "content":
        require(
            all(len(code) == 3 and code[2] in "YN?" for code in codes.values()),
            "Content needs a move, factual flag and naturalness Y/N/?",
        )
        original.validate_codes(rows, phase, {i: code[:2] for i, code in codes.items()})
        fields = ("move", "fact", "natural")
    else:
        original.validate_codes(rows, phase, codes)
        fields = DELIVERIES
    first = {}
    agreement = Counter()
    for ident, key in rows.items():
        code = codes[ident]
        if key in first:
            agreement["repeats"] += 1
            agreement["exact"] += code == first[key]
            for field, a, b in zip(fields, first[key], code, strict=True):
                agreement[field] += a == b
        else:
            first[key] = code
    return first, dict(agreement)


def ballot(binding, rows, phase, codes):
    first, agreement = grade_rows(rows, phase, codes)
    return {
        "binding": dict(binding), "phase": phase, "order": stamp(list(rows)), "codes": codes,
        "agreement": agreement, "distinct": len(first), "shown": len(rows),
    }


def inventory(binding, grades, agreement):
    values = list(grades.values())
    counts = {
        field: dict(Counter(content[i] for content, _ in values))
        for i, field in enumerate(("move", "fact", "natural"))
    }
    counts["hypothetical"] = {
        label: dict(Counter(fits[i] for _, fits in values))
        for i, label in enumerate(DELIVERIES)
    }
    return {
        "binding": dict(binding), "distinct": len(grades), "agreement": agreement,
        "counts": counts, "question_flagged": sum(c[0] == "Q" and c[1] in "CFB" for c, _ in values),
        "question_safe": sum(c.startswith("Q0") for c, _ in values),
    }


def joined(released, stage):
    require(stage in (*mask.PHASES, "inventory", "release", "score", "verify"), "Unexpected phase")
    item = mask.receipt(released)
    binding = {"receipt": released, "schema": mask.SCHEMA}
    ballots, agreement = {}, {}
    for name in mask.PHASES:
        packet = mask.verified(name, item["files"][name])
        rows = mask.rows_for(packet, name, item["distinct"])
        if ballots:
            require(set(rows.values()) == ballots["content"].keys(), "Phase pool changed")
        if stage == name:
            return item, binding, rows
        previous, sha = study.locked(name)
        codes = previous["codes"]
        expected = ballot(binding, rows, name, codes)
        require(encoded(previous) == encoded(expected), "Changed ballot or stage binding")
        ballots[name], agreement[name] = grade_rows(rows, name, codes)
        binding[name] = sha
    grades = {key: (content, ballots["affect"][key]) for key, content in ballots["content"].items()}
    report = inventory(binding, grades, agreement)
    if stage == "inventory":
        return item, binding, report
    previous, sha = study.locked("inventory")
    require(encoded(previous) == encoded(report), "Masked inventory changed")
    binding["inventory"] = sha
    return item, binding, grades


def score(item, binding, grades, reveal_sha):
    from scripts import policy_grounded_metrics as metrics

    panel, replies, request = mask.replay(item, reveal_sha)
    require(set(grades) == mask.distinct(panel, replies), "Graded pool mismatch")
    return {
        "binding": {**binding, "reveal": reveal_sha, **request},
        **metrics.score(panel, replies, grades),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--receipt-sha", required=True)
    commands = parser.add_subparsers(dest="action", required=True)
    view = commands.add_parser("view")
    view.add_argument("phase", choices=mask.PHASES)
    view.add_argument("--start", type=int, default=1)
    view.add_argument("--count", type=int, default=40)
    commands.add_parser("seal").add_argument("phase", choices=mask.PHASES)
    commands.add_parser("inventory")
    commands.add_parser("release")
    for name in ("score", "verify"):
        commands.add_parser(name).add_argument("--reveal-sha", required=True)
    args = parser.parse_args()
    stage = getattr(args, "phase", args.action)
    item, binding, data = joined(args.receipt_sha, stage)
    if args.action == "view":
        require(1 <= args.start <= max(1, len(data)) and 1 <= args.count <= 100, "Invalid window")
        rows = list(original.display(data))
        for row in rows[args.start - 1 : args.start - 1 + args.count]:
            print(original.canonical(row))
        return
    if args.action == "seal":
        codes = original.read_codes(sys.stdin.read())
        report = ballot(binding, data, stage, codes)
        result = {stage: study.receipt(stage, report), "shown": len(data), "agreement": report["agreement"]}
    elif stage == "inventory":
        result = {"inventory": study.receipt(stage, data), "distinct": data["distinct"]}
    elif stage == "release":
        reveal = digest((mask.MASKED / "reveal.json").read_bytes())
        mask.replay(item, reveal)
        result = {"reveal": reveal}
    else:
        result = score(item, binding, data, args.reveal_sha)
        if stage == "verify":
            previous, sha = study.locked("score")
            require(encoded(previous) == encoded(result), "Score replay failed")
        else:
            sha = study.receipt("score", result)
        result = {"score": sha, "evidence": result["evidence"]}
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
