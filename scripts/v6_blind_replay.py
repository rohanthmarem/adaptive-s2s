import argparse
import hashlib
import json
import math
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from reasoning_challenge import (
    Case,
    baseline_delta,
    by_domain,
    digest,
    model_inputs,
    verdict,
)

DIRECTORY = Path("experiments/encoder_v6/blind")
PANELS = ("comparisons", "second", "third", "fourth")


def pairs(panel, rows):
    scored = [(domain, text, expected) for domain, text, expected in rows if expected in {"yes", "no"}]
    if not scored or len(scored) % 2:
        raise ValueError("Incomplete pair set")
    cases = []
    for i in range(0, len(scored), 2):
        a, b = scored[i:i+2]
        if a[0] != b[0] or a[1] == b[1] or a[2] == b[2]:
            raise ValueError("Invalid contrast pair")
        group = f"{panel}-{i//2:02d}"
        for j, (domain, text, expected) in enumerate((a, b)):
            cases.append(Case(f"{group}-{j}", domain, group, "contrast", text, expected))
    return cases


def frozen(cases, path, sha):
    record = json.loads(path.read_text())
    items = [x for x in record["responses"] if x["expected"] in {"yes", "no"}]
    if (record["sha"] != sha or [(x["family"], x["text"], x["expected"]) for x in items]
            != [(c.domain, c.text, c.expected) for c in cases]):
        raise ValueError("Mismatch between prompt panel and frozen decisions")
    return {c.key: x["verdict"] if x["verdict"] != "abstain" else "fallback"
            for c, x in zip(cases, items, strict=True)}


def outputs(cases, rows):
    hashes = {p.example_id: hashlib.sha256(p.render_inkling()[0].encode()).hexdigest() for p in model_inputs(cases)}
    observed = {}
    for item in rows:
        key = item["id"]
        if (key not in hashes or key in observed or item["prompt_sha256"] != hashes[key]
                or item["suite"] != "control" or not item["text"].strip()
                or item["text"] != "".join(item["pieces"])
                or not all(math.isfinite(item[k]) and item[k] >= 0 for k in ("prime_s", "first_phrase_s"))):
            raise ValueError(f"Invalid decoder record {key}")
        observed[key] = verdict(item["text"])
    if set(hashes) != set(observed):
        raise ValueError("Incomplete decoder records")
    return observed


def panels():
    groups = {}
    for i, name in enumerate(PANELS, 1):
        source = DIRECTORY / f"{name}.json"
        snapshot = DIRECTORY / f"frozen_{i:02d}.json"
        rows = json.loads(source.read_text())
        cases = pairs(name, rows)
        decisions = frozen(cases, snapshot, digest(source))
        groups[name] = (cases, decisions, {"source": digest(source), "snapshot": digest(snapshot),
                                         "revision": json.loads(snapshot.read_text())["revision"],
                                         "excluded": len(rows) - len(cases)})
    return groups


def segments(directories):
    rows, provenance = [], []
    reference = None
    for directory in directories:
        path = directory / "rows.jsonl"
        config = directory / "settings.json"
        settings = json.loads(config.read_text())
        settings.pop("controls", None)
        if reference is not None and settings != reference:
            raise ValueError("Mismatched decoder settings across segments")
        reference = settings
        part = [json.loads(line) for line in path.read_text().splitlines()]
        if not part:
            raise ValueError("Empty segment")
        rows.extend(part)
        provenance.append({"input": digest(path), "settings": digest(config), "n": len(part)})
    return rows, provenance


def remaining(cases, directories):
    rows, _ = segments(directories)
    received = {row["id"] for row in rows}
    outputs([c for c in cases if c.key in received], rows)
    return [c for c in cases if c.key not in received]


def measure(groups, cases, directories):
    rows, provenance = segments(directories)
    observed = outputs(cases, rows)
    result = {"segments": provenance, "panels": {}}
    for name, (questions, decisions, source) in groups.items():
        replies = {c.key: observed[c.key] for c in questions}
        result["panels"][name] = {
            **source,
            "direct": by_domain(questions, decisions),
            "decoder": by_domain(questions, replies),
            "combined": baseline_delta(questions, replies, decisions),
        }
    result["original_only"] = {"counts": Counter(observed.values()), "per_question": observed}
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--export", type=Path)
    cli.add_argument("--run", type=Path, nargs="+")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    data = panels()
    questions = [c for cases, _, _ in data.values() for c in cases]
    if len({c.text for c in questions}) != len(questions):
        raise ValueError("Repeated question across panels")
    if args.export:
        if args.run:
            questions = remaining(questions, args.run)
        payload = [asdict(x) for x in model_inputs(questions)]
        args.export.write_text(json.dumps(payload, indent=2) + "\n")
        print(len(payload), digest(args.export))
    elif args.run:
        if args.out is None:
            cli.error("--run requires --out")
        report = measure(data, questions, args.run)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        for name, row in report["panels"].items():
            print(name, row["decoder"]["all"]["correct"], row["combined"]["routed"]["all"]["correct"],
                  row["decoder"]["all"]["n"])
