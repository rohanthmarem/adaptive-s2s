from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path("experiments/decode/live_asr/gamma/efficient")
RESULT = ROOT / "wer.json"


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Changed ASR receipt {path}")
    return data


def measure(rows, reference):
    counts = Counter()
    missing = []
    for row in rows:
        target = reference[row["id"]]
        if row["status"] != "ok" or row["text_digest"] != target["text_digest"]:
            missing.append(row["id"])
            continue
        counts.update(target["edits"])
        counts.update(words=target["counts"]["ref"], errors=target["counts"]["edits"])
    if counts["errors"] != sum(counts[k] for k in ("substitutions", "insertions", "deletions")):
        raise ValueError("Inconsistent development edit accounting")
    return {
        "clips": len(rows),
        "exact_text": len(rows) - len(missing),
        "unknown": missing,
        "matched_counts": dict(counts),
        "wer": counts["errors"] / counts["words"] if not missing and counts["words"] else None,
    }


def collect():
    protocol = json.loads((ROOT / "protocol.json").read_bytes())
    pilot = ROOT.parent / protocol["design"]["reference_blocks"]
    registration = json.loads(checked(pilot, protocol["references"]["cpu/implementation.json"]))
    targets = {r["id"]: r for b in registration["blocks"] for r in b}
    prior = ROOT.parent / "development.json"
    files = json.loads(checked(prior, registration["dependencies"][str(prior)]))["files"]
    reference = {}
    for i in (0, 1):
        path = prior.parent / "development" / f"{i}_gamma_text.jsonl"
        for line in checked(path, files[str(path)]).splitlines()[1:]:
            row = json.loads(line)
            if row["id"] in targets:
                target = targets[row["id"]]
                if any(row[k] != target[k] for k in ("kind", "text_digest", "output_digest")):
                    raise ValueError("Unmatched gamma development reference")
                reference[row["id"]] = row
    if reference.keys() != targets.keys():
        raise ValueError("Incomplete reference panel")
    result = (ROOT / "development.json").read_bytes()
    hashes = json.loads(result)["files"]
    systems = {}
    for arm in protocol["arms"]:
        rows = []
        for i, block in enumerate(registration["blocks"]):
            path = ROOT / "batches" / f"{i}_{arm}.json"
            batch = json.loads(checked(path, hashes[str(path)]))
            if [r["id"] for r in batch["rows"]] != [r["id"] for r in block] or batch["runtime"]["arm"] != arm:
                raise ValueError("Unexpected batch identity or order")
            rows.extend(batch["rows"])
        systems[arm] = {
            "all": measure(rows, reference),
            "main": measure([r for r in rows if r["kind"] != "brief"], reference),
            "brief": measure([r for r in rows if r["kind"] == "brief"], reference),
        }
    return {
        "source": "ordered_development_clips_with_exact_transcript_hash_match",
        "development": hashlib.sha256(result).hexdigest(),
        "reference": registration["dependencies"][str(prior)],
        "systems": systems,
    }


if __name__ == "__main__":
    report = collect()
    if not RESULT.exists():
        with RESULT.open("x") as f:
            json.dump(report, f, indent=2, sort_keys=True)
            f.write("\n")
    if json.loads(RESULT.read_bytes()) != report:
        raise ValueError("Changed WER results")
    for arm, groups in report["systems"].items():
        print(arm, [(key, group["exact_text"], group["wer"]) for key, group in groups.items()])
