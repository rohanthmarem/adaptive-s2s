import argparse
import json
import os
import re
from pathlib import Path

from scripts import policy_action_pairs as labels
from scripts import v6_action_mask as mask
from scripts import v6_action_report as scoring
from scripts import v6_prosem as ps
from scripts.v6_cache import digest

STUDY = "6da6bfb07b92ae4f07c9513fc059b9c78fc25c1d7785eac3dc67d05eafe65436"
EXPORT = "e0e7dc879b58b8983ab329d4c5550c710166536c19708ff89690c55bb9da9263"
AUDIT = Path("experiments/policy/action_mask")


def assemble(mapping, outputs, refs, arms):
    if (
        set(mapping) != set(outputs)
        or sorted(mapping.values()) != sorted(mask.NAMES)
        or set(arms) != set(mask.NAMES)
        or len(refs) != mask.COUNT
        or not all(re.fullmatch("[0-9a-f]{24}", x) for x in mapping)
    ):
        raise ValueError("Mismatched action review")
    descriptions, strict = {}, {}
    for label, arm in mapping.items():
        model, history = arm.split(".")
        descriptions[label] = {"adapter": model, "history": history}
        if outputs[label].keys() != refs.keys():
            raise ValueError("Missing or duplicate cases")
        rows = []
        for name, item in outputs[label].items():
            ref = refs[name]
            scored = labels.score(ref, item["text"], truncated=item["truncated"])
            rows.append(
                scored
                | {
                    "pair": ref["pair"],
                    "family": ref["family"],
                    "same_final": False,
                    "id": name,
                    "text": item["text"],
                }
            )
        counts = scoring.totals(rows)
        if any(arms[arm][k] != counts[k] for k in ("correct", "both", "same_reply")):
            raise ValueError("Original strict score not reproduced")
        strict[label] = {r["id"]: r["correct"] for r in rows}
    codes = {v: k for k, v in mapping.items()}
    base = mask.original.RULE["primary"][0]
    contrasts = [[codes[f"{m}.full"], codes[f"{m}.last"]] for m in mask.original.PLAN["generation"]]
    contrasts.extend(
        [codes[base], codes[m]] for m in mask.NAMES if m != base and m.endswith(".full")
    )
    return {
        "schema": "policy_action_mask_key_v1",
        "study": STUDY,
        "export": EXPORT,
        "mapping": descriptions,
        "strict": strict,
        "comparisons": contrasts,
    }


def store_once(path, b):
    if not path.exists():
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
            f.write(b)
    if path.is_symlink() or path.read_bytes() != b:
        raise ValueError("Sidecar collision")
    return path


def prepare():
    if mask.export(STUDY) != EXPORT:
        raise ValueError("Action mask mismatch")
    root = mask.original.data.ROOT
    original = ps.checked(mask.original.RESULT, STUDY)
    panel = ps.checked(root / "semantic.json", EXPORT)
    refs = mask.original.data.records(mask.original.data.DATA / "stress.references.jsonl")
    key = assemble(mask.allocation(STUDY, root), panel["output"], refs, original["arms"])
    return store_once(
        root / "private" / "semantic_key.json",
        (json.dumps(key, sort_keys=True, indent=2) + "\n").encode(),
    )


def publish(expected):
    source = prepare()
    if digest(source) != expected:
        raise ValueError("Wrong release digest")
    locks = [
        ps.committed(AUDIT / name)
        for name in ("content.json", "fulfillment.json", "inventory.json")
    ]
    if len(set(locks)) != 3:
        raise ValueError("Distinct ballot locks required")
    return digest(store_once(source.parent.parent / source.name, source.read_bytes()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--publish")
    args = cli.parse_args()
    print(publish(args.publish) if args.publish is not None else digest(prepare()))
