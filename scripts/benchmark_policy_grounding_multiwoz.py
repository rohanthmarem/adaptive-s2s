from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import replace

from benchmark_policy_grounding import DEST, RELEASE, digest, save, unpunctuated
from benchmark_policy_grounding_sgd import ARMS, manifest, observe, panel
from policy_grounding_multiwoz import DATA, collect
from policy_grounding_sgd import normalize


def stripped(item):
    return replace(
        item,
        text=unpunctuated(item.text),
        history=tuple(replace(t, text=unpunctuated(t.text)) for t in item.history),
        supplied=unpunctuated(item.supplied),
    )


def evaluate(records, seen, *, strip=False):
    questions = [r for r in records["request"] if r.temporal]
    controls = [r for r in records["request"] if not r.temporal]
    forms = {normalize(r.text) for r in questions}

    def measure(rows):
        return [observe(stripped(r) if strip else r, seen) for r in rows]

    primary = measure(questions)
    supplied = measure(controls)
    probes = measure(records["probe"])
    overlapping = {r["key"] for r in probes}.intersection(r["key"] for r in primary)
    outcomes = {r["slot"]: Counter() for r in probes}
    for row in probes:
        if row["supplied"]["grounded"]:
            outcomes[row["slot"]]["false_abstention"] += 1
        elif row["absent"]["grounded"]:
            outcomes[row["slot"]]["both_correct"] += 1
        else:
            outcomes[row["slot"]]["missed"] += 1
    result = {
        "primary": panel(primary, "grounded"),
        "primary_wordings": len(forms),
        "primary_overlap_wordings": len(forms & seen),
        "primary_overlap_requests": sum(r["seen"] for r in primary),
        "new_wording": panel([r for r in primary if not r["seen"]], "grounded")
        if seen and not strip
        else None,
        "other_supplied": {
            "n": len(supplied),
            "false_abstentions": {arm: sum(r["supplied"][arm] for r in supplied) for arm in ARMS},
        },
        "probe": panel(probes, "grounded"),
        "shared_history_pairs": len(overlapping),
        "probe_slot_outcomes": outcomes,
    }
    return result, {"primary": primary, "other_supplied": supplied, "probe": probes}


def run(stage, fetch):
    inputs = manifest()
    if stage == "test" and inputs != json.loads(RELEASE.read_text()):
        raise ValueError("Changed candidate or test construction after freeze")
    records, dev_ids = collect("dev", fetch)
    ids, seen = dev_ids, set()
    if stage == "test":
        seen = {normalize(r.text) for r in records["request"]}
        records, ids = collect("test", fetch)
        if ids & dev_ids:
            raise ValueError("Dialogue in both splits")
    result, decisions = evaluate(records, seen)
    save(DATA / f"{stage}_decisions.json", decisions)
    result["dialogues"] = len(ids)
    stress, decisions = evaluate(records, seen, strip=True)
    save(DATA / f"{stage}_unpunctuated_decisions.json", decisions)
    result["supplementary_unpunctuated"] = {
        "primary": stress["primary"].get("arms", {}),
        "probe": stress["probe"].get("arms", {}),
        "other_supplied": stress["other_supplied"],
    }
    if stage == "test":
        result["freeze_sha256"] = digest(RELEASE)
        save(DEST / "grounding_multiwoz.json", result)
    else:
        save(DATA / "dev_results.json", result | {"inputs": inputs})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("dev", "test"))
    parser.add_argument("--fetch", action="store_true", help="Fetch missing public release files")
    args = parser.parse_args()
    print(json.dumps(run(args.stage, args.fetch), indent=2))
