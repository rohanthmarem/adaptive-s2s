import argparse
from collections import Counter, defaultdict
from pathlib import Path

from scripts import policy_confidence_ledger as ledger
from scripts import policy_confidence_metrics as metrics
from scripts import policy_confidence_panel as panel
from scripts.policy_confidence_signal import ARMS

SCORES = panel.ROOT / "held.json"
MASK = panel.LOCAL / "manual.json"
BLIND = panel.ROOT / "manual_receipt.json"
GRADES = panel.ROOT / "manual_codes.json"
MANUAL = panel.ROOT / "manual_counts.json"


def subset(split):
    return [r for r in panel.manifest() if r["split"] == split]


def items_for(clips, predictions, arm, abstention):
    return [
        metrics.proposal(predictions[arm, r["key"]], abstention)
        for r in clips
    ]


def proposals(split, clips):
    predictions = ledger.predictions(split)
    refusal = panel.read(panel.DESIGN)["inputs"]["abstention"]
    return {name: items_for(clips, predictions, name, refusal) for name in ARMS}


def reference_batches(table, wanted, show_prompt):
    columns = ["reference", "prompt"] if show_prompt else ["reference"]
    found = {}
    i = 0
    for block in table.iter_batches(batch_size=1, columns=columns, use_threads=False):
        if block.num_rows != 1:
            raise ValueError("Expected singleton metadata batches")
        if i in wanted:
            record = block.to_pylist()[0]
            if not isinstance(record["reference"], str) or not record["reference"].strip():
                raise ValueError("Invalid official reference")
            if show_prompt and panel.digest(record["prompt"]) != wanted[i]:
                raise ValueError("Misaligned public prompt")
            found[i] = record
        i += 1
    if found.keys() != wanted.keys():
        raise ValueError("Missing public references")
    return found


def labels(split, clips, *, show_prompt=False):
    if split not in panel.SPLITS or (split != "test" and show_prompt):
        raise ValueError("Unexpected reference stage")
    if clips != subset(split):
        raise ValueError("Unexpected reference cohort")
    if split == "test":
        verify_decisions()
    else:
        ledger.predictions("dev")
    if show_prompt:
        verify_scores()
    path = panel.parquet_path("usa")
    panel.checked(path, panel.read(panel.EXPOSURES)["voicebench_usa"])
    import pyarrow.parquet as pq

    wanted = {r["row"]: r["question"] for r in clips}
    with pq.ParquetFile(path, pre_buffer=False) as table:
        rows = reference_batches(table, wanted, show_prompt)
    return {r["key"]: rows[r["row"]] for r in clips}


def official(split, clips):
    return {k: r["reference"] for k, r in labels(split, clips).items()}


def dev_rule():
    clips = subset("dev")
    items = proposals("dev", clips)["factual"]
    return metrics.calibrate(metrics.evaluate(items, official("dev", clips)))


def development():
    if ledger.stream_path("test").exists() or ledger.checkpoint_path("test").exists():
        raise ValueError("Calibration closed")
    data = {
        "dev": panel.fingerprint(ledger.RECEIPTS["dev"]),
        "panel": panel.fingerprint(panel.PANEL),
        "rule": dev_rule(),
    }
    panel.freeze(ledger.CALIBRATION, data)
    return calibration()


def calibration():
    data = panel.read(ledger.CALIBRATION)
    panel.checked(ledger.RECEIPTS["dev"], data["dev"])
    panel.checked(panel.PANEL, data["panel"])
    ledger.predictions("dev")
    rule = data["rule"]
    if set(rule["thresholds"]) != set(metrics.GATES) or rule["n"] != len(subset("dev")):
        raise ValueError("Unexpected calibration rule")
    return rule


def held_choices():
    rule = calibration()
    clips = subset("test")
    items = proposals("test", clips)["factual"]
    return {
        "calibration": panel.fingerprint(ledger.CALIBRATION),
        "test": panel.fingerprint(ledger.RECEIPTS["test"]),
        "accept": {
            name: metrics.decisions(items, name, rule["thresholds"][name])
            for name in metrics.GATES
        },
    }


def verify_decisions():
    saved = panel.read(ledger.DECISIONS)
    if saved != held_choices():
        raise ValueError("Changed pre-label decision")
    return saved["accept"]


def evaluate():
    accepted = verify_decisions()["first"]
    if dev_rule() != calibration():
        raise ValueError("Changed development cutoff")
    design = panel.read(panel.DESIGN)
    clips = subset("test")
    data = proposals("test", clips)
    truth = official("test", clips)
    primary = {r["key"] for r in clips if r["primary"]}
    matched = {r["question"] for r in clips if not r["primary"]}
    paired = {r["key"]: r["question"] for r in clips if r["question"] in matched}
    scored = {name: metrics.evaluate(items, truth) for name, items in data.items()}
    comparison = metrics.primary(
        [r for r in scored["literal"] if r.item.key in primary],
        [r for r in scored["factual"] if r.item.key in primary],
        calibration(),
        design["primary"],
    )
    cross = metrics.matched(
        [r for r in scored["factual"] if r.item.key in paired],
        {k: accepted[k] for k in paired},
        paired,
        design["selection"],
        design["primary"],
    )
    return {
        "decisions": panel.fingerprint(ledger.DECISIONS),
        "outcomes": comparison,
        "cross_region": cross,
        "failure_types": {
            arm: dict(Counter(
                p["status"] for (name, _), p in ledger.predictions("test").items() if name == arm
            ))
            for arm in ARMS
        },
    }


def verify_scores():
    scores = panel.read(SCORES)
    panel.checked(ledger.DECISIONS, scores["decisions"])
    return scores


def blind_id(question, answer):
    return panel.digest(panel.packed([question, answer]))


def blinded():
    clips = subset("test")
    data = proposals("test", clips)
    source = labels("test", clips, show_prompt=True)
    view = {}
    for proposals_arm in data.values():
        for clip, item in zip(clips, proposals_arm, strict=True):
            if item.status == "failure":
                continue
            ref = source[item.key]
            key = blind_id(clip["question"], item.answer)
            view[key] = [ref["prompt"], ref["reference"], item.answer]
    panel.freeze(MASK, view)
    rubric = Path(panel.read(panel.DESIGN)["diagnostics"]["rubric"])
    panel.freeze(BLIND, {
        "held": panel.fingerprint(SCORES), "rubric": panel.fingerprint(rubric),
        "unique": len(view), "mask": panel.fingerprint(MASK),
    })
    return len(view)


def manual_view():
    receipt = panel.read(BLIND)
    panel.checked(SCORES, receipt["held"])
    panel.checked(MASK, receipt["mask"])
    rubric = Path(panel.read(panel.DESIGN)["diagnostics"]["rubric"])
    panel.checked(rubric, receipt["rubric"])
    return panel.read(MASK), panel.read(rubric)["rubric"]


def seal_manual():
    mask, rules = manual_view()
    codes = "".join((panel.LOCAL / "codes.txt").read_text().split())
    if len(codes) != len(mask) or not set(codes) <= set(rules["precedence"]) | {"w"}:
        raise ValueError("Invalid blind code vector")
    panel.freeze(GRADES, {
        "receipt": panel.fingerprint(BLIND),
        "codes": dict(zip(sorted(mask), codes, strict=True)),
    })


def manual_counts():
    view, _ = manual_view()
    graded = panel.read(GRADES)
    panel.checked(BLIND, graded["receipt"])
    if graded["codes"].keys() != view.keys():
        raise ValueError("Changed masked grades")
    clips = subset("test")
    data = proposals("test", clips)
    accepted = verify_decisions()["first"]
    counts = defaultdict(Counter)
    transitions = Counter()
    anchor = Counter()
    before = Counter()
    for i, clip in enumerate(clips):
        if not clip["primary"]:
            continue
        codes = {}
        for arm in ARMS:
            response = data[arm][i]
            code = "F" if response.status == "failure" else graded["codes"][
                blind_id(clip["question"], response.answer)
            ]
            counts[arm][code] += 1
            codes[arm] = code
        dropped = data["factual"][i].status == "answer" and not accepted[clip["key"]]
        code = "G" if dropped else codes["factual"]
        counts["gate"][code] += 1
        transitions[codes["factual"] + code] += 1
        anchor[codes["literal"] + code] += 1
        before[codes["literal"] + codes["factual"]] += 1
    return {
        "grades": panel.fingerprint(GRADES),
        "special": {"F": "technical_failure", "G": "withheld_by_gate"},
        "counts": {k: dict(v) for k, v in counts.items()},
        "factual_to_gate": dict(transitions),
        "literal_to_gate": dict(anchor),
        "literal_to_factual": dict(before),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=[
        "calibrate", "decide", "score", "verify", "mask", "view", "seal-manual", "manual"
    ])
    parser.add_argument("--release-labels", action="store_true")
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--count", type=int, default=20)
    args = parser.parse_args()
    if args.stage in ("calibrate", "score", "verify", "mask") and not args.release_labels:
        parser.error("Label release required for this stage")
    if args.stage == "calibrate":
        print("calibration", development())
    elif args.stage == "decide":
        panel.freeze(ledger.DECISIONS, held_choices())
        print("held choices", len(verify_decisions()["first"]), panel.fingerprint(ledger.DECISIONS))
    elif args.stage in ("score", "verify"):
        result = evaluate()
        if args.stage == "score":
            panel.freeze(SCORES, result)
        if verify_scores() != result:
            raise ValueError("Changed held scores")
        print("matched", result["cross_region"]["questions"], "paired", result["outcomes"]["paired"])
    elif args.stage == "mask":
        print("unique answers", blinded())
    elif args.stage == "view":
        view, _ = manual_view()
        for i, item in enumerate(view.values(), 1):
            if args.first <= i < args.first + args.count:
                print(i, panel.packed(item))
    elif args.stage == "seal-manual":
        seal_manual()
        print("manual grades", panel.fingerprint(GRADES))
    else:
        panel.freeze(MANUAL, manual_counts())
        print(panel.read(MANUAL))


if __name__ == "__main__":
    main()
