import argparse
import json
import math
from pathlib import Path

from scripts.maptask_download import ROOT, WORK, checksum, read_checked, save
from scripts.maptask_eval import TASKS, evaluate, load_records, match, pair_summary
from scripts.maptask_report import (
    LOCK,
    common_surfaces,
    encode,
    predictions,
    rounded,
    test_rows,
)
from scripts.v6_map_chunks import PLAN, SOURCE, chunks

OUTPUT = WORK / "decisions"
FOLDER = SOURCE.parent
SEAL = FOLDER / "map_bridge_lock.json"
BASE = "text_duration_role"
EXCLUDE = {"alpha157_reversed", "alpha157_exchanged", "alpha157_random", "timing", BASE}


def read_scores(path, part, task, arm, ids):
    data = json.loads(path.read_bytes())
    if (data["part"], data["task"], data["arm"]) != (part, task, arm):
        raise ValueError("Mismatched prediction identity")
    values = data["scores"]
    if list(values) != ids or not all(
        type(x) in (float, int) and math.isfinite(x) for x in values.values()
    ):
        raise ValueError("Invalid score inventory")
    return data


def select(results):
    def key(name):
        result = results[name]
        return (
            result["primary"]["rank_accuracy"],
            result["duration"]["rank_accuracy"],
            result["auc"],
        )

    return max((arm for arm in results if arm not in EXCLUDE), key=key)


def collect(part, task):
    ids = [row["id"] for row in load_records(part, labels=False)]
    pooled = json.loads(LOCK.read_bytes())[part]["scores"][task][BASE]
    scores = {BASE: predictions(part, task, BASE, ids, pooled)["scores"]}
    hashes = {}
    for arm in PLAN["arms"]:
        path = OUTPUT / part / task / (arm + ".json")
        item = read_scores(path, part, task, arm, ids)
        model = (
            "alpha157" if arm in ("alpha157_exchanged", "alpha157_reversed") else arm
        )
        trained = item["training"]
        if item["model"] != model or trained["arm"] != model or trained["task"] != task:
            raise ValueError("Model identity mismatch")
        if trained["protocol"] != checksum(SOURCE) or trained["code"] != checksum(
            ROOT / "scripts/v6_map_fit.py"
        ):
            raise ValueError("Fit no longer corresponds to recipe")
        if trained["training_labels"] != checksum(WORK / "train/labels.jsonl"):
            raise ValueError("Training labels changed")
        if trained["training_chunks"] != checksum(chunks("train", model)):
            raise ValueError("Training features changed")
        if item["chunks"] != checksum(chunks(part, arm)):
            raise ValueError("Feature snapshot changed")
        head = checksum(OUTPUT / "fit" / task / (model + ".pt"))
        if item["head"] != head:
            raise ValueError("Head snapshot changed")
        scores[arm] = item["scores"]
        hashes[arm] = {"head": head, "logits": checksum(path)}
    return scores, hashes


def compact(pair):
    return {
        k: pair[k]
        for k in (
            "pairs",
            "rank_accuracy",
            "both_right",
            "both_wrong",
            "ties",
            "lexical_types",
        )
    }


def score(rows, task, scores, selected=None):
    lookup = {r["id"]: r for r in rows}
    top = common_surfaces(task)
    fewer = match([r for r in rows if r["text"] not in top], task=task)
    arms = {}
    for name, values in scores.items():
        item = evaluate(rows, values, task=task)
        curves = {k: compact(v) for k, v in item.pop("matched").items()}
        other = pair_summary(lookup, fewer, values, None, 0)
        arms[name] = {**item, **curves, "omit_top_two": compact(other)}
    selected = selected or select(arms)
    comparisons = {}
    for left, right in (
        ("alpha157", "timing"),
        ("alpha157", "v5"),
        ("alpha157", "frames"),
        ("alpha157", "prosody20"),
        ("joint20", "prosody20"),
        ("alpha157", "alpha157_exchanged"),
        (selected, BASE),
        (selected, "v5"),
        (selected, "prosody20"),
    ):
        paired = pair_summary(
            lookup, match(rows, task=task), scores[left], scores[right], 0
        )
        comparisons[f"{left}_minus_{right}"] = {
            name: paired.get(f"{name}_vs_baseline") for name in ("speaker", "group")
        }
    main = comparisons["alpha157_minus_timing"]["speaker"]
    passes = (
        main["delta"] >= PLAN["decision"]["minimum_primary_gain"]
        and main["ci95"][0] > 0
        and (
            arms["alpha157"]["primary"]["rank_accuracy"]
            > arms["alpha157_exchanged"]["primary"]["rank_accuracy"]
        )
    )
    return {
        "selected": selected,
        "arms": arms,
        "paired": comparisons,
        "cue_gate": passes if task == "target" else None,
    }


def lock():
    dev = json.loads((FOLDER / "map_bridge_dev.json").read_bytes())
    inputs = {
        part: {task: collect(part, task)[1] for task in TASKS}
        for part in ("dev", "test")
    }
    for task in TASKS:
        if inputs["dev"][task] != dev["hashes"][task]:
            raise ValueError("Validation snapshot changed")
    return {
        "comparison": checksum(LOCK),
        "protocol": checksum(SOURCE),
        "evaluator": checksum(Path(__file__)),
        "weights_and_scores": inputs,
        "selected": dev["results"]["target"]["selected"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=("dev", "seal", "test"))
    parser.add_argument("--sha")
    args = parser.parse_args()
    if args.part == "seal":
        save(SEAL, encode(lock()))
        print(checksum(SEAL))
        return
    selected = None
    if args.part == "test":
        if not args.sha or read_checked(SEAL, args.sha) != encode(lock()):
            raise ValueError("Frozen predictions required before reading outcomes")
        stamp = json.loads(SEAL.read_bytes())
        selected = stamp["selected"]
        rows, _ = test_rows(stamp["comparison"])
    else:
        rows = load_records("dev")
    results = {}
    hashes = {}
    for task in TASKS:
        scores, hashes[task] = collect(args.part, task)
        result = score(rows, task, scores, selected)
        if task == "target":
            selected = result["selected"]
        results[task] = result
        print(task, selected, result["arms"][selected]["primary"], result["cue_gate"])
    save(
        FOLDER / f"map_bridge_{args.part}.json",
        encode(
            rounded(
                {
                    "part": args.part,
                    "protocol": checksum(SOURCE),
                    "sealed": args.sha,
                    "hashes": hashes,
                    "results": results,
                }
            )
        ),
    )


if __name__ == "__main__":
    main()
