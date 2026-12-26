import argparse
import json
from pathlib import Path

import numpy as np

from scripts.maptask_download import ROOT, WORK, checksum, read_checked, save
from scripts.maptask_eval import (
    PRIMARY,
    clustered,
    evaluate,
    load_records,
    match,
    pair_summary,
)
from scripts.maptask_report import LOCK, common_surfaces, encode, rounded, test_rows
from scripts.run_v6_colab import verify_download
from scripts.v6_map_chunks import chunks
from scripts.v6_map_report import SEAL as TEMPORAL
from scripts.v6_map_report import compact
from scripts.v6_qwen_prepare import DEST, PLAN, PLAN_PATH

FOLDER = PLAN_PATH.parent
DEV = FOLDER / "qwen_dev.json"
SEAL = FOLDER / "qwen_lock.json"
HELD = FOLDER / "qwen_test.json"
EPOCHS = range(1, PLAN["epochs"] + 1)


def check_scores(rows, data, constant=False):
    if data.shape != (len(rows), 3) or not np.isfinite(data).all():
        raise ValueError("Incorrect prediction count or nonfinite scores")
    first = data[:, 2]
    if (
        np.any(first < 0)
        or np.any(first >= 248320)
        or not np.equal(first, np.floor(first)).all()
    ):
        raise ValueError("Invalid first token")
    if constant:
        seen = {}
        for row, x in zip(rows, data.tolist(), strict=True):
            key = row["role"], row["text"]
            if seen.setdefault(key, x) != x:
                raise ValueError("Different predictions on identical text inputs")


def decode(rows, data):
    check_scores(rows, data)
    left, right = PLAN["choices"]
    scores, greedy = {}, {}
    for r, (a, b, t) in zip(rows, data.tolist(), strict=True):
        scores[r["id"]] = a - b
        greedy[r["id"]] = 1 if t == left else 0 if t == right else -1
    return scores, greedy


def slices(rows, omit):
    eligible = [r for r in rows if r["target"] is not None]
    return {
        "primary": match(eligible),
        "duration": match(eligible, ratio=1.25),
        "dialogue": match(eligible, fields=(*PRIMARY, "dialogue")),
        "no_overlap": match([r for r in eligible if not r["overlap_frames"]]),
        "omit_top_two": match([r for r in eligible if r["text"] not in omit]),
    }


def summarize(rows, scores, greedy, omit):
    stats = evaluate(rows, scores)
    stats.pop("matched")
    eligible = [r for r in rows if r["target"] is not None]
    stats["greedy_correct"] = sum(greedy[r["id"]] == r["target"] for r in eligible)
    stats["greedy_off_alphabet"] = sum(greedy[r["id"]] == -1 for r in eligible)
    stats["greedy_instruction_requests"] = sum(
        greedy[r["id"]] == 1 for r in rows if r["act"] == "instruct"
    )
    refs = {r["id"]: r for r in rows}
    for name, pairs in slices(rows, omit).items():
        item = compact(pair_summary(refs, pairs, scores, None, 0))
        item["greedy_both"] = sum(greedy[a] == 1 and greedy[b] == 0 for a, b in pairs)
        stats[name] = item
    return stats


def choose(results):
    def key(k):
        r = results[k]
        return (
            r["primary"]["both_right"],
            r["primary"]["rank_accuracy"],
            r["balanced_accuracy"],
            -k,
        )

    return max(results, key=key)


def comparison(rows, challenger, control):
    by_id = {r["id"]: r for r in rows}
    pairs = match(rows)
    estimates = pair_summary(by_id, pairs, challenger[0], control[0], 0)

    def credit(arm, a, b):
        scores, raw = arm
        return (int(scores[a] > 0 >= scores[b]), int(raw[a] == 1 and raw[b] == 0))

    effects = [
        [
            x - y
            for x, y in zip(
                credit(challenger, a, b), credit(control, a, b), strict=True
            )
        ]
        for a, b in pairs
    ]
    results = {}
    for group in ("speaker", "group"):
        ids = [by_id[a][group] for a, b in pairs]
        results[group] = {
            "rank": estimates.get(f"{group}_vs_baseline"),
            "both_right": clustered([x for x, y in effects], ids),
            "greedy_both": clustered([y for x, y in effects], ids),
        }
    return results


def outputs(directory, part, rows, k):
    from adaptive_s2s.map_bridge import exchange

    with (
        np.load(directory / f"{part}0.npz") as init,
        np.load(directory / f"{part}{k}.npz") as trained,
    ):
        check_scores(rows, init["text"], constant=True)
        actual = trained["audio"]
        permutation = exchange(rows, PLAN["shuffled_seed"])
        return {
            "audio": decode(rows, actual),
            "text_without_audio": decode(rows, init["text"]),
            "same_length_zero_content": decode(rows, trained["zero"]),
            "untrained_projector": decode(rows, init["audio"]),
            "permuted_same_text_role": decode(rows, actual[permutation]),
        }


def report(directory, part, rows, selected=None):
    if part not in ("test", "dev") or ((part == "test") != (selected is not None)):
        raise ValueError("Development selection must precede held evaluation")
    omit = common_surfaces("target")
    trials = {}
    if part == "dev":
        for k in EPOCHS:
            with np.load(directory / f"dev{k}.npz") as data:
                trials[k] = summarize(rows, *decode(rows, data["audio"]), omit)
        selected = choose(trials)
    if selected not in EPOCHS:
        raise ValueError("Unknown epoch")
    arms = outputs(directory, part, rows, selected)
    summary = {key: summarize(rows, *data, omit) for key, data in arms.items()}
    deltas = {
        key: comparison(rows, arms["audio"], arms[key]) for key in PLAN["ablations"]
    }
    return rounded(
        {
            "part": part,
            "job": directory.name,
            "epoch": selected,
            "trials": trials,
            "arms": summary,
            "audio_minus_control": deltas,
        }
    )


def validate_inventory(stats):
    epochs = range(PLAN["epochs"] + 1)
    outputs = {f"projector{k}.pt" for k in epochs}
    outputs.update(f"{part}{k}.npz" for k in epochs for part in ("dev", "test"))
    if (
        set(stats["outputs"]) != outputs
        or len(stats["loss"]) != len(EPOCHS)
        or not np.isfinite(stats["loss"]).all()
        or len(stats["export_errors"]) != len(epochs)
        or any(not 0 <= x <= 0.001 for x in stats["export_errors"])
        or not 0 <= stats["parity"]["max_choice_error"] <= 0.4
    ):
        raise ValueError("Incomplete study or failed numerical check")


def verified(directory):
    stats = json.loads((directory / "complete.json").read_bytes())
    validate_inventory(stats)
    verify_download(directory, directory.name)
    return stats


def lock(directory):
    stats = verified(directory)
    sources = json.loads((directory / "source.json").read_bytes())
    inputs = json.loads((DEST / "inputs.json").read_bytes())
    files = [
        Path(__file__),
        ROOT / "scripts/v6_qwen_prepare.py",
        ROOT / "scripts/v6_qwen_gpu.py",
        ROOT / "src/adaptive_s2s/map_bridge.py",
        ROOT / "src/adaptive_s2s/audio_hnet.py",
        ROOT / "src/inkling_duplex/qwen_audio_bridge.py",
        ROOT / "scripts/v6_map_report.py",
    ]
    for name in (
        "v6_qwen_gpu.py",
        "adaptive_s2s/audio_hnet.py",
        "inkling_duplex/qwen_audio_bridge.py",
    ):
        path = ROOT / ("src" if "/" in name else "scripts") / name
        if checksum(path) != sources[name]:
            raise ValueError("Unmatched source")
    if (
        checksum(DEST / "inputs.json") != stats["inputs"]
        or stats["inputs"] != sources["inputs.json"]
        or stats["protocol"] != checksum(PLAN_PATH)
        or stats["revision"] != PLAN["revision"]
        or stats["protocol"] != inputs["protocol"]
        or stats["protocol"] != sources["qwen_plan.json"]
        or set(inputs["inputs"]) != set(PLAN["splits"])
    ):
        raise ValueError("Unmatched inputs")
    for part, spec in inputs["inputs"].items():
        if (
            checksum(WORK / part / "integrity.json") != spec["index"]
            or checksum(chunks(part, "alpha157")) != spec["chunks"]
            or sources[f"{part}.npz"] != spec["packed"]
            or checksum(DEST / f"{part}.npz") != spec["packed"]
        ):
            raise ValueError("Input changed")
    if DEV.read_bytes() != encode(report(directory, "dev", load_records("dev"))):
        raise ValueError("Development scores or training selection changed")
    blind = load_records("test", labels=False)
    for k in EPOCHS:
        outputs(directory, "test", blind, k)
    return {
        "pooled": checksum(LOCK),
        "temporal": checksum(TEMPORAL),
        "selected": json.loads(DEV.read_bytes())["epoch"],
        "dev": checksum(DEV),
        "receipt": stats,
        "inputs": inputs,
        "source": {p.name: checksum(p) for p in files},
    }


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("part", choices=["dev", "seal", "test"])
    cli.add_argument("job")
    cli.add_argument("--sha")
    args = cli.parse_args()
    directory = DEST / "studies" / args.job
    if args.part == "seal":
        save(SEAL, encode(lock(directory)))
        print(checksum(SEAL))
        return
    if args.part == "test":
        if not args.sha or read_checked(SEAL, args.sha) != encode(lock(directory)):
            raise ValueError("Frozen study required")
        stamp = json.loads(SEAL.read_bytes())
        rows, _ = test_rows(stamp["pooled"])
        result = report(directory, "test", rows, stamp["selected"])
        save(HELD, encode(result))
    else:
        verified(directory)
        result = report(directory, "dev", load_records("dev"))
        save(DEV, encode(result))
    print(result["part"], result["epoch"])
    for name, model in result["arms"].items():
        print(name, model["primary"], model["greedy_off_alphabet"])


if __name__ == "__main__":
    main()
