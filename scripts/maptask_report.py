from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter

from scripts.maptask_download import (
    PIN,
    PLAN,
    ROOT,
    SOURCE,
    WORK,
    checksum,
    read_checked,
    save,
)
from scripts.maptask_eval import TASKS, evaluate, load_records, match, pair_summary

DIR = ROOT / "experiments/reasoning"
PROBES = WORK / "probes"
PROTOCOL_SHA = "9f1fa3e9ee21d645bdf63e73092b974f9aa0a7c1e76cc5493d19e1db2384cab0"
PROTOCOL = json.loads(read_checked(DIR / "maptask_protocol.json", PROTOCOL_SHA))
if PROTOCOL["split_sha256"] != PIN:
    raise RuntimeError("Protocol and split differ")
CONFIG = PROTOCOL["probes"]
BASE = CONFIG["baseline"]
MAIN = CONFIG["main"]
MODELS = (*CONFIG["lexical_controls"], BASE, *CONFIG["secondary"], MAIN, CONFIG["negative"])
SOURCES = ("download", "source", "probe", "eval", "report")
LOCK = DIR / "maptask_lock.json"


def encode(data):
    text = json.dumps(data, sort_keys=True, indent=2, allow_nan=False)

    def inline(match):
        return json.dumps(json.loads(match[0]))

    return (re.sub(r"\[\n[\s\d.,eE+\-nul]+\]", inline, text) + "\n").encode()


def corpus():
    summary = {"split": PIN, "parts": {}}
    digests = set()
    identities = set()
    for part in PLAN["split"]:
        folder = WORK / part
        info = json.loads((folder / "integrity.json").read_bytes())
        if info["part"] != part:
            raise ValueError("Wrong corpus identity")
        files = info["sha256"]
        manifest = read_checked(folder / "manifest.jsonl", files["manifest"]).splitlines()
        metadata = read_checked(folder / "metadata.jsonl", files["metadata"]).splitlines()
        people = set()
        length = 0
        for a, b in zip(manifest, metadata, strict=True):
            audio = json.loads(a)
            meta = json.loads(b)
            if audio["id"] != meta["id"] or audio["sha256"] in digests or meta["speaker"] in identities:
                raise ValueError("Invalid split or duplicate recording")
            digests.add(audio["sha256"])
            people.add(meta["speaker"])
            length += meta["frames"] // 1600
        identities.update(people)
        if len(people) != PLAN["split"][part]["speakers"] or len(manifest) != info["counts"]["moves"]:
            raise ValueError("Speaker or clip count mismatch")
        channels = json.loads(read_checked(folder / "channels.json", files["channels"]))
        if len(channels) != PLAN["split"][part]["dialogues"]:
            raise ValueError("Incomplete channel validation")
        valid = [v for v in channels.values() if "rejected" not in v]
        diag = [v[k] for v in valid for k in ("g", "f")]
        source = SOURCE / (part + ".json")
        raw = json.loads(source.read_bytes())
        if set(raw) != set(channels):
            raise ValueError("Source coverage mismatch")
        summary["parts"][part] = {
            **info,
            "speakers": len(people),
            "ticks": length,
            "integrity": checksum(folder / "integrity.json"),
            "source_files": len(raw),
            "source_index": checksum(source),
            "source_bytes": sum(x["bytes"] for x in raw.values()),
            "min_channel_agreement": min(v["agreement"] for v in diag),
            "min_channel_separation_db": min(abs(v["median_db"]) for v in diag),
            "truncated": {
                d: [v["physical_frames"], v["declared_frames"]]
                for d, v in channels.items()
                if "physical_frames" in v
            },
            "reversed_channels": sum(v["g"]["channel"] for v in valid),
            "usable_source_files": len(valid),
            "failed_channel_checks": {d: v for d, v in channels.items() if "rejected" in v},
        }
    summary.update(unique_cuts=len(digests), unique_speakers=len(identities))
    return summary


def predictions(part, task, model, ids, expected=None):
    path = PROBES / part / task / (model + ".json")
    blob = read_checked(path, expected) if expected else path.read_bytes()
    item = json.loads(blob)
    if (item["part"], item["task"], item["model"]) != (part, task, model):
        raise ValueError("Prediction identity mismatch")
    values = item["scores"]
    if list(values) != ids or not all(type(x) in (int, float) and math.isfinite(x) for x in values.values()):
        raise ValueError("Prediction set must cover every row in order")
    return item


def hit_iteration_limit(stats):
    bound = CONFIG["max_iterations"]
    if not 0 <= stats["iterations"] <= bound or not all(
        math.isfinite(stats[k]) for k in ("objective", "max_abs_gradient")
    ):
        raise ValueError("Invalid optimizer diagnostics")
    if stats["success"]:
        return False
    if stats["iterations"] != bound:
        raise ValueError("Optimizer stopped unexpectedly before the iteration limit")
    return True


def partition_lock(part):
    if part not in ("dev", "test"):
        raise ValueError("Unknown held-out partition")
    ids = [r["id"] for r in load_records(part, labels=False)]
    info = json.loads((WORK / part / "integrity.json").read_bytes())
    train = json.loads((WORK / "train" / "integrity.json").read_bytes())
    features = {}
    for variant in CONFIG["acoustic"]["columns"]:
        for split in ("train", part):
            path = WORK / "embeddings" / split / (variant + ".npz")
            features[split + "/" + variant] = checksum(path)
    masks = {"target": "primary_pool", "next_reply": "reply_pool"}
    locked = {}
    signatures = {}
    frontend = set()
    capped = []
    for task in TASKS:
        locked[task] = {}
        signatures[task] = {}
        for model in MODELS:
            path = PROBES / part / task / (model + ".json")
            digest = checksum(path)
            data = predictions(part, task, model, ids, digest)
            stats = data["stats"]
            if (
                stats["train_manifest"] != train["sha256"]["manifest"]
                or stats["held_manifest"] != info["sha256"]["manifest"]
                or stats["train_labels"] != train["sha256"]["labels"]
                or stats["train_n"] != train["counts"][masks[task]]
                or stats["held_n"] != len(ids)
                or stats["shuffled"] != (model == CONFIG["negative"])
            ):
                raise ValueError("Stale probe inputs")
            kind = model.removesuffix("_shuffled")
            if kind in CONFIG["acoustic"]["columns"]:
                if (
                    stats["train_features"] != features["train/" + kind]
                    or stats["held_features"] != features[part + "/" + kind]
                ):
                    raise ValueError("Stale feature matrix")
                frontend.add(stats["frontend"])
            if hit_iteration_limit(stats["optimization"]):
                capped.append({"task": task, "model": model, **stats["optimization"]})
            locked[task][model] = digest
            signatures[task][model] = stats["coef"]
    if len(frontend) != 1:
        raise ValueError("Probes use different frontends")
    return {
        "iteration_limit": capped,
        "scores": locked,
        "coefficients": signatures,
        "features": features,
        "frontend": next(iter(frontend)),
    }


def make_lock():
    corpus_path = DIR / "maptask_corpus.json"
    if corpus_path.read_bytes() != encode(corpus()):
        raise ValueError("Mismatched corpus")
    dev = partition_lock("dev")
    test = partition_lock("test")
    if dev["coefficients"] != test["coefficients"] or dev["frontend"] != test["frontend"]:
        raise ValueError("Test was not scored by the development fits")
    return {
        "split": PIN,
        "protocol": PROTOCOL_SHA,
        "corpus": checksum(corpus_path),
        "source": {k: checksum(ROOT / "scripts" / f"maptask_{k}.py") for k in SOURCES},
        "dev": dev,
        "test": test,
    }


def join_labels(rows, data):
    combined = []
    for row, raw in zip(rows, data.splitlines(), strict=True):
        label = json.loads(raw)
        if label["id"] != row["id"] or set(label) != {
            "id",
            "act",
            "target",
            "next_act",
            "next_reply",
            "next_status",
        }:
            raise ValueError("Invalid outcome identity")
        if any(k in row for k in TASKS) or any(label[k] not in (None, 0, 1) for k in TASKS):
            raise ValueError("Bad or duplicate labels")
        combined.append({**row, **label})
    return combined


def test_rows(lock_sha):
    if not lock_sha:
        raise ValueError("An explicit prediction lock is required")
    raw = read_checked(LOCK, lock_sha)
    if encode(make_lock()) != raw:
        raise ValueError("The locked code, inputs or predictions changed")
    info = json.loads((WORK / "test" / "integrity.json").read_bytes())
    rows = load_records("test", labels=False)
    data = read_checked(WORK / "private" / "test.jsonl", info["sha256"]["labels"])
    return join_labels(rows, data), json.loads(raw)["test"]


def common_surfaces(task):
    train = load_records("train")
    by_id = {r["id"]: r["text"] for r in train}
    frequency = Counter(by_id[a] for a, _ in match(train, task=task))
    return sorted(frequency, key=lambda k: (-frequency[k], k))[:2]


def assessment(rows, task, scores, top):
    reference = scores[BASE]
    by_id = {r["id"]: r for r in rows}
    pairs = match(rows, task=task)
    full = {}
    for model, values in scores.items():
        metrics = evaluate(rows, values, task=task, baseline=reference)
        for n in (1, 2):
            reduced = [(a, b) for a, b in pairs if by_id[a]["text"] not in top[:n]]
            metrics["matched"][f"omit_top_{n}"] = pair_summary(by_id, reduced, values, reference, 0)
        full[model] = metrics
    comparisons = {
        name: pair_summary(by_id, pairs, scores[MAIN], scores[name], 0) for name in CONFIG["secondary"]
    }
    return {"metrics": full, "main_vs_acoustics": comparisons}


def decision(primary, duration):
    cluster = primary.get("speaker_vs_baseline", {})
    interval = cluster.get("ci95")
    gain = duration.get("speaker_vs_baseline", {}).get("delta")
    return {
        "speaker_ci_lower_positive": interval is not None and interval[0] > 0,
        "caliper_gain_positive": gain is not None and gain > 0,
    }


def compact(result):
    fields = ("auc", "balanced_accuracy", "tp", "fp", "tn", "fn")
    pair_fields = ("rank_accuracy", "both_right", "both_wrong", "ties")
    summary = {"results": {}, "record_columns": fields, "pair_columns": pair_fields}
    for task, record in result.items():
        models = record["metrics"]
        main = models[MAIN]
        baseline = models[BASE]
        summary["results"][task] = {
            "eligible": main["n"],
            "positive": main["positive"],
            "all": {k: [v[f] for f in fields] for k, v in models.items()},
            "matched": {
                key: {
                    "pairs": m["pairs"],
                    "types": m["lexical_types"],
                    "same_dialogue": m["same_dialogue"],
                    "mean_duration_ratio": m.get("mean_duration_ratio"),
                    "models": {k: [v["matched"][key][f] for f in pair_fields] for k, v in models.items()},
                    "speaker": m.get("speaker_vs_baseline"),
                    "group": m.get("group_vs_baseline"),
                }
                for key, m in main["matched"].items()
            },
            "main_vs_acoustics": {
                k: m.get("speaker_vs_baseline") for k, m in record["main_vs_acoustics"].items()
            },
        }
        if task == "target":
            primary = main["matched"]["primary"]
            duration = main["matched"]["duration"]
            tests = decision(primary, duration)
            summary["decision"] = {**tests, "passes": all(tests.values())}
            summary["request_rates"] = {
                k: {"n": v["n"], "main": v["rate"], "baseline": baseline["predicted_request"][k]["rate"]}
                for k, v in main["predicted_request"].items()
            }
    return summary


def rounded(item):
    if isinstance(item, float):
        return round(item, 8)
    if isinstance(item, dict):
        return {k: rounded(v) for k, v in item.items()}
    if isinstance(item, (tuple, list)):
        return [rounded(v) for v in item]
    return item


def report(part, rows, lock):
    results = {}
    ids = [r["id"] for r in rows]
    for task in TASKS:
        frequent = common_surfaces(task)
        scores = {k: predictions(part, task, k, ids, v)["scores"] for k, v in lock["scores"][task].items()}
        results[task] = assessment(rows, task, scores, frequent)
    save(PROBES / part / "full.json", encode(results))
    summary = compact(results)
    summary["iteration_limit"] = lock["iteration_limit"]
    summary.update(part=part, protocol=PROTOCOL_SHA, full_sha256=checksum(PROBES / part / "full.json"))
    if part == "test":
        summary["lock"] = checksum(LOCK)
    return rounded(summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("corpus", "dev", "freeze", "test"))
    parser.add_argument("--lock-sha")
    args = parser.parse_args()
    if (args.action == "test") != bool(args.lock_sha):
        parser.error("Pass the immutable lock digest only for the test join")
    if args.action == "corpus":
        data = corpus()
        path = DIR / "maptask_corpus.json"
    elif args.action == "freeze":
        data = make_lock()
        path = LOCK
    elif args.action == "dev":
        data = report("dev", load_records("dev"), partition_lock("dev"))
        path = DIR / "maptask_dev.json"
    else:
        data = report("test", *test_rows(args.lock_sha))
        path = DIR / "maptask_readout.json"
    save(path, encode(data))
    print(path.name, checksum(path))
    if "decision" in data:
        print(json.dumps(data["decision"]))
        for task, metrics in data["results"].items():
            pairs = metrics["matched"]["primary"]
            print(
                task,
                metrics["eligible"],
                pairs["pairs"],
                pairs["models"][BASE],
                pairs["models"][MAIN],
                pairs["speaker"],
            )


if __name__ == "__main__":
    main()
