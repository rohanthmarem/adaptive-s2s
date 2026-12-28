import argparse
import json
import math
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts import run_v6_action as run
from scripts import v6_action_data as data
from scripts import v6_prosem as ps

PLAN = run.PLAN
RULE = PLAN["decision"]
RESULT = ps.RESULTS / "action_test.json"
FLAGS = (
    "correct",
    "exact",
    "action_correct",
    "unparsed",
    "unsupported",
    "stale",
    "role_error",
    "failed",
    "truncated",
)


def decode_records(record, panels, contexts, pad, stops, limit, vocab, unique):
    if set(record) != {"tokens", "lengths"} or set(panels) != set(contexts):
        raise ValueError("Unexpected output panels")
    n = len(panels["full"])
    tokens, lengths = record["tokens"], record["lengths"]
    if (
        tokens.shape != (len(contexts), n, limit)
        or lengths.shape != tokens.shape[:2]
        or tokens.dtype != np.int64
        or lengths.dtype != np.int64
        or (lengths < 1).any()
        or (lengths > limit).any()
        or (tokens < 0).any()
        or (tokens >= vocab).any()
    ):
        raise ValueError("Invalid generation archive")
    outputs, seen = {}, {}
    for k, name in enumerate(contexts):
        rows = []
        for raw, seq, size in zip(panels[name], tokens[k], lengths[k], strict=True):
            prompt = tuple(raw[raw != pad])
            answer = seq[:size].tolist()
            stopped = answer[-1] in stops
            if (
                not prompt
                or (seq[size:] != pad).any()
                or any(i in stops for i in answer[:-1])
                or (not stopped and size != limit)
                or seen.setdefault(prompt, answer) != answer
            ):
                raise ValueError("Invalid, repeated or incomplete answer")
            rows.append((answer[:-1] if stopped else answer, not stopped))
        outputs[name] = rows
    if len(seen) != unique:
        raise ValueError("Incorrect physical generation count")
    return outputs


def replay(root, report):
    import torch

    from scripts import v6_action_gpu as gpu

    cfg = PLAN["training"]
    count = 2 * PLAN["validation_pairs"]
    wiring = report["wiring"]
    config_path = data.qd.TOKENIZER / "config.json"
    if data.qd.vocabulary_pins()["config.json"] != ps.digest(config_path):
        raise ValueError("Unrecognized action decoder")
    layers = json.loads(config_path.read_bytes())["text_config"]["layer_types"]
    targets = PLAN["adapter"]["targets"]
    paths = [f"{i}.{name}" for i, kind in enumerate(layers) for name in targets[kind]]
    routes = len(paths)
    if (
        not wiring["exact_disable"]
        or not 0 <= wiring["final"] < wiring["initial"] < math.inf
        or wiring["gradient_paths"] != routes
        or report["parameters"] <= 0
    ):
        raise ValueError("Incomplete model checks")
    for name in PLAN["generation"]:
        scores = np.load(root / (name + "_dev.npy"), allow_pickle=False)
        epochs = cfg["epochs"] if name != "base" else 1
        if (
            scores.shape != ((count, 3) if name == "base" else (epochs, count, 3))
            or scores.dtype != np.float32
            or not np.isfinite(scores).all()
            or (scores[..., :2] > 0).any()
        ):
            raise ValueError("Invalid validation scores")
        stats = [
            gpu.metrics(torch.from_numpy(v), cfg["beta"]) for v in scores.reshape(epochs, count, 3)
        ]
        if name == "base":
            if stats[0].keys() != report["base"].keys() or any(
                not math.isclose(value, report["base"][key], abs_tol=1e-9)
                for key, value in stats[0].items()
            ):
                raise ValueError("Changed reference scores")
            continue
        record = report["arms"][name]
        swaps = PLAN["training_pairs"] // 2 if name == "shuffled" else 0
        if (
            len(record["train"]) != epochs
            or not all(0 <= v < math.inf for v in record["train"])
            or record["coverage"] != routes
            or record["swaps"] != [swaps] * epochs
            or not 0 <= record["replay"] <= cfg["checkpoint_parity"]
            or not record["peak_bytes"] > 0
            or not 0 < record["seconds"] < report["seconds"]
        ):
            raise ValueError("Incomplete optimization")
        for measured, expected in zip(stats, record["validation"], strict=True):
            if measured.keys() != expected.keys() or any(
                not math.isclose(measured[key], expected[key], abs_tol=1e-9) for key in measured
            ):
                raise ValueError("Validation replay mismatch")
        state = torch.load(root / (name + ".pt"), map_location="cpu", weights_only=True)
        options = PLAN["adapter"]
        if (
            state["rank"] != options["rank"]
            or state["alpha"] != options["alpha"]
            or state["names"] != paths
            or len(state["weights"]) != 2 * routes
            or any(
                v.dtype != torch.float32
                or v.ndim != 2
                or options["rank"] not in v.shape
                or not torch.isfinite(v).all()
                or not v.ne(0).any()
                for v in state["weights"].values()
            )
        ):
            raise ValueError("Invalid tuned adapter")


def readout(job):
    manifest, report = run.outputs(job)
    root = run.destination(job)
    replay(root, report)
    codec, stops, pins = data.tokenizer()
    if stops != manifest["stops"] or pins != manifest["tokenizer"]:
        raise ValueError("Changed decoding vocabulary")
    order = manifest["panels"]["stress"]["ids"]
    decoded = {}
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        if data.pack(tmp) != manifest:
            raise ValueError("Inconsistent reconstruction")
        with np.load(tmp / "stress.npz", allow_pickle=False) as payload:
            prompts = {k: payload[k] for k in payload.files}
    for name in PLAN["generation"]:
        with np.load(root / (name + ".npz"), allow_pickle=False) as rows:
            outputs = decode_records(
                rows,
                prompts,
                PLAN["contexts"],
                codec.pad_token_id,
                stops,
                PLAN["decoding"]["max_new_tokens"],
                len(codec),
                report["generated"][name],
            )
        for part, answers in outputs.items():
            decoded[name + "." + part] = {
                key: {
                    "text": codec.decode(
                        ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
                    ),
                    "truncated": truncated,
                    "length": len(ids),
                }
                for key, (ids, truncated) in zip(order, answers, strict=True)
            }
    record = {
        "job": job,
        "manifest": manifest,
        "report": report,
        "complete": ps.digest(root / "complete.json"),
    }
    return record, decoded


def paired(rows):
    linked = defaultdict(list)
    if len({item["id"] for item in rows}) != len(rows):
        raise ValueError("Duplicate predictions")
    for row in rows:
        linked[row["pair"]].append(row)
    for pair, group in sorted(linked.items()):
        if len(group) != 2 or len({(r["same_final"], r["family"]) for r in group}) != 1:
            raise ValueError("Incomplete action pair")
        a, b = sorted(group, key=lambda item: item["id"])
        same = " ".join(a["text"].casefold().split()) == " ".join(b["text"].casefold().split())
        both = (
            all(row["correct"] and not (row["failed"] or row["truncated"]) for row in group)
            and not same
        )
        yield {
            "pair": pair,
            "family": a["family"],
            "same_final": a["same_final"],
            "both": bool(both),
            "same_reply": same,
        }


def totals(rows):
    links = list(paired(rows))
    answers = [item["value_correct"] for item in rows if item["value_correct"] is not None]
    return {
        "pairs": len(links),
        "turns": len(rows),
        "both": sum(r["both"] for r in links),
        "same_reply": sum(r["same_reply"] for r in links),
        "answers": len(answers),
        "values": sum(answers),
        **{key: sum(bool(v[key]) for v in rows) for key in FLAGS},
    }


def aggregate(rows):
    groups = sorted({r["family"] for r in rows})
    return totals(rows) | {
        "strict": {
            name: totals([item for item in rows if item["same_final"] == same])
            for name, same in [("same_final", True), ("different_final", False)]
        },
        "families": {
            name: totals([item for item in rows if item["family"] == name]) for name in groups
        },
    }


def compare(first, second, draws, seed):
    aligned = sorted(first, key=lambda r: r["id"])
    controls = sorted(second, key=lambda r: r["id"])
    if (
        not aligned
        or len(aligned) != len(controls)
        or any(
            a[key] != b[key]
            for a, b in zip(aligned, controls, strict=True)
            for key in ("id", "pair", "family", "same_final")
        )
    ):
        raise ValueError("Unmatched action decisions")
    random = np.random.default_rng(seed)
    blocks = defaultdict(list)
    for a, b in zip(paired(aligned), paired(controls), strict=True):
        blocks[a["family"]].append(int(a["both"]) - int(b["both"]))
    delta = np.concatenate(list(blocks.values()))
    summed = np.zeros(draws)
    for values in blocks.values():
        summed += random.choice(values, (draws, len(values)), replace=True).sum(1)
    low, high = np.quantile(summed / len(delta), [0.025, 0.975])
    wins, losses = int((delta > 0).sum()), int((delta < 0).sum())
    n = wins + losses
    sign = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)

    def differences(key):
        return {
            "added": sum(
                bool(a[key] and not b[key]) for a, b in zip(aligned, controls, strict=True)
            ),
            "removed": sum(
                bool(b[key] and not a[key]) for a, b in zip(aligned, controls, strict=True)
            ),
        }

    return {
        "wins": wins,
        "losses": losses,
        "ties": len(delta) - n,
        "delta": float(delta.mean()),
        "low": float(low),
        "high": float(high),
        "p": sign,
        "by_family": {k: sum(v) for k, v in blocks.items()},
        **{key: differences(key) for key in FLAGS},
    }


def gate(arms, comparison):
    current, reference = RULE["primary"]
    cfg = RULE["gate"]
    best = arms[current]
    effect = comparison[reference]
    conditions = {
        "coverage": best["both"] >= cfg["both_min"],
        "gain": best["both"] - arms[reference]["both"] >= cfg["over_whole_min"],
        "confident": effect["low"] > 0,
        "controls": all(
            best["both"] - arms[key]["both"] >= cfg["over_others_min"] for key in RULE["also"]
        ),
        "all_families": set(best["families"]) == set(PLAN["annotation"])
        and all(entry["both"] >= cfg["each_family_min"] for entry in best["families"].values()),
        "missing": all(v.get("failed", 0) <= cfg["missing_max"] for v in arms.values()),
        "unsupported": effect["unsupported"]["added"] <= cfg["new_detected_unsupported_max"],
        "stale": effect["stale"]["added"] <= cfg["new_detected_stale_max"],
    }
    return {"conditions": conditions, "passed": all(conditions.values())}


def score():
    from scripts import policy_action_pairs as labels

    lock = ps.committed(run.LOCK)
    expected = ps.checked(run.LOCK, lock)
    record, decoded = readout(expected["job"])
    if record != expected:
        raise ValueError("Action archive changed after sealing")
    references = data.DATA / "stress.references.jsonl"
    digest = ps.committed(references)
    refs = data.records(references)
    inputs = data.records(data.DATA / "stress.inputs.jsonl")
    order = data.learning_order(inputs, refs)
    paired_last = {}
    for left, right in zip(order[::2], order[1::2], strict=True):
        paired_last[refs[left]["pair"]] = (
            inputs[left]["messages"][-1] == inputs[right]["messages"][-1]
        )
    if {r["family"] for r in refs.values()} != set(PLAN["annotation"]) or len(paired_last) != PLAN[
        "stress_pairs"
    ]:
        raise ValueError("Unrecognized stress groups")
    predictions = {}
    for key, answers in decoded.items():
        cases = []
        for case in order:
            ref, output = refs[case], answers[case]
            pair = ref["pair"]
            scored = labels.score(ref, output["text"], truncated=output["truncated"])
            cases.append(
                scored
                | {
                    "id": case,
                    "pair": pair,
                    "same_final": paired_last[pair],
                    "family": ref["family"],
                    "text": output["text"],
                }
            )
        predictions[key] = cases
    arms = {name: aggregate(cases) for name, cases in predictions.items()}
    primary = RULE["primary"][0]
    effects = {
        name: compare(predictions[primary], values, RULE["draws"], RULE["seed"])
        for name, values in predictions.items()
        if name != primary
    }
    history = {
        name: compare(
            predictions[name + ".full"], predictions[name + ".last"], RULE["draws"], RULE["seed"]
        )
        for name in PLAN["generation"]
    }
    decision = gate(arms, effects)
    ps.write_json(
        RESULT,
        {
            "predictions": lock,
            "references": digest,
            "arms": arms,
            "comparison": effects,
            "history": history,
            "gate": decision,
        },
    )
    print({k: v["both"] for k, v in arms.items()}, decision)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    task = cli.add_mutually_exclusive_group(required=True)
    task.add_argument("--freeze")
    task.add_argument("--score", action="store_true")
    args = cli.parse_args()
    if args.freeze:
        record, _ = readout(args.freeze)
        ps.write_json(run.LOCK, record)
        print(record["report"]["generated"])
    else:
        score()
