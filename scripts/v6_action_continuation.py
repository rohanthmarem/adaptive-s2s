import argparse
import json
import math
import re
import tempfile
from pathlib import Path

import numpy as np
import torch

from scripts import run_v6_action_continue as run
from scripts import v6_action_continue_gpu as worker
from scripts import v6_action_data as data
from scripts import v6_action_report as original
from scripts import v6_prosem as ps

PLAN = run.PLAN
RULE = PLAN["decision"]
RESULT = ps.RESULTS / "action_continuation_test.json"


def check_metrics(actual, expected):
    if actual.keys() != expected.keys() or not all(
        math.isclose(x, expected[k], abs_tol=1e-9) for k, x in actual.items()
    ):
        raise ValueError("Validation replay mismatch")


def verify_dev(root, report, plan, prior, protocol, routes, require_cuda=True):
    cfg = plan["training"]
    count = 2 * plan["validation_pairs"]
    wiring = report["wiring"]
    integrity = report["integrity"]
    weights = integrity["weights"]
    transitions = (
        {"initial", "legacy", "before_wiring", "after_wiring", "after_ce", "final"}
        | {"after_" + key for key in protocol["fits"]}
        | {"generated_" + key for key in plan["generation"]}
    )
    if (
        set(weights) != transitions
        or len(set(weights.values())) != 1
        or not re.fullmatch("[0-9a-f]{64}", weights["initial"])
        or not wiring["exact_disable"]
        or not 0 <= wiring["final"] < wiring["initial"] < math.inf
        or wiring["gradient_paths"] != routes
        or (require_cuda and report["parameters"] <= 0)
    ):
        raise ValueError("Incomplete isolation verification")
    parent = run.prior.destination(prior["job"]) if require_cuda else root.parent / "recovered"
    if (
        ps.digest(parent / "base_dev.npy") != prior["assets"]["base_dev.npy"]
        or ps.digest(root / "ce.pt") != prior["assets"]["ce.pt"]
    ):
        raise ValueError("Invalid recovery identities")
    expected = torch.from_numpy(np.load(parent / "base_dev.npy", allow_pickle=False))
    legacy = torch.from_numpy(np.load(root / "legacy_dev.npy", allow_pickle=False))
    if (
        list(expected.shape) != [count, 3]
        or legacy.shape != (2, count, 3)
        or [worker.comparison(expected, item, protocol) for item in legacy] != integrity["legacy"]
    ):
        raise ValueError("Incorrect legacy drift")

    for name in plan["generation"]:
        scores = np.load(root / (name + "_dev.npy"), allow_pickle=False)
        epochs = cfg["epochs"] if name not in {"base", "ce"} else 1
        if (
            scores.shape != ((count, 3) if name in {"base", "ce"} else (epochs, count, 3))
            or scores.dtype != np.float32
            or not np.isfinite(scores).all()
            or (scores[..., :2] > 0).any()
        ):
            raise ValueError("Invalid validation scores")
        stats = [
            worker.base.metrics(torch.from_numpy(v), cfg["beta"])
            for v in scores.reshape(epochs, count, 3)
        ]
        if name == "base":
            if worker.comparison(expected, torch.from_numpy(scores), protocol) != integrity["base"]:
                raise ValueError("Changed reference")
            check_metrics(stats[0], report["base"])
            continue
        record = report["arms"][name]
        if name == "ce":
            if record["from_history"] != prior["ce_history"] or record["retrained"] is not False:
                raise ValueError("Changed training history")
            worker.ce_check(
                torch.from_numpy(scores), prior["ce_history"][-1]["dev"], cfg["beta"], protocol
            )
        else:
            swaps = plan["training_pairs"] // 2 if name == "shuffled" else 0
            if (
                len(record["train"]) != epochs
                or not all(0 <= v < math.inf for v in record["train"])
                or record["coverage"] != routes
                or record["swaps"] != [swaps] * epochs
                or not 0 <= record["replay"] <= cfg["checkpoint_parity"]
                or record["seconds"] <= 0
                or (
                    require_cuda
                    and (record["peak_bytes"] <= 0 or record["seconds"] >= report["seconds"])
                )
            ):
                raise ValueError("Invalid arm training record")
        for actual, target in zip(stats, record["validation"], strict=True):
            check_metrics(actual, target)


def replay(root, report):
    config_path = data.qd.TOKENIZER / "config.json"
    if data.qd.vocabulary_pins()["config.json"] != ps.digest(config_path):
        raise ValueError("Unrecognized action decoder")
    layers = json.loads(config_path.read_bytes())["text_config"]["layer_types"]
    targets = PLAN["adapter"]["targets"]
    paths = [f"{i}.{name}" for i, kind in enumerate(layers) for name in targets[kind]]
    routes = len(paths)

    verify_dev(root, report, PLAN, run.failure(), run.SPEC, routes)
    for name in PLAN["arms"]:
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
            outputs = original.decode_records(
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
    arms = {name: original.aggregate(cases) for name, cases in predictions.items()}
    primary = RULE["primary"][0]
    effects = {
        name: original.compare(predictions[primary], values, RULE["draws"], RULE["seed"])
        for name, values in predictions.items()
        if name != primary
    }
    history = {
        name: original.compare(
            predictions[name + ".full"], predictions[name + ".last"], RULE["draws"], RULE["seed"]
        )
        for name in PLAN["generation"]
    }
    decision = original.gate(arms, effects)
    ps.write_json(
        RESULT,
        {
            "predictions": lock,
            "promotion": False,
            "scope": run.SPEC["scope"],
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
