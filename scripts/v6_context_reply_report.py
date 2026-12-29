import argparse

import numpy as np
import torch

from scripts import run_v6_context_reply as job
from scripts import v6_context_reply_gpu as worker
from scripts import v6_prosem as ps
from scripts import v6_prosem_audio as audio
from scripts import v6_reply_lora_report as tuned
from scripts import v6_reply_metrics as metrics
from scripts import v6_reply_report as prior
from scripts.v6_translate_report import invariant, translations


def gate(arms, effects):
    protocol = job.PLAN["evaluation"]
    rule = protocol["conditions"]
    focus = arms["wide"]
    checks = {}
    controls = rule["targets"]
    comparators = protocol["bigger_claim_requires_previous_and_same_conditions_versus"]
    for arm in controls + comparators:
        trial = effects[arm]["primary"]
        conditions = {}
        for key in ("both", "free"):
            m = trial[key]
            conditions[key] = m["delta"] >= rule[key + "_delta"] and m["interval"][0] > 0
            wins = sum(row[key] > arms[arm]["script"][k][key] for k, row in focus["script"].items())
            conditions[key + "_scripts"] = wins >= rule["improved_scenarios_minimum"]
        checks[arm] = conditions
    passed = all(all(checks[k].values()) for k in controls)
    return {
        "checks": checks,
        "passed": passed,
        "larger": passed and all(all(checks[k].values()) for k in comparators),
        "confirmatory": False,
        "promote": False,
    }


def audit(record):
    signal = record["wiring"]
    old = record["original"]
    lock = job.PLAN["optimization"]["wiring"]
    if (
        signal["pairs"] != lock["pairs"]
        or signal["steps"] != lock["steps"]
        or not signal["start_and_disabled_exact"]
        or not signal["checked_training_slots"] > 0
        or not 0 <= signal["final"] < signal["initial"] < np.inf
        or old["identical"] != job.PLAN["evaluation"]["reused_clips"]
        or not 0 <= old["error"] <= 1e-5
        or len(record["targets"]) != 96
        or len(set(record["targets"])) != 96
        or set(record["unchanged"]) != {"speech", "decoder"}
        or any(
            len(d) != 64 or any(c not in "0123456789abcdef" for c in d)
            for d in record["unchanged"].values()
        )
    ):
        raise ValueError("Failed model, wiring or unchanged parent checks")


def projection_check(record):
    audit(record)
    arms = record["arms"]
    if (
        set(arms) != set(job.PLAN["training"])
        or record["layout"] != (["linear_attention"] * 3 + ["full_attention"]) * 6
    ):
        raise ValueError("Incorrect model architecture or training arms")
    checkpoint = torch.load(job.checkpoint(), map_location="cpu", weights_only=True)
    anchor = worker.tuning.TimedBridge.restore(checkpoint["bridge"])
    if list(record["targets"]) != list(checkpoint["adapters"]["names"]):
        raise ValueError("Unexpected LoRA targets")
    for name, detail in arms.items():
        bridge = worker.restore(anchor, job.folder(record["job"]) / (name + ".pt"))
        if (
            detail["parameters"] != sum(p.numel() for p in bridge.adjust.parameters())
            or detail["parameters"] != 127168
            or not torch.count_nonzero(bridge.adjust[-2].weight)
            or not 0 < detail["seconds"] < record["seconds"]
            or detail["peak_bytes"] <= 0
        ):
            raise ValueError("Changed correction size, empty output or missing runtime")


def checked(run):
    record = job.outputs(run)
    names = worker.output_names(job.PLAN)
    expected = {key + ".npz" for key in names}
    expected.update(key + ext for key in worker.FAMILIES for ext in (".pt", "_dev.npy"))
    if set(record["outputs"]) != expected:
        raise ValueError("Missing or extra prediction artifacts")
    projection_check(record)
    folder = job.folder(run)
    stamp = job.base.scale.base()
    language = prior.language(stamp, "language")
    panel = job.base.scale.corpus.PLAN
    for key in names:
        name = key + ".npz"
        data = audio.load(folder / name, record["outputs"][name])
        prior.validate(
            data,
            panel["cohort"]["test"]["clips"],
            len(panel["labels"]),
            prior.PAD,
            stamp["stops"],
            panel["decoding"]["max_new_tokens"],
        )
        if key in worker.FAMILIES:
            info = record["arms"][key]
            prior.verify_fit(
                folder / (key + "_dev.npy"), info, "shuffled" if key == "random" else "paired"
            )
        elif key == "text":
            symbols = language["text"]
            invariant(data, np.unique(symbols, axis=0, return_inverse=True)[1].reshape(-1))
    return record | {"design": ps.committed(job.slots.DESIGN)}


def freeze(run):
    if job.PREDICTIONS.exists():
        raise FileExistsError("Predictions already locked")
    record = checked(run)
    ps.write_json(job.PREDICTIONS, record)
    print("verified", record["job"], len(record["outputs"]), len(record["targets"]))


def details(record):
    stamp = job.base.scale.base()
    root = job.folder(record["job"])
    folder, earlier, _ = tuned.reference("small", stamp)
    untuned = audio.load(folder / "text.npz", earlier["outputs"]["text.npz"])["logp"]
    tokenizer, panel, counts, levels = prior.held_panel(stamp)

    def output(name):
        key = name + ".npz"
        return audio.load(root / key, record["outputs"][key])

    scores = {}
    for name in worker.output_names(job.PLAN):
        data = output(name)
        texts, limits = translations(data, tokenizer.decode, stamp["stops"])
        logits = output("text")["logp"]
        score = metrics.grade(panel, texts, data["logp"], logits, counts, levels)
        score["unique"]["at_limit"] = int(sum(limits))
        if name == "text" and any(
            row["both"] or row["direction"] or row["free"] or not row["same"]
            for row in score["primary"]
        ):
            raise ValueError("Matched plain-text prompts changed")
        scores[name] = score
    frozen = job.base.read("small")
    old = job.base.result("small", frozen["job"])
    scores["small"] = tuned.grade(
        old, frozen, "paired", untuned, panel, tokenizer, counts, levels, stamp["stops"]
    )
    off = output("off")
    legacy = audio.load(old / "paired.npz", frozen["outputs"]["paired.npz"])
    matches = {}
    previous, _ = translations(off, tokenizer.decode, stamp["stops"])
    for name, data in {
        "historical_small": legacy,
        "wide": output("wide"),
        "permuted": output("permuted"),
    }.items():
        decoded, _ = translations(data, tokenizer.decode, stamp["stops"])
        equal = np.all(off["generated"] == data["generated"], axis=1) & (
            off["lengths"] == data["lengths"]
        )
        matches[name] = {
            "identical_tokens": int(np.count_nonzero(equal)),
            "identical_text": sum(a == b for a, b in zip(previous, decoded, strict=True)),
            "max_logp_change": float(np.abs(off["logp"] - data["logp"]).max()),
            "clips": len(previous),
        }
    return scores, matches


def score():
    lock = ps.committed(job.PREDICTIONS)
    record = ps.checked(job.PREDICTIONS, lock)
    if checked(record["job"]) != record:
        raise ValueError("Predictions differ from locked context trial")
    earlier = job.base.receipt("small", "test")
    reference = ps.checked(earlier, ps.committed(earlier))
    if (
        reference["lock"] != ps.committed(job.base.receipt("small", "predictions"))
        or metrics.CONFIG["seed"] != 2684
        or metrics.CONFIG["draws"] != 10000
    ):
        raise ValueError("Baseline predictions or comparison changed")
    rows, matches = details(record)
    arms = {k: metrics.aggregate(v) for k, v in rows.items()}
    if arms["small"] != reference["arms"]["paired"]:
        raise ValueError("Previous small control did not reproduce")
    effects = {
        k: {
            part: metrics.compare(rows["wide"][part], v[part]) for part in ("primary", "expressive")
        }
        for k, v in rows.items()
        if k != "wide"
    }
    return {
        "lock": lock,
        "design": record["design"],
        "reference": ps.digest(earlier),
        "status": job.PLAN["status"],
        "arms": arms,
        "versus_off": matches,
        "effects": effects,
        "gate": gate(arms, effects),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", metavar="JOB")
    group.add_argument("--score", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        freeze(args.freeze)
    else:
        data = score()
        if args.verify:
            if ps.checked(job.RESULTS, ps.committed(job.RESULTS)) != data:
                raise ValueError("Changed reply scores")
        else:
            ps.write_json(job.RESULTS, data)
        for name, summary in data["arms"].items():
            print(name, summary["primary"]["both"], summary["primary"]["free"])
        print(data["gate"])
