import argparse

import numpy as np
import torch

from scripts import run_v6_speech_centroids as job
from scripts import v6_prosem as ps
from scripts import v6_prosem_audio as audio
from scripts import v6_reply_lora_report as tuned
from scripts import v6_reply_metrics as metrics
from scripts import v6_reply_report as prior
from scripts import v6_speech_centroids_gpu as worker
from scripts.v6_translate_report import invariant, translations


def gate(arms, effects):
    protocol = job.PLAN["evaluation"]
    rule = protocol["conditions"]
    focus = arms[worker.PRIMARY]
    if (
        set(arms) != set(worker.NAMES)
        or set(effects) != set(arms) - {worker.PRIMARY}
        or any(len(a["script"]) != protocol["scenarios"] for a in arms.values())
        or any(a["script"].keys() != focus["script"].keys() for a in arms.values())
    ):
        raise ValueError("Incomplete centroid controls or scenarios")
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
    quality = {
        key: focus["unique"][key] <= arms["legacy"]["unique"][key] for key in ("empty", "at_limit")
    }
    passed = all(quality.values()) and all(all(checks[k].values()) for k in controls)
    return {
        "checks": checks,
        "quality": quality,
        "passed": passed,
        "larger": passed and all(all(checks[k].values()) for k in comparators),
        "confirmatory": False,
        "promote": False,
    }


def audit(record):
    old = record["original"]
    if (
        old["identical"] != job.PLAN["evaluation"]["reused_clips"]
        or not 0 <= old["error"] <= 1e-5
        or len(record["targets"]) != 96
        or len(set(record["targets"])) != 96
        or set(record["unchanged"]) != {"speech", "decoder"}
        or any(
            len(d) != 64 or any(c not in "0123456789abcdef" for c in d)
            for d in record["unchanged"].values()
        )
        or set(record["arms"]) != set(worker.output_names(job.PLAN))
        or record["layout"] != (["linear_attention"] * 3 + ["full_attention"]) * 6
        or any(
            a["rows"] != worker.rows(key)
            or not 0 < a["seconds"] < record["seconds"]
            or not 0 < a["peak_bytes"] <= 16 * 2**30
            for key, a in record["arms"].items()
        )
    ):
        raise ValueError("Unverified paired speech inference")


def projection_check(record):
    audit(record)
    checkpoint = torch.load(job.checkpoint(), map_location="cpu", weights_only=True)
    if list(record["targets"]) != list(checkpoint["adapters"]["names"]):
        raise ValueError("Unexpected LoRA targets")


def checked(run):
    record = job.outputs(run)
    names = worker.output_names(job.PLAN)
    expected = {key + ".npz" for key in names}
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
            worker.rows(key),
            len(panel["labels"]),
            prior.PAD,
            stamp["stops"],
            panel["decoding"]["max_new_tokens"],
        )
        if key in ("text", "uniform"):
            symbols = language["text"]
            invariant(data, np.unique(symbols, axis=0, return_inverse=True)[1].reshape(-1))
    parent = job.base.read("small")
    earlier = audio.load(
        job.base.result("small", parent["job"]) / "paired.npz", parent["outputs"]["paired.npz"]
    )
    legacy = audio.load(folder / "legacy.npz", record["outputs"]["legacy.npz"])
    replay = worker.context.recheck(legacy, earlier)
    historical = ps.checked(job.origin.PREDICTIONS, ps.committed(job.origin.PREDICTIONS))
    old = job.origin.folder(historical["job"])
    if record["unchanged"] != historical["unchanged"] or record["targets"] != historical["targets"]:
        raise ValueError("The speech bridge or language network differs from the parent study")
    previous = {}
    for current, ancestor in [("text", "text"), ("legacy", "legacy")]:
        expected = audio.load(old / (ancestor + ".npz"), historical["outputs"][ancestor + ".npz"])
        observed = audio.load(folder / (current + ".npz"), record["outputs"][current + ".npz"])
        previous[current] = worker.context.recheck(observed, expected)
    return record | {
        "design": ps.committed(job.DESIGN),
        "legacy_replay": replay,
        "direction_replay": previous,
    }


def freeze(run):
    if job.PREDICTIONS.exists():
        raise FileExistsError("Predictions already locked")
    record = checked(run)
    ps.write_json(job.PREDICTIONS, record)
    print("verified", record["job"], len(record["outputs"]), len(record["targets"]))


READERS = (worker.PRIMARY, "guided_medium232", "mv_wide", "wf_raw")


def decisions(text, bank, targets):
    n = len(text)
    if (
        targets.shape != (n,)
        or targets.dtype != np.int64
        or (targets < 0).any()
        or (targets >= worker.c.TONES).any()
        or not set(READERS).issubset(bank)
        or text.dtype != torch.long
    ):
        raise ValueError("Expected held delivery choices and registered listeners")
    chosen = {}
    for key in READERS:
        q = bank[key]
        worker.c.require_posterior(q, n)
        chosen[key] = q.argmax(1).numpy()
    order = worker.context.permutation(text)
    if not torch.equal(text, text[order]) or torch.any(order == torch.arange(n)):
        raise ValueError("Within-script negative control failed")
    return chosen | {"permuted": chosen[worker.PRIMARY][order.numpy()], "oracle": targets.copy()}


def select(grid, base, chosen):
    size = worker.rows("grid")
    if (
        set(grid) != {"generated", "lengths", "logp"}
        or any(x.ndim == 0 or len(x) != size for x in grid.values())
        or base.ndim != 1
        or not len(base)
        or chosen.shape != base.shape
        or base.dtype != np.int64
        or chosen.dtype != np.int64
        or (base < 0).any()
        or (base >= size).any()
        or (base % worker.c.TONES).any()
        or (chosen < 0).any()
        or (chosen >= worker.c.TONES).any()
    ):
        raise ValueError("Changed script grid or cell assignment")
    return {k: x[base + chosen] for k, x in grid.items()}


def logical(stamp, panel, output):
    language = {k: torch.from_numpy(x).long() for k, x in prior.language(stamp, "language").items()}
    centroids = job.centroids
    table = worker.table(centroids.ROOT, job.slots.source.read(centroids.INPUTS)["table"])
    _, offset = worker.grid(language, table)
    base = offset.numpy()
    held = job.slots.source.read(job.slots.INPUTS)
    bank = audio.load(job.slots.VALUES, held["payload"]["sha"])
    posterior = {k: torch.from_numpy(bank[k]) for k in READERS}
    target = np.array(
        [worker.c.LABELS.index(x["delivery"]) for x in panel["clips"]], dtype=np.int64
    )
    picked = decisions(language["text"], posterior, target)
    grid = output("grid")
    logical = {key: select(grid, base, d) for key, d in picked.items()}
    logical.update({key: output(key) for key in worker.FULL})
    for key in worker.GRIDS:
        if key != "grid":
            logical[key] = select(output(key), base, picked[worker.PRIMARY])
    counts = {
        k: {"correct": int((chosen == target).sum()), "cells": len(np.unique(base + chosen))}
        for k, chosen in picked.items()
    }
    return logical, counts


def details(record):
    stamp = job.base.scale.base()
    root = job.folder(record["job"])
    folder, earlier, _ = tuned.reference("small", stamp)
    untuned = audio.load(folder / "text.npz", earlier["outputs"]["text.npz"])["logp"]
    tokenizer, panel, counts, levels = prior.held_panel(stamp)

    def output(name):
        key = name + ".npz"
        return audio.load(root / key, record["outputs"][key])

    data_by_arm, recognition = logical(stamp, panel, output)
    scores = {}
    for name in worker.NAMES:
        data = data_by_arm[name]
        texts, limits = translations(data, tokenizer.decode, stamp["stops"])
        logits = output("text")["logp"]
        score = metrics.grade(panel, texts, data["logp"], logits, counts, levels)
        score["unique"]["at_limit"] = int(sum(limits))
        if name in ("uniform", "text") and any(
            row["both"] or row["direction"] or row["free"] or not row["same"]
            for row in score["primary"]
        ):
            raise ValueError("Matched plain-text prompts changed")
        scores[name] = score
    frozen = job.base.read("small")
    old = job.base.result("small", frozen["job"])
    historical = tuned.grade(
        old, frozen, "paired", untuned, panel, tokenizer, counts, levels, stamp["stops"]
    )
    off = output("legacy")
    legacy = audio.load(old / "paired.npz", frozen["outputs"]["paired.npz"])
    matches = {}
    previous, _ = translations(off, tokenizer.decode, stamp["stops"])
    for name, data in {
        "historical_small": legacy,
        **{k: v for k, v in data_by_arm.items() if k != "legacy"},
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
    return scores, matches, recognition, metrics.aggregate(historical)


def score():
    lock = ps.committed(job.PREDICTIONS)
    record = ps.checked(job.PREDICTIONS, lock)
    if checked(record["job"]) != record:
        raise ValueError("Predictions differ from locked centroid trial")
    earlier = job.base.receipt("small", "test")
    reference = ps.checked(earlier, ps.committed(earlier))
    if (
        reference["lock"] != ps.committed(job.base.receipt("small", "predictions"))
        or metrics.CONFIG["seed"] != 2684
        or metrics.CONFIG["draws"] != 10000
    ):
        raise ValueError("Baseline predictions or comparison changed")
    rows, matches, recognition, historical = details(record)
    arms = {k: metrics.aggregate(v) for k, v in rows.items()}
    if historical != reference["arms"]["paired"] or any(
        arms["legacy"][part][metric] != historical[part][metric]
        for part in ("primary", "expressive")
        for metric in ("both", "free")
    ):
        raise ValueError("Previous small control did not reproduce")
    if any(arms[k]["primary"]["pairs"] != job.PLAN["evaluation"]["pairs"] for k in worker.NAMES):
        raise ValueError("Different paired evaluation population")
    effects = {
        k: {
            part: metrics.compare(rows[worker.PRIMARY][part], v[part])
            for part in ("primary", "expressive")
        }
        for k, v in rows.items()
        if k != worker.PRIMARY
    }
    return {
        "lock": lock,
        "design": record["design"],
        "reference": ps.digest(earlier),
        "status": job.PLAN["status"],
        "arms": arms,
        "recognition": recognition,
        "versus_legacy": matches,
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
