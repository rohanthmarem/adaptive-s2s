import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import v6_chunk_listener as study
from scripts import v6_innovation_listener_score as prior
from scripts import v6_reference_score as ref
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed


def criteria(rows, cfg):
    threshold = cfg["gate"]
    domains = [*cfg["domains"], "equal_domain"]
    if set(rows) != set(cfg["controls"]) or cfg["primary"] != "adapted_fused.self":
        raise ValueError("Missing comparison")
    for values in rows.values():
        if set(values) != set(domains):
            raise ValueError("Incomplete domain scores")
        for d in domains:
            result = values[d]["listener_ce"]
            lo, hi = result["ci"]
            if (
                not np.isfinite([lo, hi, result["delta"]]).all()
                or not lo <= result["delta"] <= hi
                or result["valid"] != ref.PLAN["repeats"]
            ):
                raise ValueError("Invalid resampling or interval")
    small = rows["guided_medium232.self"]
    return {
        "minimum_gain": small["equal_domain"]["listener_ce"]["delta"]
        <= -threshold["minimum_improvement_over_10M"],
        "domains": sum(small[d]["listener_ce"]["delta"] < 0 for d in cfg["domains"]) >= 2,
        **{
            arm: rows[arm]["equal_domain"]["listener_ce"]["ci"][1] < 0
            for arm in threshold["positive_lower_95_vs"]
        },
    }


def compare(raw, pop, cfg):
    rng = np.random.default_rng(ref.PLAN["seed"])
    resamples = {
        d: ref.metrics.Resample(pop[d].actors, rng, ref.PLAN["repeats"]) for d in cfg["domains"]
    }
    main = raw[cfg["primary"]]
    comparisons = {key: ref.metrics.contrasts(main, raw[key], resamples) for key in cfg["controls"]}
    details = {
        "adaptation_alone": ref.metrics.contrasts(
            raw["adapted.self"], raw["converted.self"], resamples
        )
    }
    for branch in study.bank.ARMS:
        for kind in ("baseline", "foreign", "empty", "repeated_current"):
            details[f"{branch}_self_minus_{kind}"] = ref.metrics.contrasts(
                raw[f"{branch}.self"], raw[f"{branch}.{kind}"], resamples
            )
    return comparisons, details


def score():
    cfg = study.protocol()
    parts = study.src.prior.panel(False)
    pin = committed(study.bank.PRED)
    if study.predictions(parts) != pin:
        raise ValueError("Cannot replay acoustic readouts")
    before = committed(study.previous.PRED)
    fixed = committed(ref.PRED)
    if (
        study.previous.predictions(parts) != before
        or ref.predictions(parts) != fixed
        or not pin["trajectory"] == before["trajectory"] == fixed["trajectory"]
    ):
        raise ValueError("Changed reference histories or arms")
    controls = {
        "guided_medium232": (fixed, ref.path_for),
        "wide": (fixed, ref.path_for),
        "wide_delta": (before, study.previous.scores_path),
    }
    sources = controls | {a: (pin, study.scores_path) for a in study.bank.ARMS}
    populations, _ = ref.metrics.depth.populations()
    raw = {}
    stress = {}
    for d in cfg["domains"]:
        actors = populations[d].actors.astype(str)
        if not np.array_equal(actors, parts[d]["actors"]):
            raise ValueError("Different speaker distribution")
        history = parts[d]["self"]
        for arm, (record, location) in sources.items():
            logits = prior.read(location(arm, d), record["arrays"][arm][d], history)
            for kind, block in zip(ref.CONDITIONS, logits.swapaxes(0, 1), strict=True):
                values, views = ref.reduce_predictions(d, populations[d], history, block)
                label = f"{arm}.{kind}"
                raw.setdefault(label, {})[d] = values
                stress.setdefault(label, {})[d] = views
    scores = {k: ref.metrics.summarize(x) for k, x in raw.items()}
    previous = committed(study.previous.OUT)
    for arm in controls:
        for kind in ref.CONDITIONS:
            label = f"{arm}.{kind}"
            if (
                scores[label] != previous["scores"][label]
                or stress[label] != previous["stress"][label]
            ):
                raise ValueError("Stored result did not reproduce")
    comparisons, details = compare(raw, populations, cfg)
    checks = criteria(comparisons, cfg)
    return {
        "plan": sha(study.job.PLAN),
        "reader": sha(Path("scripts/v6_chunk_score.py")),
        "packet": sha(study.bank.PRED),
        "reference": sha(study.previous.OUT),
        "exploratory": True,
        "primary": cfg["primary"],
        "support": pin["trajectory"],
        "scores": scores,
        "stress": stress,
        "comparisons": comparisons,
        "diagnostics": details,
        "criteria": checks,
        "passed": all(checks.values()),
    }


def publish(result, verify):
    if verify:
        if result != committed(study.bank.OUT):
            raise ValueError("Different paired score")
    else:
        write_once(study.bank.OUT, result)
    return digest(study.bank.OUT)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    result = score()
    print(result["criteria"], publish(result, args.verify))
