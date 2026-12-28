import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import v6_innovation_listener as study
from scripts import v6_reference_score as ref
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed


def criteria(rows, plan):
    checks = plan["checks"]
    primary = plan["parent"]
    small = checks["smaller"]
    if (
        set(rows) != set(primary["controls"])
        or checks["minimum_ce_gain"] != primary["minimum_improvement_small"]
    ):
        raise ValueError("Wrong comparison set or listener threshold")
    gains = {}
    for arm, v in rows.items():
        result = v["equal_domain"]["listener_ce"]
        lo, hi = result["ci"]
        delta = result["delta"]
        if (
            result["valid"] != ref.PLAN["repeats"]
            or not np.isfinite([lo, hi, delta]).all()
            or not lo <= delta <= hi
        ):
            raise ValueError("Invalid paired confidence interval")
        gains[arm] = result
    return {
        "small_margin": gains[small]["delta"] <= -checks["minimum_ce_gain"],
        "small_interval": gains[small]["ci"][1] < 0,
        "capacity_intervals": all(gains[arm]["ci"][1] < 0 for arm in checks["width_controls"]),
    }


def read(path, record, history):
    if digest(path) != record["sha"]:
        raise ValueError("Changed prediction archive")
    with np.load(path, allow_pickle=False) as packet:
        values = packet["logits"]
    if (
        values.dtype != np.float32
        or list(values.shape) != record["shape"]
        or len(values) != len(ref.fit.CFG["seeds"])
    ):
        raise ValueError("Different training seeds or prediction shape")
    for scores in values:
        ref.check_predictions(scores, history)
    return values


def comparisons(raw, pop, plan):
    rng = np.random.default_rng(ref.PLAN["seed"])
    bootstrap = {
        k: ref.metrics.Resample(pop[k].actors, rng, ref.PLAN["repeats"]) for k in ref.DOMAINS
    }
    primary = raw[plan["parent"]["primary"]]

    def contrast(a, b):
        return ref.metrics.contrasts(a, b, bootstrap)

    targets = {k: contrast(primary, raw[k]) for k in plan["parent"]["controls"]}
    ablations = {}
    for parent in ("wide", "continued"):
        ablations[f"{parent}_delta_minus_level"] = contrast(
            raw[parent + "_delta.self"], raw[parent + "_level.self"]
        )
    for arm in study.job.ARMS:
        ablations[arm + "_repeat_minus_baseline"] = contrast(
            raw[arm + ".repeated_current"], raw[arm + ".baseline"]
        )
        ablations[arm + "_self_minus_baseline"] = contrast(
            raw[arm + ".self"], raw[arm + ".baseline"]
        )
    return targets, ablations


def score():
    plan = study.protocol()
    parts = study.src.prior.panel(False)
    pin = committed(study.PRED)
    if study.predictions(parts) != pin:
        raise ValueError("New predictions failed replay")
    prior = committed(ref.PRED)
    if ref.predictions(parts) != prior or pin["trajectory"] != prior["trajectory"]:
        raise ValueError("Reference panel or models changed")
    pop, _ = ref.metrics.depth.populations()
    raw = {}
    stress = {}
    for d in ref.DOMAINS:
        if not np.array_equal(pop[d].actors.astype(str), parts[d]["actors"]):
            raise ValueError("Different speakers or order")
        history = parts[d]["self"]
        for arm in [*study.job.ARMS, *plan["stored_controls"]]:
            new = arm in study.job.ARMS
            path = (study.scores_path if new else ref.path_for)(arm, d)
            logits = read(path, (pin if new else prior)["arrays"][arm][d], history)
            for name, block in zip(ref.CONDITIONS, logits.swapaxes(0, 1), strict=True):
                tag = f"{arm}.{name}"
                stats, views = ref.reduce_predictions(d, pop[d], history, block)
                raw.setdefault(tag, {})[d] = stats
                stress.setdefault(tag, {})[d] = views
    scores = {k: ref.metrics.summarize(v) for k, v in raw.items()}
    original = committed(ref.OUT)
    for arm in plan["stored_controls"]:
        for name in ref.CONDITIONS:
            tag = f"{arm}.{name}"
            if scores[tag] != original["scores"][tag] or stress[tag] != original["stress"][tag]:
                raise ValueError("Baseline did not reproduce")
    controls, diagnostic = comparisons(raw, pop, plan)
    checks = criteria(controls, plan)
    return {
        "plan": digest(study.PLAN),
        "reader": sha(Path(__file__)),
        "packet": digest(study.PRED),
        "reference": digest(ref.OUT),
        "support": pin["trajectory"],
        "exploratory": True,
        "primary": plan["parent"]["primary"],
        "scores": scores,
        "stress": stress,
        "comparisons": controls,
        "diagnostics": diagnostic,
        "criteria": checks,
        "passed": all(checks.values()),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    result = score()
    if args.verify:
        if result != committed(study.OUT):
            raise ValueError("Listener results changed")
    else:
        write_once(study.OUT, result)
    print(result["criteria"], digest(study.OUT))
