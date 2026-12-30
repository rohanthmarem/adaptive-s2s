import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts import v6_deep_voice_score as earlier
from scripts import v6_gated_score as base
from scripts import v6_perceived_voice_reader as fit
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

ref = base.ref
pool = fit.pool
PLAN = pool.PLAN
PRIMARY = PLAN["primary"]
RULE = json.loads(pool.SPEC.read_bytes())["evidence"]


def conditions():
    return [
        f"{arm}.{history}" for arm in fit.ARMS for history in fit.CFG["names"]
    ] + PLAN["controls"]


def comparisons():
    return [
        k
        for k in conditions()
        if k != PRIMARY and (k.startswith("contrast.") or k.endswith(".self"))
    ]


def require(panel):
    names = conditions()
    if (
        len(names) != len(set(names))
        or set(panel) != set(names)
        or any(set(d) != set(fit.DOMAINS) for d in panel.values())
    ):
        raise ValueError("Incomplete listener evidence")


def gates(rows):
    rule = RULE["upgrade"]
    if (
        set(rows) != set(comparisons())
        or PRIMARY != "contrast.self"
        or RULE["primary"] != "single"
        or RULE["deploy"]
        or RULE["size_only_claim"]
        or ref.PLAN["repeats"] != 10000
        or RULE["conditional_claim_after_pass"]["upper_ci95_vs_individual_below"] != 0
        or RULE["depth_claim_after_pass"]["upper_ci95_vs_earlier_below"] != 0
    ):
        raise ValueError("Changed comparison design")
    supported = {k: earlier.supported(v) for k, v in rows.items()}
    reference = rows["late.self"]
    overall = reference["equal_domain"]
    gains = overall["majority_accuracy"]["delta"]
    if not np.isfinite(gains):
        raise ValueError("Missing accuracy evidence")
    material = bool(overall["listener_ce"]["delta"] <= rule["mean_ce_vs_late_at_most"])
    retained = bool(gains >= rule["majority_accuracy_vs_late_at_least"])
    wins = sum(int(reference[d]["listener_ce"]["delta"] < 0) for d in fit.DOMAINS)
    passed = (
        material
        and retained
        and wins >= rule["minimum_domains_better_than_late"]
        and all(supported[k] for k in rule["upper_ci95_ce_below_zero_against"])
    )
    return {
        "passed": passed,
        "material": material,
        "majority_retained": retained,
        "wins": wins,
        "supported": supported,
        "depth": passed and supported["earlier.self"],
        "conditional": passed and supported["individual.self"],
        "causal_size": False,
        "deploy": False,
    }


def controls(parts, record):
    prior = committed(pool.old.PRED)
    if (
        record["baseline"] != pool.sha(pool.old.PRED)
        or record["trajectory"] != prior["trajectory"]
    ):
        raise ValueError("Different source recordings")
    for name, domain, values in earlier.methods(parts, prior):
        if name in PLAN["controls"]:
            yield name, domain, values


def methods(parts, record):
    for arm in fit.ARMS:
        for domain in fit.DOMAINS:
            z = base.load(fit.path_for(arm, domain), record["arrays"][arm][domain])
            for name, values in zip(fit.CFG["names"], z.swapaxes(0, 1), strict=True):
                yield f"{arm}.{name}", domain, values
    yield from controls(parts, record)


def evaluate(by_method, checks, samples, original):
    require(by_method)
    require(checks)
    scores = {key: ref.metrics.summarize(values) for key, values in by_method.items()}
    for name in (*PLAN["controls"], "late.self"):
        if (
            scores[name] != original["scores"][name]
            or checks[name] != original["stress"][name]
        ):
            raise ValueError(f"Prior listener result changed for {name}")
    primary = by_method[PRIMARY]
    contrasts = {
        key: ref.metrics.contrasts(primary, by_method[key], samples)
        for key in comparisons()
    }
    return {
        "gate": gates(contrasts),
        "scores": scores,
        "stress": checks,
        "contrasts": contrasts,
    }


def score():
    fit.design()
    record = committed(pool.PRED)
    parts = fit.prior.src.prior.panel(False)
    if fit.predictions(parts) != record:
        raise ValueError("Failed label-free replay")
    prior = committed(pool.old.OUT)
    if prior["packet"] != pool.sha(pool.old.PRED) or prior["reader"] != pool.sha(
        Path("scripts/v6_deep_voice_score.py")
    ):
        raise ValueError("Unverified prior listener result")
    pops, _ = ref.metrics.depth.populations()
    rng = np.random.default_rng(ref.PLAN["seed"])
    samples = {}
    for d in fit.DOMAINS:
        if not np.array_equal(pops[d].actors.astype(str), parts[d]["actors"]):
            raise ValueError("Listener and speaker rows do not match")
        samples[d] = ref.metrics.Resample(pops[d].actors, rng, ref.PLAN["repeats"])
    panels = {"single": {}, "ensemble": {}}
    audits = {mode: {} for mode in panels}
    for k, d, values in methods(parts, record):
        if d in panels["single"].get(k, {}):
            raise ValueError("Two predictions for the same comparison")
        result = base.earlier.reduce_both(d, pops[d], parts[d]["self"], values)
        for mode, (points, checks) in result.items():
            panels[mode].setdefault(k, {})[d] = points
            audits[mode].setdefault(k, {})[d] = checks
    results = {
        mode: evaluate(points, audits[mode], samples, prior[mode])
        for mode, points in panels.items()
    }
    return results | {
        "primary": PRIMARY,
        "exploratory": True,
        "plan": pool.sha(pool.SPEC),
        "reader": pool.sha(Path("scripts/v6_perceived_voice_score.py")),
        "tests": pool.sha(Path("tests/test_v6_perceived_voice_score.py")),
        "packet": pool.sha(pool.PRED),
        "prior": pool.sha(pool.old.OUT),
        "support": record["trajectory"],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    result = score()
    if args.verify:
        if committed(pool.OUT) != result:
            raise ValueError("Listener result changed")
    else:
        write_once(pool.OUT, result)
    print(result["single"]["gate"], digest(pool.OUT), flush=True)
