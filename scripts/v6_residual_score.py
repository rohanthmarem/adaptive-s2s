from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import v6_polyglot_mix as mix
from scripts import v6_polyglot_score as check
from scripts import v6_residual_capture as capture
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

base = capture.base
pool = base.pool
reader = capture.reader
fit = capture.fit
previous = capture.previous
ref = previous.ref
persian = capture.transfer.prior
data = capture.data
listen = capture.listen
RULE = fit.PLAN["evaluation"]
PRIMARY = RULE["primary"]
OLD = fit.PLAN["controls"]["comparison"]
DOMAINS = base.DOMAINS
REPEATS = ref.PLAN["repeats"]


def conditions():
    return (
        [f"{kind}.{key}" for kind in fit.ARMS for key in base.CFG["names"]]
        + list(capture.ABLATIONS)
        + OLD
    )


def comparators():
    return [
        k
        for k in conditions()
        if k != PRIMARY
        and (
            k.endswith(".self")
            or k.startswith(capture.PRIME + ".")
            or k in capture.ABLATIONS
        )
    ]


def gates(rows):
    policy = RULE["passed"]
    if set(rows) != set(comparators()):
        raise ValueError("Missing registered speech controls")
    support = {k: mix.supported(v, DOMAINS, REPEATS) for k, v in rows.items()}
    target = rows[policy["vs"]]
    wins = sum(int(target[d]["listener_ce"]["delta"] < 0) for d in DOMAINS)
    equal = target["equal_domain"]
    material = bool(equal["listener_ce"]["delta"] <= policy["max_delta"])
    majority = bool(equal["majority_accuracy"]["delta"] >= 0)
    passed = (
        material
        and wins >= policy["min_improved_domains"]
        and majority
        and all(support[k] for k in policy["upper_ci_below_zero_against"])
    )
    return {
        "passed": passed,
        "supported": support,
        "wins": wins,
        "material": material,
        "majority_nonnegative": majority,
    }


def audit(scores, stress, prior):
    if any(
        scores[k] != prior["scores"][k] or stress[k] != prior["stress"][k] for k in OLD
    ):
        raise ValueError("Changed historical listener scores or switch rates")


def evaluate(points, stress, samples, prior):
    for panel in (points, stress):
        if set(panel) != set(conditions()) or any(
            set(v) != set(DOMAINS) for v in panel.values()
        ):
            raise ValueError("Incomplete acoustic comparisons")
    outcomes = {k: ref.metrics.summarize(points[k]) for k in conditions()}
    audit(outcomes, stress, prior)
    comparisons = {
        k: ref.metrics.contrasts(points[PRIMARY], points[k], samples)
        for k in comparators()
    }
    return {
        "scores": outcomes,
        "stress": stress,
        "contrasts": comparisons,
        "gate": gates(comparisons),
    }


def read(packet, domain, name):
    path = capture.path_for(domain, name)
    seal = packet["panels"][domain]["arrays"][name]
    if name not in capture.ABLATIONS:
        return previous.load(path, seal)
    if digest(path) != seal["sha"]:
        raise ValueError("Changed intervention")
    with np.load(path, allow_pickle=False) as f:
        z = f["logits"]
        if f.files != ["logits"] or list(z.shape) != seal["shape"]:
            raise ValueError("Wrong intervention axes")
    return z


def methods(parts, record, old):
    for d in DOMAINS:
        for name in fit.ARMS:
            z = read(record, d, name)
            for key, values in zip(base.CFG["names"], z.swapaxes(0, 1), strict=True):
                yield f"{name}.{key}", d, values
        for ablation in capture.ABLATIONS:
            yield ablation, d, read(record, d, ablation)
    for key, d, z in previous.methods(parts, old):
        if key in OLD:
            yield key, d, z


def original(packet):
    parts = base.prior.src.prior.panel(False)
    old = committed(pool.PRED)
    prior = committed(pool.OUT)
    link = {
        "baseline": packet["inputs"][str(pool.PRED)],
        "trajectory": pool.existing.study.ref.inputs(parts)["trajectory"],
    }
    check.check_baseline(
        link,
        old,
        prior,
        reader.sha(Path("scripts/v6_gated_score.py")),
        reader.sha(pool.PRED),
    )
    pops, _ = ref.metrics.depth.populations()
    check.check_support(pops, parts, DOMAINS, RULE | {"domains": len(RULE["domains"])})
    rng = np.random.default_rng(ref.PLAN["seed"])
    samples = {d: ref.metrics.Resample(pops[d].actors, rng, REPEATS) for d in DOMAINS}
    panels = {"single": {}, "ensemble": {}}
    stress = {k: {} for k in panels}
    for key, d, z in methods(parts, packet, old):
        if d in panels["single"].get(key, {}):
            raise ValueError("Duplicate listener prediction")
        results = previous.earlier.reduce_both(d, pops[d], parts[d]["self"], z)
        for mode, (points, checks) in results.items():
            panels[mode].setdefault(key, {})[d] = points
            stress[mode].setdefault(key, {})[d] = checks
    return {
        k: evaluate(points, stress[k], samples, prior[k])
        for k, points in panels.items()
    }


def transfer(packet):
    before = committed(data.RESULT)
    old = committed(data.PRED)
    rule = RULE["transfer"]
    _, entries = data.selected()
    part = data.schedule(entries)
    actors = part["actors"]
    if (
        before["predictions"] != digest(data.PRED)
        or before["code"] != reader.sha(Path("scripts/v6_persian_score.py"))
        or len(entries) != rule["clips"]
        or len(np.unique(actors)) != rule["speakers"]
    ):
        raise ValueError("Different transfer cohort")
    y = np.array([e.label for e in entries], np.int32)
    targets = {}
    for name in [capture.PRIME, *rule["controls"]]:
        if name in fit.ARMS:
            z = listen.legacy.arrange(
                read(packet, "persian", name), base.CFG["names"], len(entries)
            )
        else:
            z = listen.read(name, old["inputs"], old["arrays"][name])
        listen.audit(z, part)
        result = persian.analyze(z[:, listen.legacy.CONTROLS.index("self")], y, actors)
        if name not in fit.ARMS and result[0] != before["models"][name]["self"]:
            raise ValueError("Different Persian baseline metrics")
        targets[name] = result
    primary = targets[capture.PRIME]
    cfg = persian.CFG["uncertainty"]
    weights, rejected = persian.draws(primary[1][:, :, 0], cfg["draws"], cfg["seed"])
    fingerprint = data.fingerprint(weights)
    if fingerprint != before["draw_hash"] or rejected != before["resampled"]:
        raise ValueError("Changed speaker uncertainty draws")
    pairs = {k: persian.compare(primary, targets[k], weights) for k in rule["controls"]}
    return {
        "models": {k: v[0] for k, v in targets.items()},
        "contrasts": pairs,
        "passed": pairs["late"]["interval"][0] > 0,
        "draw_hash": fingerprint,
        "clips": len(entries),
        "speakers": len(primary[1]),
        "fit": False,
    }


def score():
    packet = committed(reader.PRED)
    if capture.capture(False) != packet:
        raise ValueError("Failed blind acoustic replay")
    results = original(packet)
    return results | {
        "transfer": transfer(packet),
        "packet": reader.sha(reader.PRED),
        "plan": reader.sha(fit.SPEC),
        "prior": reader.sha(pool.OUT),
        "persian_prior": reader.sha(data.RESULT),
        "primary": PRIMARY,
        "exploratory": True,
        "promotion": False,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    result = score()
    if args.verify:
        if result != committed(capture.RESULT):
            raise ValueError("Changed listener evaluation")
    else:
        write_once(capture.RESULT, result)
    print(result["single"]["gate"], digest(capture.RESULT), flush=True)
