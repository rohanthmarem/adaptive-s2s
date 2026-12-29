import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import v6_listener_attention as fit
from scripts import v6_speaker_views_score as prior
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

frames = fit.frames
pool = frames.pool
bank = frames.bank
ref = prior.ref
PLAN = frames.PLAN


def gates(rows):
    rule = PLAN["claims"]
    expected = rule["lower_95_vs"] + rule["challenge_comparisons"]
    if set(rows) != set(expected) or set(expected) != set(PLAN["comparators"]):
        raise ValueError("Missing comparison")
    for conditions in rows.values():
        if set(conditions) != {*bank.DOMAINS, "equal_domain"}:
            raise ValueError("Missing evaluation domain")
        for domain in conditions.values():
            metric = domain["listener_ce"]
            lo, hi = metric["ci"]
            if (
                not np.isfinite([lo, metric["delta"], hi]).all()
                or not lo <= metric["delta"] <= hi
                or metric["valid"] != ref.PLAN["repeats"]
            ):
                raise ValueError("Incomplete speaker comparison")
    mean = {k: v["equal_domain"]["listener_ce"] for k, v in rows.items()}
    supported = {k: r["ci"][1] < 0 for k, r in mean.items()}
    material = {k: mean[k]["delta"] <= -rule["material_gain"] for k in rule["material_gain_vs"]}
    wins = {
        k: sum(rows[k][d]["listener_ce"]["delta"] < 0 for d in bank.DOMAINS)
        for k in rule["wins_vs_small"]
    }
    incremental = mean["wide_delta.self"]["delta"] <= -rule["min_gain_vs_wide_delta"]
    return {
        "passed": all(supported[k] for k in rule["lower_95_vs"])
        and all(material.values())
        and incremental
        and min(wins.values()) >= rule["wins_required"],
        "material": material,
        "incremental": incremental,
        "wins": wins,
        "supported": supported,
        "attention": supported["uniform.self"] and supported["random.self"],
        "layers": supported["no_wave.self"] and supported["no_wide.self"],
        "history": supported["wide.foreign"] and supported["wide.empty"],
    }


def matrix(path, row):
    if row["sha"] != digest(path):
        raise ValueError("Changed prediction file")
    with np.load(path, allow_pickle=False) as archive:
        z = archive["logits"]
    if (
        list(z.shape) != row["shape"]
        or z.dtype != np.float32
        or not np.isfinite(z).all()
        or z.ndim != 5
        or z.shape[:2] != (len(fit.SEEDS), len(fit.NAMES))
        or z.shape[-1] != 8
    ):
        raise ValueError("Unexpected calibrated logits")
    return z


def methods(parts, primary):
    baseline = committed(pool.PRED)
    if (
        primary["trajectory"] != baseline["trajectory"]
        or primary["reference"] != pool.sha(pool.PRED)
        or fit.NAMES != prior.fit.CFG["names"]
        or fit.SEEDS != prior.fit.SEEDS
    ):
        raise ValueError("Mismatched frozen listener comparisons")
    for d in bank.DOMAINS:
        for arm in PLAN["arms"]:
            packet = matrix(fit.path_for(arm, d), primary["arrays"][arm][d])
            for name, values in zip(fit.NAMES, packet.swapaxes(0, 1), strict=True):
                yield arm + "." + name, d, values
        old = matrix(prior.fit.path_for("wide", d), baseline["arrays"]["wide"][d])
        yield "views_wide.self", d, old[:, fit.NAMES.index("self")]
    yield from prior.controls(parts, primary)


def evaluate(raw, stress, bootstrap):
    primary = raw[PLAN["primary"] + ".self"]
    rows = {key: ref.metrics.contrasts(primary, raw[key], bootstrap) for key in PLAN["comparators"]}
    return {
        "scores": {key: ref.metrics.summarize(v) for key, v in raw.items()},
        "stress": stress,
        "contrasts": rows,
        "gate": gates(rows),
    }


def score():
    parts = fit.src.prior.panel(False)
    record = committed(frames.PRED)
    if fit.predictions(parts) != record:
        raise ValueError("Replayed listener predictions differ")
    pops, _ = ref.metrics.depth.populations()
    for domain in bank.DOMAINS:
        if not np.array_equal(pops[domain].actors.astype(str), parts[domain]["actors"]):
            raise ValueError("Inconsistent test actor ordering")
    rng = np.random.default_rng(ref.PLAN["seed"])
    bootstrap = {
        d: ref.metrics.Resample(pops[d].actors, rng, ref.PLAN["repeats"]) for d in bank.DOMAINS
    }
    raw = {"single": {}, "ensemble": {}}
    stress = {k: {} for k in raw}
    for key, d, values in methods(parts, record):
        reductions = prior.reduce_both(d, pops[d], parts[d]["self"], values)
        for kind, (outcomes, checks) in reductions.items():
            raw[kind].setdefault(key, {})[d] = outcomes
            stress[kind].setdefault(key, {})[d] = checks
    result = {k: evaluate(raw[k], stress[k], bootstrap) for k in raw}
    for path, names in (
        (bank.OUT, ("guided_medium232", "wide_delta", "adapted_fused")),
        (pool.previous.OUT, ("continued_delta",)),
    ):
        original = committed(path)
        for name in names:
            key = name + ".self"
            for field in ("scores", "stress"):
                if result["single"][field][key] != original[field][key]:
                    raise ValueError("Historical control score changed")
    historic = committed(pool.OUT)
    for kind in ("single", "ensemble"):
        for field in ("scores", "stress"):
            if result[kind][field]["views_wide.self"] != historic[kind][field]["wide.self"]:
                raise ValueError("Speaker listener comparison failed to replay")
    return result | {
        "plan": frames.sha(frames.SPEC),
        "exploratory": True,
        "primary": PLAN["primary"] + ".self",
        "packet": frames.sha(frames.PRED),
        "reader": pool.sha(Path(__file__)),
        "prior": [pool.sha(p) for p in (pool.OUT, bank.OUT, pool.previous.OUT, ref.OUT)],
        "reducers": pool.sha(Path(prior.__file__)),
        "support": record["trajectory"],
    }


def main(verify):
    report = score()
    if verify:
        if committed(frames.OUT) != report:
            raise ValueError("Different listener scores")
    else:
        write_once(frames.OUT, report)
    print(report["single"]["gate"], digest(frames.OUT), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", action="store_true")
    torch.set_num_threads(1)
    main(cli.parse_args().verify)
