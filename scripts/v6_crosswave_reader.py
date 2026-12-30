from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np

from scripts import v6_crosswave_bank as bank
from scripts.v6_cache import digest, save
from scripts.v6_crosswave_portable import FIT, PRED
from scripts.v6_prosem import committed as pin
from scripts.v6_rav_ratings_data import committed

PLAN = json.loads(bank.SPEC.read_bytes())
CONFIG = PLAN["readout"]
ARMS = CONFIG["arms"]
RANK = 192
NAMES = ("self", "foreign", "empty", "repeated_current")
SHIFT = "cross.shuffled"
SOURCE = Path("scripts/v6_crosswave_reader.py")
OLD = bank.SPEC.with_name("wf_readout_fit.json")


def join(values, arm):
    if arm not in ARMS or set(values) != set(bank.NAMES):
        raise ValueError("Incomplete wave inputs")
    count = len(values["small"])
    if not count or any(
        type(x) is not np.ndarray
        or x.shape != (count, RANK)
        or x.dtype != np.float32
        or not np.isfinite(x).all()
        for x in values.values()
    ):
        raise ValueError("Changed projection budget")
    return np.concatenate([values[k] for k in CONFIG["views"] + ARMS[arm]], axis=1)


def permutation(actors):
    actors = np.asarray(actors)
    if (
        actors.ndim != 1
        or not len(actors)
        or actors.dtype.kind not in "iuU"
        or (actors.dtype.kind == "U" and np.any(actors == ""))
    ):
        raise ValueError("Missing speaker partition")
    indices = np.arange(len(actors))
    singletons = 0
    for key in np.unique(actors):
        positions = np.flatnonzero(actors == key)
        indices[positions] = np.roll(positions, 1)
        singletons += int(len(positions) == 1)
    return indices, singletons


def shifted(values, donors):
    result = values.copy()
    start = len(bank.SHARED) * RANK
    result[:, start:] = values[donors, start:]
    return result


def shuffled_logits(model, values, histories, donors, alpha, reference):
    import torch

    with torch.inference_mode():
        current = torch.from_numpy(shifted(values, donors))
        return np.stack(
            [
                (
                    model(current, torch.from_numpy(reference(values, h)))[0] * alpha
                ).numpy()
                for h in histories
            ]
        )


def _project(base, rows, basis):
    powers = base.CFG["exponents"]
    mapped = [{} for _ in powers]
    for expected, (key, x) in zip(bank.NAMES, rows, strict=True):
        if key != expected:
            raise ValueError("Unexpected acoustic view order")
        fit = basis(key, x)
        for dest, power in zip(mapped, powers, strict=True):
            dest[key] = base.pca.reduce(fit, x, power)
        del x
    return mapped


def project_training(base, rows, train, stamp, previous, build):
    bases, records = {}, {}

    def fit(key, x):
        shared = key in bank.SHARED
        path = (base.pool.ROOT if shared else bank.ROOT) / "pca" / f"{key}.npz"
        meta = (stamp["earlier"] if shared else stamp) | {"view": key}
        bases[key], records[key] = base.pca.basis(
            path, x, train, meta, build and not shared, RANK
        )
        if shared and records[key] != previous[key]:
            raise ValueError("Changed anchor projection")
        return bases[key]

    mapped = _project(base, rows, fit)
    return bases, records, mapped


def transform(base, rows, bases):
    if set(bases) != set(bank.NAMES):
        raise ValueError("Incomplete training bases")
    return _project(base, rows, lambda key, x: bases[key])


def checkpoint(arm, index, seed):
    return bank.ROOT / "heads" / f"{arm}.{index}.{seed}.npz"


def restore(prior, arm, index, seed, stamp, cfg, training=None):
    path = checkpoint(arm, index, seed)
    meta = stamp | {
        "arm": arm,
        "views": CONFIG["views"] + ARMS[arm],
        "power": cfg["exponents"][index],
        "seed": seed,
    }
    if (
        training is not None
        and not path.exists()
        and not path.with_suffix(".json").exists()
    ):
        prior.learn(training, seed, path, meta, cfg)
    model, info = prior.restore(path, meta, cfg)
    return model, info | {"seed": seed, "file": digest(path)}


def calibrate(base, arm, mapped, raw, stamp, build):
    trials = []
    for index, values in enumerate(mapped):
        dataset = base.prior.prepare(join(values, arm), raw)
        cases = []
        for seed in base.SEEDS:
            model, info = restore(
                base.prior,
                arm,
                index,
                seed,
                stamp,
                base.CFG,
                dataset if build else None,
            )
            base.prior.audit(model, dataset, info)
            cases.append(info)
        trials.append(cases)
    return {"cases": trials, "selected": base.prior.select(trials)}


def inputs():
    paths = [
        bank.SPEC,
        bank.FEATURES,
        SOURCE,
        Path("scripts/v6_gated_lineage.py"),
        OLD,
        *bank.SOURCES,
    ]
    pins = {str(p): pin(p) for p in paths}
    if committed(bank.SPEC) != PLAN or pins[str(OLD)] != PLAN["pins"][OLD.name]:
        raise ValueError("Different benchmark lineage")
    return pins


def verify_fit():
    record = committed(FIT)
    stamp = record["metadata"]
    previous = committed(OLD)["metadata"]
    if (
        stamp["reader"] != inputs()
        or stamp["earlier"] | {"projection": previous["projection"]} != previous
        or set(stamp["projection"]) != set(bank.NAMES)
        or set(record["models"]) != set(ARMS)
    ):
        raise ValueError("Unexpected speaker fit")
    for key, sha in stamp["projection"].items():
        expected = (
            previous["projection"][key]
            if key in bank.SHARED
            else digest(bank.ROOT / "pca" / f"{key}.npz")
        )
        if sha != expected:
            raise ValueError("Projection changed")
    for arm, choice in record["models"].items():
        groups = choice["cases"]
        if len(groups) != len(CONFIG["exponents"]):
            raise ValueError("Missing exponent")
        for index, group in enumerate(groups):
            if [case["seed"] for case in group] != CONFIG["seeds"] or any(
                case["file"] != digest(checkpoint(arm, index, case["seed"]))
                for case in group
            ):
                raise ValueError("Incomplete checkpoint inventory")
        scores = np.array([[case["score"] for case in row] for row in groups])
        if (
            not np.isfinite(scores).all()
            or (scores <= 0).any()
            or choice["selected"] != int(np.argmin(scores.mean(axis=1)))
        ):
            raise ValueError("Changed validation selection")
    return record


def signature(base):
    cfg = base.design()
    earlier = base.signature()
    if (
        list(base.SEEDS) != CONFIG["seeds"]
        or cfg["exponents"] != CONFIG["exponents"]
        or cfg["rank"] != RANK
        or tuple(cfg["names"]) != NAMES
        or tuple(CONFIG["views"]) != bank.SHARED
        or cfg["names"][1:] != CONFIG["controls"]
        or any(len(views) != 3 or len(set(views)) != 3 for views in ARMS.values())
        or set(bank.pool.KEYS) != {name for values in ARMS.values() for name in values}
    ):
        raise ValueError("Changed listener protocol")
    return {"reader": inputs(), "earlier": earlier}


def training(base, request=None, seconds=None):
    build = request is not None
    if build and (
        FIT.exists() or request not in (*ARMS, "fit") or not seconds or seconds <= 0
    ):
        raise ValueError("Invalid training request")
    start = monotonic()
    stamp = signature(base)
    raw = base.prior.src.development()
    mask = raw["train"]
    expected = PLAN["metrics"]
    if (int(mask.sum()), int((~mask).sum())) != (expected["train"], expected["dev"]):
        raise ValueError("Different development partition")
    previous = committed(OLD)["metadata"]
    if stamp["earlier"] | {"projection": previous["projection"]} != previous:
        raise ValueError("Changed shared basis lineage")
    source, rows = bank.verified(bank.DEV)
    if source["rows"] != len(mask):
        raise ValueError("Wrong projection population")
    bases, projections, mapped = project_training(
        base, rows, mask, stamp, previous["projection"], build
    )
    meta = stamp | {"projection": projections}
    records = {}
    for arm in ARMS:
        if request not in (None, "fit", arm):
            continue
        if build and monotonic() - start >= seconds:
            print("Paused", arm, flush=True)
            return None
        result = calibrate(base, arm, mapped, raw, meta, build)
        records[arm] = result
        if build:
            print(arm, result["selected"], round(monotonic() - start, 3), flush=True)
    if signature(base) != stamp:
        raise ValueError("Changed training inputs")
    if build:
        print("Complete", list(records), flush=True)
        return None
    return {"metadata": meta, "models": records}, bases


def predict(base, arm, mapped, part, record, stamp, donors):
    import torch

    best = base.chosen(record)
    chosen = record["cases"][best]
    values = join(mapped[best], arm)
    x = torch.from_numpy(values)
    trials = []
    shifted_trials = []
    for expected in chosen:
        net, info = restore(base.prior, arm, best, expected["seed"], stamp, base.CFG)
        if info != expected:
            raise ValueError("Changed checkpoint or temperature")
        alpha = info["inverse_temperature"]
        logits = base.prior.estimate(net, x, part, alpha)
        trials.append(np.stack([logits[key] for key in NAMES]))
        if arm == "cross":
            shifted_trials.append(
                shuffled_logits(
                    net,
                    values,
                    part["self"],
                    donors,
                    alpha,
                    base.prior.ref.features.reference,
                )
            )
    return np.stack(trials), np.stack(shifted_trials) if shifted_trials else None


def path_for(arm, domain):
    return bank.ROOT / "predictions" / f"{arm}.{domain}.npz"


def seal_shift(base, domain, stamp, values, shape, build):
    path = path_for(SHIFT, domain)
    if (
        values.shape != shape
        or values.dtype != np.float32
        or not np.isfinite(values).all()
    ):
        raise ValueError("Wrong shifted trajectories")
    data = base.pool.audio.block(path, stamp, build)
    if data is None:
        save(path, stamp, {"logits": values})
        data = base.pool.audio.block(path, stamp, False)
    if (
        set(data) != {"logits"}
        or data["logits"].dtype != values.dtype
        or not np.array_equal(data["logits"], values)
    ):
        raise ValueError("Changed shuffled control")
    return {"sha": digest(path), "shape": list(values.shape)}


def predictions(base, parts, build=False):
    from scripts import v6_gated_lineage as lineage

    if (
        set(parts) != set(base.DOMAINS)
        or not FIT.is_file()
        or (build and PRED.exists())
    ):
        raise ValueError("Require a complete panel after model selection")
    trained, bases = training(base)
    if verify_fit() != trained:
        raise ValueError("Unmatched development estimates")
    stamp = lineage.deep(parts, pin(FIT))
    arrays = {k: {} for k in (*ARMS, SHIFT)}
    sources = {}
    for domain in base.DOMAINS:
        part = parts[domain]
        source, rows = bank.verified(domain)
        if source["rows"] != len(part["actors"]):
            raise ValueError("Changed test support")
        donors, singletons = permutation(part["actors"])
        source = source | {
            "singletons": singletons,
            "donors": base.pool.audio.src.array_hash(donors),
        }
        sources[domain] = source
        mapped = transform(base, rows, bases)
        common = stamp | {"domain": domain, "features": source}
        for arm, model in trained["models"].items():
            scores, negative = predict(
                base, arm, mapped, part, model, trained["metadata"], donors
            )
            arrays[arm][domain] = base.seal(
                path_for(arm, domain), common | {"arm": arm}, scores, build
            )
            if arm == "cross":
                arrays[SHIFT][domain] = seal_shift(
                    base,
                    domain,
                    common | {"arm": SHIFT},
                    negative,
                    scores[:, 0].shape,
                    build,
                )
        del mapped
    return stamp | {"arrays": arrays, "sources": sources}


def main():
    from scripts import v6_gated_views as base
    from scripts.v6_nv_hold import write_once
    from scripts.v6_polyglot_parity import native_cpu

    cli = argparse.ArgumentParser()
    cli.add_argument(
        "stage", choices=[*ARMS, "fit", "freeze", "verify", "capture", "replay"]
    )
    cli.add_argument("--seconds", type=int, default=900)
    args = cli.parse_args()
    native_cpu()
    stage = args.stage
    if stage == "fit" or stage in ARMS:
        training(base, stage, args.seconds)
        return
    if stage in ("freeze", "verify"):
        path = FIT
        result, _ = training(base)
    else:
        path = PRED
        result = predictions(
            base, base.prior.src.prior.panel(False), stage == "capture"
        )
    if stage in ("freeze", "capture"):
        write_once(path, result)
    elif committed(path) != result:
        raise ValueError("Acoustic estimates changed")
    if stage == "verify":
        verify_fit()
    print(stage, digest(path), flush=True)


if __name__ == "__main__":
    main()
