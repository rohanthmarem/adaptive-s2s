import argparse
import json
import re
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.special import log_softmax

from scripts import v6_rav_ratings_data as ratings
from scripts import v6_rav_ratings_score as listeners
from scripts import v6_transfer_score as release
from scripts.v6_cache import digest

FOLDER = release.EXPERIMENT
PLAN = FOLDER / "adaptation_plan.json"
CONFIG = FOLDER / "adaptation_estimands.json"
DEV = FOLDER / "adaptation_dev.json"
FORECAST = FOLDER / "adaptation_predictions.json"
REPORT = FOLDER / "adaptation_test.json"
SPEC = json.loads(PLAN.read_bytes())
ANALYSIS = SPEC["analysis"]
ROOT = release.WORK.parent / "adaptation"
NAMES = SPEC["models"]
CONTROL = release.CONTROL
SEEDS = SPEC["train"]["seeds"]


def families():
    groups = {key: [key] for key in [CONTROL, *NAMES]}
    for arm in NAMES:
        for mode in SPEC["train_modes"]:
            prefix = f"{arm}.{mode}"
            groups[prefix] = [f"{prefix}.{seed}" for seed in SEEDS]
    return groups


def arms():
    return [key for models in families().values() for key in models]


def contrasts():
    a, b = ANALYSIS["candidate"], ANALYSIS["baseline"]
    out = [(f"{a}.all", f"{b}.all"), (f"{a}.readout", f"{b}.readout"), (a, b)]
    for key in NAMES:
        out.extend(
            [
                (key + ".all", key + ".readout"),
                (key + ".all", key),
                (key + ".readout", key),
            ]
        )
    out.extend(
        [
            (a + ".all", k)
            for k in (
                CONTROL,
                "guided_medium232",
                "guided_medium232.all",
                "joint",
                "joint.all",
            )
        ]
    )
    return out


def columns():
    return [f"{key}.{kind}" for key in arms() for kind in ("actor", "live")]


def verify_shapes(arrays, n):
    if (
        set(arrays) != set(columns())
        or n < 1
        or any(
            a.shape != (n, 8) or a.dtype.kind != "f" or not np.isfinite(a).all()
            for a in arrays.values()
        )
    ):
        raise ValueError("Mismatched forecasts")


def verify_epoch(row, epochs):
    grid = row["grid"]
    if (
        [v["epoch"] for v in grid] != list(range(epochs + 1))
        or any(not np.isfinite(v["loss"]) for v in grid)
        or row["selected"] != min(range(len(grid)), key=lambda i: grid[i]["loss"])
    ):
        raise ValueError("Unexpected epoch selection")


class Resampling:
    def __init__(self, domain, speakers, draws=ANALYSIS["draws"]):
        self.n = len(speakers)
        if (
            len(domain) != self.n
            or set(domain) != set(release.DOMAINS)
            or not all(speakers)
            or draws < 1
        ):
            raise ValueError("Missing domains or speakers")
        rng = np.random.default_rng(ANALYSIS["seed"])
        self.parts = {}
        for name in release.DOMAINS:
            positions = np.flatnonzero(np.asarray(domain) == name)
            actors, inverse = np.unique(
                np.asarray(speakers)[positions], return_inverse=True
            )
            size = len(actors)
            bag = rng.integers(size, size=(draws, size))
            counts = np.zeros((draws, size), np.float64)
            np.add.at(counts, (np.arange(draws)[:, None], bag), 1.0)
            self.parts[name] = positions, inverse, counts

    def summarize(self, values):
        if values.shape != (self.n,) or np.any(np.isinf(values)):
            raise ValueError("Mismatched outcome rows")
        means, replicas = {}, []
        n, actors = 0, 0
        for name, (positions, index, counts) in self.parts.items():
            x = values[positions]
            keep = np.isfinite(x)
            if not keep.any():
                continue
            x = x[keep]
            sizes = np.bincount(index[keep], minlength=counts.shape[1])
            totals = np.bincount(index[keep], weights=x, minlength=counts.shape[1])
            n += len(x)
            actors += int(np.count_nonzero(sizes))
            means[name] = float(x.mean())
            denom = counts @ sizes
            replicas.append(
                np.divide(
                    counts @ totals,
                    denom,
                    out=np.full_like(denom, np.nan),
                    where=denom > 0,
                )
            )
        if not replicas:
            raise ValueError("Empty comparison")
        combined = np.mean(replicas, axis=0)
        valid = np.isfinite(combined)
        if not valid.any():
            raise ValueError("No eligible resamples")
        return {
            "mean": float(np.mean(list(means.values()))),
            "by_domain": means,
            "actors": actors,
            "n": n,
            "ci": np.quantile(combined[valid], [0.025, 0.975]).tolist(),
            "empty": int((~valid).sum()),
        }


def measures(rows, votes, actor, live):
    domain, y, targets = release.validate(rows)
    rav = domain == "ravdess"
    known = votes["validity"]
    if (
        live.shape != targets.shape
        or actor.shape != targets.shape
        or not np.isfinite(live).all()
        or not np.isfinite(actor).all()
        or known.mass.shape != (int(rav.sum()), 8)
        or not np.allclose(
            targets[rav], np.eye(8)[y[rav]] * 0.92 + 0.01, atol=1e-6, rtol=0
        )
        or known.count != 10
        or (known.named == 0).any()
    ):
        raise ValueError("Different cohort, labels or predictions")
    q = targets.copy()
    q[rav] = known.mass
    majority = q.max(1) > 0.5
    majority[rav] = known.majority
    label = q.argmax(1)
    logp = log_softmax(live.astype(np.float64), axis=1)
    p = np.exp(logp)
    pred = p.argmax(1)
    indices = np.arange(len(rows))
    raw_actor = np.where(rav, actor.argmax(1), actor[:, :6].argmax(1))
    out = {
        "legacy_ce": -(targets * logp).sum(1),
        "listener_ce": -(q * logp).sum(1),
        "listener_brier": np.square(p - q).sum(1),
        "majority": np.where(majority, pred == label, np.nan),
        "neutral_fp": np.where(majority & (label == 4), pred != 4, np.nan),
        "nonneutral": np.where(majority & (label != 4), pred == label, np.nan),
        "confidence_bias": p.max(1) - q[indices, pred],
        "actor_raw": (raw_actor == y).astype(float),
        "actor": (pred == y).astype(float),
        "vote_agreement": q[indices, pred],
    }
    for tag in ("Time1", "Time2"):
        cost = out[tag + "_ce"] = np.full(len(rows), np.nan)
        cost[rav] = listeners.components(live[rav], votes[tag], y[rav])["ce"]
    return out


def paired(items):
    if not items or any(set(item) != set(items[0]) for item in items):
        raise ValueError("Different metric keys")
    for key in items[0]:
        values = np.stack([item[key] for item in items])
        if np.any(np.isnan(values) != np.isnan(values[0])) or np.isinf(values).any():
            raise ValueError("Different eligibility masks")
        yield key, values


def aggregate(items):
    return {name: values.mean(0) for name, values in paired(items)}


def difference(first, second):
    return {name: values[0] - values[1] for name, values in paired([first, second])}


def verified_trial():
    lock = ratings.committed(DEV)
    if not re.fullmatch("[a-f0-9]{32}", lock["job"]):
        raise ValueError("Unknown adaptation job")
    root = ROOT / lock["job"]
    receipt = root / "receipt.json"
    request = root / "request.json"
    programs = {
        "v6_adaptation_gpu.py": Path(__file__).with_name("v6_adaptation_gpu.py"),
        "streaming_affect.py": Path("src/adaptive_s2s/streaming_affect.py"),
        PLAN.name: PLAN,
    }
    if (
        lock["plan"] != digest(PLAN)
        or lock["runner"] != digest(Path(__file__).with_name("run_v6_adaptation.py"))
        or lock["request"] != digest(request)
        or lock["receipt"] != digest(receipt)
        or any(lock["sources"][k] != digest(v) for k, v in programs.items())
        or any(digest(Path(k)) != sha for k, sha in SPEC["pins"].items())
    ):
        raise ValueError("Changed adaptation experiment")
    original = json.loads(receipt.read_bytes())
    spec = json.loads(request.read_bytes())
    require = {key for key in arms() if "." in key}
    if (
        set(lock["runs"]) != require
        or set(original["runs"]) != require
        or spec["files"] != lock["sources"]
        or spec["parents"] != lock["parents"]
        or set(spec["parents"]) != set(NAMES)
        or not lock["job"] == spec["job"] == original["job"]
        or original["request"] != lock["request"]
        or spec["counts"] != lock["counts"]
        or spec["code"] != lock["runner"]
    ):
        raise ValueError("Missing adaptation trial")
    paired_orders = {}
    for key, row in lock["runs"].items():
        seed = key.split(".")[-1]
        verify_epoch(row, SPEC["train"]["epochs"])
        if (
            row
            != original["runs"][key]
            | {"deployed": row["deployed"], "replay_max_abs": row["replay_max_abs"]}
            or paired_orders.setdefault(seed, row["permutations"])
            != row["permutations"]
        ):
            raise ValueError("Changed paired runs")
    return root, lock


def resolve(root, lock, key):
    if key not in lock["runs"]:
        raise ValueError("No selected model")
    name = key.split(".")[0]
    parent = FOLDER / SPEC["initial"].format(model=name)
    path = root / "release" / key / "encoder.pt"
    if (
        lock["parents"][name]["lock"] != digest(parent)
        or lock["parents"][name]["weights"] != lock["sources"][name + ".pt"]
        or digest(path) != lock["runs"][key]["deployed"]
    ):
        raise ValueError("Unverified model or parent")
    return path


def pinned(name, mode, seed):
    if name not in NAMES or mode not in SPEC["train_modes"] or seed not in SEEDS:
        raise ValueError("Unknown parent, seed or treatment")
    return resolve(*verified_trial(), f"{name}.{mode}.{seed}")


def outputs(path, frames, rows, indices):
    import torch
    from v6_evaluate import calibrated, infer

    from adaptive_s2s.affect_runtime import load_model

    state = torch.load(path, map_location="cpu", weights_only=True)
    net = load_model(state)
    start = time.perf_counter()
    actor, listener, _ = infer(net, frames, rows, indices, batch_size=20)
    live = calibrated(actor, listener, state["calibration"])
    return (actor, live), {
        "parameters": sum(p.numel() for p in net.parameters()),
        "bytes": path.stat().st_size,
        "seconds_batched": time.perf_counter() - start,
    }


def forecast_identity(rows, root, lock):
    return {
        "freeze": digest(DEV),
        "source": digest(Path(__file__)),
        "design": digest(CONFIG),
        "release": digest(Path(release.__file__)),
        "job": lock["job"],
        "rows": release.labels_key(rows),
        "n": len(rows),
        "keys": arms(),
        "parent_outputs": {
            key: digest(release.WORK / key / "test.npz") for key in [CONTROL, *NAMES]
        },
        "logits": digest(root / "test.npz"),
    }


def predict():
    import torch

    from scripts.v6_transfer_data import require_inputs

    if FORECAST.exists():
        raise FileExistsError(FORECAST)
    require_inputs()
    torch.set_num_threads(1)
    root, lock = verified_trial()
    rows, frames, indices = release.cohort()
    arrays = {}
    costs = {}
    for key in arms():
        if key in lock["runs"]:
            path = resolve(root, lock, key)
            pair, costs[key] = outputs(path, frames, rows, indices)
            if lock["runs"][key]["selected"] == 0:
                original = key.split(".")[0]
                for kind, item in zip(("actor", "live"), pair, strict=True):
                    np.testing.assert_allclose(
                        item, arrays[f"{original}.{kind}"], atol=4e-4, rtol=4e-5
                    )
        else:
            _, pair = release.observations(key, rows)
        for kind, x in zip(("actor", "live"), pair, strict=True):
            arrays[f"{key}.{kind}"] = x
        print(key, len(rows), flush=True)
    verify_shapes(arrays, len(rows))
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        staged = Path(tmp) / "test.npz"
        np.savez(staged, **arrays)
        staged.replace(root / "test.npz")
    ratings.write_once(FORECAST, forecast_identity(rows, root, lock) | {"costs": costs})


def read(rows):
    root, lock = verified_trial()
    receipt = ratings.committed(FORECAST)
    if set(receipt["costs"]) != set(lock["runs"]) or receipt != forecast_identity(
        rows, root, lock
    ) | {"costs": receipt["costs"]}:
        raise ValueError("Changed adaptation predictions")
    with np.load(root / "test.npz", allow_pickle=False) as z:
        arrays = dict(z)
    verify_shapes(arrays, len(rows))
    return arrays


def report():
    config = ratings.committed(CONFIG)
    if (
        config["report"]["draws"] != ANALYSIS["draws"]
        or config["report"]["seed"] != ANALYSIS["seed"]
        or list(contrasts()[0]) != config["arms"]
        or config["frozen_primary"] != "legacy_ce"
    ):
        raise ValueError("Unexpected primary outcome")
    rows = listeners.held()
    arrays = read(rows)
    domain, labels, _ = release.validate(rows)
    rav = domain == "ravdess"
    votes, mismatches = listeners.judgments(
        [r for r in rows if r["corpus"] == "ravdess"]
    )
    if any(mismatches.values()):
        raise ValueError("RAVDESS vote coding differs from the published check")
    strata = Resampling(domain, [r["speaker"] for r in rows])
    details = {
        key: measures(rows, votes, arrays[key + ".actor"], arrays[key + ".live"])
        for key in arms()
    }
    groups = {
        key: aggregate([details[k] for k in members])
        for key, members in families().items()
    }

    def means(metrics):
        return {k: strata.summarize(x) for k, x in metrics.items()}

    differences = {}
    for a, b in contrasts():
        differences[a + "-" + b] = means(difference(groups[a], groups[b]))
    seed_results = {}
    for key, x in details.items():
        if key in groups:
            continue
        seed_results[key] = {}
        for metric, values in x.items():
            summary = strata.summarize(values)
            seed_results[key][metric] = {k: summary[k] for k in ("mean", "by_domain")}
    main = [
        {
            tag: strata.summarize(metric)
            for tag, metric in difference(
                *(details[f"{a}.{seed}"] for a in config["arms"])
            ).items()
            if tag in ("legacy_ce", "listener_ce", "actor", "majority")
        }
        for seed in SEEDS
    ]
    ratings.write_once(
        REPORT,
        {
            "plan": digest(PLAN),
            "design": digest(CONFIG),
            "predictions": digest(FORECAST),
            "cohort": digest(ratings.META),
            "ratings": digest(ratings.LOCK),
            "ratings_program": digest(Path(listeners.__file__)),
            "program": digest(Path(__file__)),
            "status": ANALYSIS["disclosure"],
            "primary": config["frozen_primary"],
            "comparison": config["arms"],
            "seed_order": SEEDS,
            "mismatches": mismatches,
            "votes": {key: v.summary(labels[rav]) for key, v in votes.items()},
            "trials": seed_results,
            "replications": main,
            "arms": {k: means(v) for k, v in groups.items()},
            "paired": differences,
        },
    )
    print(REPORT, digest(REPORT))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("predict", "score"))
    if cli.parse_args().stage == "predict":
        predict()
    else:
        report()
