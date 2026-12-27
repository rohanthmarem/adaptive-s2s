import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import log_softmax

from adaptive_s2s.speaker_history import profile, residual
from scripts import v6_exits_report as exits
from scripts import v6_listener_inputs as inputs
from scripts import v6_rav_ratings_data as ratings
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

GROW = exits.prior.train
PLAN = GROW.PLAN.with_name("speaker_history_plan.json")
SPEC = json.loads(PLAN.read_bytes())
DOMAINS = SPEC["datasets"]
ANALYSIS = SPEC["analysis"]
PANEL = SPEC["sequence"]
SETUP = SPEC["transform"]
TUNE = SPEC["development"]
LIMIT = PANEL["history"]
DEV = PLAN.with_name("speaker_history_dev.json")
LOCK = PLAN.with_name("speaker_history_predictions.json")
ROOT = GROW.data.BASE / "speaker_history"
METHODS = ["none", "conditional", "unconditional", "foreign", "repeat"]


def sha(values):
    return hashlib.sha256(
        json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def timeline(domain, names, actors, salt, foreign=False):
    if (
        len(names) != len(actors)
        or not len(names)
        or len(set(names)) != len(names)
        or (foreign and len(set(actors)) < 2)
        or domain not in DOMAINS
    ):
        raise ValueError("Need unique recordings from known speaker groups")
    groups = {}
    for i, name in enumerate(names):
        groups.setdefault(str(actors[i]), []).append((sha([salt, domain, str(name)]), i))
    turns = [[i for _, i in sorted(groups[k])] for k in sorted(groups)]
    output = np.full((len(names), LIMIT), -1, dtype=np.int32)
    for k, sequence in enumerate(turns):
        donor = turns[(k + int(foreign)) % len(turns)]
        for t, idx in enumerate(sequence):
            output[idx, : min(t, LIMIT)] = [
                donor[j % len(donor)] for j in range(max(0, t - LIMIT), t)
            ]
    return output


def offsets(x, centers, previous):
    if (
        previous.shape[-2:] != (len(x), LIMIT)
        or previous.dtype.kind not in "iu"
        or (previous < -1).any()
        or (previous >= len(x)).any()
        or (previous == np.arange(len(x))[:, None]).any()
    ):
        raise ValueError("Malformed or self-referencing speaker history")
    values = residual(x, centers, SETUP["clip"])
    padded = np.concatenate([values, np.zeros((1, 8))])
    n = (previous >= 0).sum(-1, keepdims=True)
    return padded[previous].sum(-2) / (SETUP["smoothing"] + n)


def adjust(x, centers, strength, previous):
    return x - strength * offsets(x, centers, previous)


def stress(x, centers, strength):
    return x - strength * residual(x, centers, SETUP["clip"]) * (LIMIT - 1) / (
        SETUP["smoothing"] + LIMIT - 1
    )


def nll(scores, targets, merge=False):
    if (
        scores.shape[-2:] != targets.shape
        or targets.shape[1] != 8
        or not np.isfinite(scores).all()
        or not np.isfinite(targets).all()
        or (targets < 0).any()
        or not np.allclose(targets.sum(-1), 1, atol=5e-4)
        or (merge and (targets[:, 6] != 0).any())
    ):
        raise ValueError("Invalid development score or listener votes")
    logp = log_softmax(scores, axis=-1)
    if merge:
        logp[..., 4] = np.logaddexp(logp[..., 4], logp[..., 6])
    return -(logp * (targets / targets.sum(-1, keepdims=True))).sum(-1)


def choose(costs, grid):
    if (
        costs.ndim != 2
        or not len(costs)
        or costs.shape[1] != len(grid)
        or not np.isfinite(costs).all()
        or not grid
        or sorted(set(grid)) != grid
    ):
        raise ValueError("Incomplete or unordered strength grid")
    return grid[int(costs.mean(axis=0).argmin())]


def programs():
    if committed(PLAN) != SPEC:
        raise ValueError("History plan changed")
    sources = [PLAN.with_name(n) for n in SPEC["source"]]
    for path in sources:
        committed(path)
    return {
        str(path): digest(path)
        for path in (
            *sources,
            PLAN,
            Path(__file__),
            Path("src/adaptive_s2s/speaker_history.py"),
            Path("scripts/v6_history_score.py"),
        )
    }


def panel(development):
    if digest(ratings.META) != ratings.INFO["metadata"]:
        raise ValueError("Changed English identities")
    english = json.loads(ratings.META.read_bytes())
    rows = {k: [] for k in DOMAINS}
    votes = {}
    if development:
        train, _, _, listeners, corpus = GROW.ratings.fit.arrays()
        with np.load(GROW.data.DEV, allow_pickle=False) as z:
            english_ids = z["ids"][~train].tolist()
        records = {r["id"]: r for r in english}
        selected = [records[k] for k in english_ids]
        if [r["corpus"] for r in selected] != corpus[~train].tolist() or any(
            r["fold"] == -1 for r in selected
        ):
            raise ValueError("Mismatched English development speakers")
        for d in DOMAINS[:2]:
            votes[d] = listeners[(~train) & (corpus == d)]
    else:
        selected = [r for r in english if r["fold"] == -1]
        english_ids = [r["id"] for r in selected]
    for r in selected:
        rows[r["corpus"]].append((r["id"], str(r["speaker"])))
    with GROW.italian.archive() as z:
        expected = GROW.table.table(z, "split/" + ("dev" if development else "test"))
        identity = {r["file_name"]: str(r["actor"]) for r in expected}
        it = [k for k in GROW.italian.order(z) if k in identity]
        if len(it) != len(expected):
            raise ValueError("Missing Italian recording")
        rows["italian"] = [(k, identity[k]) for k in it]
        if development:
            votes["italian"] = GROW.public_votes(z, it)
    order = english_ids + it
    if len(set(order)) != len(order) or (development and len(order) != TUNE["coverage"]):
        raise ValueError("Wrong listener population")
    index = {name: i for i, name in enumerate(order)}
    outcomes = {}
    scores = committed(inputs.LOCK)
    for d, items in rows.items():
        ids, who = zip(*items, strict=True)
        if not development and GROW.italian.key(ids) != scores[d]["inputs"]["rows"]:
            raise ValueError("Changed held inputs")
        sources = {
            "where": np.array([index[name] for name in ids]),
            "actors": np.array(who),
            "ids": sha(ids),
            "speakers": len(set(who)),
            "ordering": sha(items),
        }
        for which in ("self", "foreign"):
            sources[which] = np.stack(
                [timeline(d, ids, who, s, which == "foreign") for s in PANEL["salts"]]
            )
        if development:
            sources["votes"] = votes[d]
        outcomes[d] = sources
    return outcomes


def identity(parts):
    return {
        d: {
            "n": len(m["actors"]),
            "ids": m["ids"],
            "speakers": m["speakers"],
            "order": m["ordering"],
            "mapping": hashlib.sha256(
                m["self"].astype("<i4").tobytes() + m["foreign"].astype("<i4").tobytes()
            ).hexdigest(),
        }
        for d, m in parts.items()
    }


def checkpoints():
    root, _, growth = exits.prior.manifest()
    return {"mixed": (root, growth)} | {
        parent: exits.sources(parent) for parent in exits.run.SPEC["studies"]
    }


def development(arm, seed, source):
    from v6_evaluate import calibrated

    keys = arm.split(".")
    parent = keys[0]
    path, records = source[parent]
    name = ".".join([*keys[:2], str(seed)])
    record = records[name]
    file = path / (name + ".npy")
    if digest(file) != record["predictions"]:
        raise ValueError("Corrupt development logits")
    epoch = record["selected"]
    raw = np.load(file, allow_pickle=False)[epoch]
    settings = record["grid"][epoch]
    if parent != "mixed":
        depth = list(exits.DEPTHS).index(int(keys[2]))
        raw = raw[depth]
        settings = settings["depths"][depth]
    if raw.shape != (TUNE["coverage"], 2, 8):
        raise ValueError("Wrong development logits")
    scores = calibrated(raw[:, 0], raw[:, 1], settings["calibration"])
    return scores, record["predictions"], settings


def verify_cost(x, parts, charts):
    observed = [nll(x[t["where"]], t["votes"], d == "italian").mean() for d, t in parts.items()]
    if not np.isclose(np.mean(observed), charts["loss"], rtol=1e-5, atol=1e-6):
        raise ValueError("Development label or prediction order drift")


def tune(arm, parts, source):
    config = {}
    grids = {"conditional": [], "unconditional": []}
    grid = TUNE["strength"]
    weights = np.zeros(TUNE["coverage"])
    for table in parts.values():
        weights[table["where"]] = 1 / len(table["where"])
    for seed in SPEC["seeds"]:
        x, receipt, settings = development(arm, seed, source)
        verify_cost(x, parts, settings)
        item = {"source": receipt}
        for kind, dev_losses in grids.items():
            centers = profile(
                x, weights, conditional=kind == "conditional", pseudocount=SETUP["pseudocount"]
            )
            item[kind] = centers.tolist()
            losses = []
            for d, t in parts.items():
                scores = x[t["where"]]
                offset = offsets(scores, centers, t["self"])
                losses.append(
                    [
                        float(nll(scores - a * offset, t["votes"], d == "italian").mean())
                        for a in grid
                    ]
                )
            dev_losses.append(np.mean(losses, axis=0).tolist())
        config[str(seed)] = item
    return {
        "centers": config,
        "loss": grids,
        "strength": {k: choose(np.asarray(v), grid) for k, v in grids.items()},
    }


def select():
    code = programs()
    parts = panel(True)
    source = checkpoints()
    results = {}
    for arm in SPEC["arm"]:
        results[arm] = tune(arm, parts, source)
        print(arm, results[arm]["strength"], flush=True)
    write_once(DEV, {"programs": code, "inputs": identity(parts), "fits": results})


def cases():
    config = committed(DEV)
    if config["programs"] != programs() or list(config["fits"]) != SPEC["arm"]:
        raise ValueError("Unregistered speaker correction")
    locks = {"mixed": committed(exits.prior.LOCK)} | {
        p: committed(exits.prediction_lock(p)) for p in exits.run.SPEC["studies"]
    }
    for parent, item in locks.items():
        development_path = GROW.DEV if parent == "mixed" else exits.run.lock(parent)
        raw = committed(development_path)
        if (
            item["job"] != raw["job"]
            or item["dev"] != digest(development_path)
            or item.get("panel", item.get("inputs")) != digest(inputs.LOCK)
        ):
            raise ValueError("Wrong development or prediction sources")
    return config, locks


def forecast(x, t, parameters, seed):
    profile = parameters["centers"][str(seed)]
    strength = parameters["strength"]
    conditional = np.asarray(profile["conditional"])
    unconditional = np.asarray(profile["unconditional"])
    initial = np.broadcast_to(x, (len(PANEL["salts"]), *x.shape))
    sustained = stress(x, conditional, strength["conditional"])
    groups = {
        "none": initial,
        "conditional": adjust(x, conditional, strength["conditional"], t["self"]),
        "foreign": adjust(x, conditional, strength["conditional"], t["foreign"]),
        "unconditional": adjust(x, unconditional, strength["unconditional"], t["self"]),
        "repeat": np.broadcast_to(sustained, initial.shape),
    }
    first = (t["self"] < 0).all(-1)
    if any(
        not np.isfinite(v).all() or (k != "repeat" and not np.array_equal(initial[first], v[first]))
        for k, v in groups.items()
    ):
        raise ValueError("Invalid adaptation or nonempty first history")
    return np.stack([groups[key] for key in METHODS])


def inventory(parts, build=False):
    config, locks = cases()
    output = {}
    for d, t in parts.items():
        for arm, fit in config["fits"].items():
            parent = arm.split(".")[0]
            anchor = locks[parent]
            root = GROW.ROOT if parent == "mixed" else exits.run.ROOT
            for seed in SPEC["seeds"]:
                name = arm + "." + str(seed)
                location = root / anchor["job"] / "held" / name / (d + ".npz")
                sha = anchor["models"][name][d]
                if digest(location) != sha:
                    raise ValueError("Sealed test observations changed")
                file = ROOT / d / (name + ".npy")
                with np.load(location, allow_pickle=False) as archive:
                    x = archive["listener"]
                if x.shape != (len(t["actors"]), 8):
                    raise ValueError("Incomplete scores")
                estimates = forecast(x, t, fit, seed)
                if build and not file.exists() and not LOCK.exists():
                    file.parent.mkdir(parents=True, exist_ok=True)
                    with file.open("xb") as stream:
                        np.save(stream, estimates, allow_pickle=False)
                if not np.array_equal(estimates, np.load(file, allow_pickle=False)):
                    raise ValueError("History adjustments failed to replay")
                output[str(file)] = {"parent": sha, "digest": digest(file)}
    return {
        "programs": programs(),
        "dev": digest(DEV),
        "panel": identity(parts),
        "predictions": output,
    }


def freeze():
    report = inventory(panel(False), True)
    write_once(LOCK, report)
    print(len(report["predictions"]), report["panel"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["fit", "freeze"])
    (select if cli.parse_args().stage == "fit" else freeze)()
