import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from adaptive_s2s import prominence_head as head
from scripts import v6_libri_score as metrics
from scripts import v6_prominence_cache as cache
from scripts.v6_cache import cached, digest, save
from scripts.v6_prosem import checked, committed, write_json

PLAN = cache.PLAN.with_name("prominence_training.json")
SPEC = json.loads(PLAN.read_bytes())
ARMS = SPEC["arms"]
REGIMES = SPEC["regimes"]
SEEDS = cache.SPEC["evaluation"]["seeds"]
FIT = cache.ROOT / "fits"
PREDICTIONS = PLAN.with_name("prominence_predictions.json")


def folds(counts):
    if len(counts) < 5 or min(counts.values()) < 1:
        raise ValueError("Require five or more readers")
    groups = [[] for _ in range(5)]
    totals = [0] * 5
    for reader in sorted(counts, key=lambda r: (-counts[r], r)):
        chosen = totals.index(min(totals))
        groups[chosen].append(reader)
        totals[chosen] += counts[reader]
    return groups


def partition(readers, authors, regime):
    if (
        regime not in REGIMES
        or readers.shape != authors.shape
        or readers.ndim != 1
        or set(authors) != {"train", "valid", "test"}
    ):
        raise ValueError("Unknown study partition")
    if regime == "authors":
        return authors.copy()
    names, n = np.unique(readers, return_counts=True)
    held = folds(dict(zip(names, n, strict=True)))
    i = int(regime[-1])
    return np.where(
        np.isin(readers, held[i]),
        "test",
        np.where(np.isin(readers, held[(i + 1) % len(held)]), "valid", "train"),
    )


def make_model(width, options):
    return head.WordHead(width, options["hidden"], options["context_radius"], options["dropout"])


def restore(checkpoint, options):
    model = make_model(len(checkpoint["center"]), options)
    model.load_state_dict(checkpoint["model"])
    return model.eval(), checkpoint["center"].numpy(), checkpoint["scale"].numpy()


@torch.inference_mode()
def predict(restored, x, lengths):
    model, center, scale = restored
    z = torch.from_numpy(head.normalize(x, center, scale))
    context = head.layout(lengths, model.radius)
    return model(z, context).sigmoid().numpy()


def batches(lengths, take, rng, options):
    limits = head.offsets(lengths)
    order = rng.permutation(np.flatnonzero(take))
    count = options["batch_turns"]
    for start in range(0, len(order), count):
        turns = order[start : start + count]
        blocks = [np.arange(limits[i], limits[i + 1]) for i in turns]
        yield (
            torch.from_numpy(np.concatenate(blocks)),
            head.layout(lengths[turns], options["context_radius"]),
        )


def fit(x, y, lengths, split, seed, options):
    if (
        lengths.shape != split.shape
        or set(split) != {"train", "valid", "test"}
        or head.offsets(lengths)[-1] != len(x)
        or y.shape != (len(x),)
    ):
        raise ValueError("Invalid training split")
    training = split == "train"
    valid = split == "valid"
    test = split == "test"
    tr, va, te = [np.repeat(mask, lengths) for mask in (training, valid, test)]
    if not np.all((y[~te] >= 0) & (y[~te] <= 1)):
        raise ValueError("Invalid development ratings")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    center, scale = head.moments(x, tr)
    z = torch.from_numpy(head.normalize(x, center, scale))
    target = torch.as_tensor(y, dtype=torch.float32)
    model = make_model(x.shape[1], options)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=options["lr"], weight_decay=options["weight_decay"]
    )
    dev = head.layout(lengths[valid], model.radius)
    dev_x = z[torch.from_numpy(va)]
    best = -np.inf
    trace = []
    for epoch in range(1, 1 + options["epochs"]):
        model.train()
        for index, context in batches(lengths, training, rng, options):
            optimizer.zero_grad(set_to_none=True)
            logits = model(z.index_select(0, index), context)
            loss = F.binary_cross_entropy_with_logits(logits, target.index_select(0, index))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), options["gradient_clip_norm"], error_if_nonfinite=True
            )
            optimizer.step()
        model.eval()
        with torch.no_grad():
            p = model(dev_x, dev).sigmoid().numpy()
        value = metrics.pearson(y[va].astype(np.float64), p.astype(np.float64))
        if value is None or not np.isfinite(value):
            raise ValueError("Degenerate validation")
        trace.append(float(value))
        if value > best:
            best = value
            checkpoint = {
                "center": torch.from_numpy(center),
                "scale": torch.from_numpy(scale),
                "model": {k: v.detach().clone() for k, v in model.state_dict().items()},
                "epoch": epoch,
            }
    restored = restore(checkpoint, options)
    held = x[te]
    size = lengths[test]
    return {
        "checkpoint": checkpoint,
        "trace": trace,
        "epoch": checkpoint["epoch"],
        "fit_turns": int(training.sum()),
        "valid_turns": int(valid.sum()),
        "eval_turns": int(test.sum()),
        "aligned": predict(restored, held, size),
        "rotated": predict(restored, head.rotate_acoustics(held, size), size),
    }


def verified():
    if committed(cache.PLAN) != SPEC["base_sha"] or committed(cache.LOCK) != SPEC["cache_sha"]:
        raise ValueError("Feature sources changed")
    info = cache.source()
    lock = checked(cache.LOCK, SPEC["cache_sha"])
    if info[-1] != lock["source"]:
        raise ValueError("Wrong corpus version")
    ids = {
        "config": committed(PLAN),
        "trainer": committed(Path("scripts/v6_prominence_train.py")),
        "head": committed(Path("src/adaptive_s2s/prominence_head.py")),
        "metrics": committed(Path("scripts/v6_libri_score.py")),
    }
    return lock, info[0], info[1], ids


def cohort(table, groups):
    people = []
    sizes = []
    listeners = []
    memberships = []
    targets = []
    for who, stems in groups.items():
        for s in stems:
            item = table[s]
            people.append(who)
            sizes.append(len(item["words"]))
            listeners.append(item["listeners"])
            memberships.append(item["split"])
            targets.extend(item["target"])
    return tuple(map(np.asarray, (sizes, people, memberships, targets, listeners)))


def materialize(arm, lock, groups, lengths):
    if arm not in ARMS:
        raise ValueError("Invalid reference")
    options = SPEC["input"]
    proj = head.Projection(options["projection_width"], options["projection_seed"])
    encoder = None if arm in ("clock", "raw") else arm.removesuffix("_fused")
    if arm in ("wide_final", "wide_now"):
        encoder = "wide"
    x = np.empty((int(lengths.sum()), 214 + 6 * proj.width), np.float32)
    cursor = word = 0
    for who, stems in groups.items():

        def path(name, who=who):
            file = cache.output(name, who)
            if digest(file) != lock["arms"][name][who]:
                raise ValueError("Changed cache")
            return file

        with np.load(path("raw")) as z:
            raw, clock, counts = z["signal"], z["clock"], z["words"]
        if not np.array_equal(counts, lengths[cursor : cursor + len(stems)]):
            raise ValueError("Word order changed")
        cursor += len(stems)
        taps = None
        if encoder:
            with np.load(path(encoder)) as z:
                taps = z["taps"]
        x[word : word + len(clock)] = proj.transform(arm, clock, raw, taps)
        word += len(clock)
    if word != len(x) or cursor != len(lengths):
        raise ValueError("Short cache")
    return x


def location(arm, regime, seed):
    return FIT / arm / (regime + "_" + str(seed) + ".npz")


def conditions(arm, ids):
    for regime in REGIMES:
        for seed in SEEDS:
            yield location(arm, regime, seed), ids | {"arm": arm, "regime": regime, "seed": seed}


def read(path, stamp):
    record = json.loads(path.with_suffix(".json").read_bytes())
    meta = record["inputs"]
    if (
        meta["fit"] != stamp
        or not cached(path, meta)
        or meta["weights"] != digest(path.with_suffix(".pt"))
        or len(meta["trace"]) != SPEC["head"]["epochs"]
        or not np.isfinite(meta["trace"]).all()
        or meta["epoch"] != int(np.argmax(meta["trace"])) + 1
    ):
        raise ValueError("Inconsistent trained head or dev selection")
    return record


def train(arm, seconds, limit):
    if arm not in ARMS or seconds <= 0 or limit <= 0:
        raise ValueError("Invalid batch request")
    started = time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    lock, table, groups, ids = verified()
    lengths, people, authors, y, _ = cohort(table, groups)
    x = None
    count = 0
    for path, stamp in conditions(arm, ids):
        if path.exists():
            read(path, stamp)
            continue
        if path.with_suffix(".pt").exists() or path.with_suffix(".json").exists():
            raise ValueError("Incomplete previous head")
        if time.monotonic() - started >= seconds or count >= limit:
            break
        if x is None:
            x = materialize(arm, lock, groups, lengths)
            print(arm, "inputs", x.shape, round(time.monotonic() - started, 3), flush=True)
        split = partition(people, authors, stamp["regime"])
        known = np.where(np.repeat(split != "test", lengths), y, np.nan)
        mark = time.monotonic()
        outcome = fit(x, known, lengths, split, stamp["seed"], SPEC["head"])
        record = {k: outcome.pop(k) for k in ("aligned", "rotated")}
        weights = outcome.pop("checkpoint")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.with_suffix(".pt").open("xb") as handle:
            torch.save(weights, handle)
        meta = outcome | {"fit": stamp, "weights": digest(path.with_suffix(".pt"))}
        save(path, meta, record)
        read(path, stamp)
        print(
            path.stem,
            outcome["epoch"],
            round(max(outcome["trace"]), 5),
            round(time.monotonic() - mark, 3),
            round(time.monotonic() - started, 3),
            flush=True,
        )
        count += 1


def freeze():
    _, table, groups, ids = verified()
    lengths, people, authors, *_ = cohort(table, groups)
    manifest = {}
    for arm in ARMS:
        arms = {}
        for path, stamp in conditions(arm, ids):
            res = read(path, stamp)
            split = partition(people, authors, stamp["regime"])
            expected = int(lengths[split == "test"].sum())
            with np.load(path) as z:
                if set(z.files) != {"aligned", "rotated"} or any(
                    v.shape != (expected,) or not ((v >= 0) & (v <= 1)).all() for v in z.values()
                ):
                    raise ValueError("Incomplete prediction panel")
            meta = res["inputs"]
            arms[path.stem] = {
                "head": meta["weights"],
                "predictions": res["sha"],
                "selection": digest(path.with_suffix(".json")),
                "epoch": meta["epoch"],
                "dev": max(meta["trace"]),
                "words": expected,
            }
        manifest[arm] = arms
    write_json(
        PREDICTIONS,
        {
            "sources": ids,
            "models": manifest,
            "folds": folds({r: len(s) for r, s in groups.items()}),
        },
    )
    print(digest(PREDICTIONS))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("arm", choices=[*ARMS, "freeze"])
    cli.add_argument("--limit", type=int, default=len(SEEDS) * len(REGIMES))
    cli.add_argument("--seconds", type=float, default=600)
    args = cli.parse_args()
    if args.arm == "freeze":
        freeze()
    else:
        train(args.arm, args.seconds, args.limit)
