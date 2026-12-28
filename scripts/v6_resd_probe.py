import argparse
import hashlib
import time
from pathlib import Path

import numpy as np

from scripts import v6_resd as data
from scripts.v6_cache import cached, digest, save

SPEC = data.SPEC
SEEDS = SPEC["validation"]["seeds"]
CLASSES = SPEC["labels"]["classes"]
N = SPEC["split"]["train"]["rows"]
HELD = SPEC["split"]["test"]["rows"]
DEV = SPEC["validation"]["rows"]
ARMS = SPEC["features"]


def split(seed, labels):
    ids = np.random.default_rng(seed).permutation(N)
    tr, va = ids[DEV:], ids[:DEV]
    if (
        seed not in SEEDS
        or labels.shape != (N,)
        or not np.array_equal(np.unique(labels[tr]), np.arange(CLASSES))
    ):
        raise ValueError("Unexpected training labels or seed")
    return tr, va, np.arange(N, N + HELD)


def modes(labels, rates, train):
    n = len(labels)
    if len(rates) <= n or np.any((train < 0) | (train >= n)):
        raise ValueError("Invalid training subset")
    default = np.bincount(labels[train]).argmax()
    baseline = np.full(len(rates) - n, default)
    rate = baseline.copy()
    for v in np.unique(rates[n:]):
        group = train[rates[train] == v]
        if len(group):
            rate[rates[n:] == v] = np.bincount(labels[group]).argmax()
    return {"train_mode": baseline, "rate_mode": rate}


def validate(item, labels, seed):
    for key, idx in zip(("train", "valid", "test"), split(seed, labels), strict=True):
        if not np.array_equal(item[key], idx):
            raise ValueError("Split membership changed")
    fit = item["fit"]
    if (
        fit.shape != (2,)
        or fit.dtype.kind not in "iu"
        or not 1 <= fit[0] <= SPEC["fit"]["epochs"]
        or not 0 <= fit[1] <= DEV
    ):
        raise ValueError("Invalid development selection")
    p = item["probs"]
    if (
        p.shape != (HELD, CLASSES)
        or not np.isfinite(p).all()
        or (p < 0).any()
        or (p > 1).any()
        or not np.allclose(p.sum(1), 1, rtol=0, atol=2e-6)
    ):
        raise ValueError("Invalid output probabilities")


def labels_for(record):
    classes = sorted(set(record["train"]))
    return np.array([classes.index(label) for label in record["train"]])


def pins():
    return {"inputs": digest(data.INPUTS), "runner": digest(Path(__file__))}


def provenance(record, arm):
    paths = [data.verified(block, arm) for block in record["blocks"]]
    return pins() | {"arm": arm, "batches": [digest(path) for path in paths]}


def frames(record, arm, stamp):
    import torch

    from scripts import v6_language_fit as readout

    if readout.RECIPE != SPEC["fit"]:
        raise ValueError("Changed head architecture")
    sizes = [data.lengths(arm, np.array(x["sizes"])) for x in record["blocks"]]
    lengths = np.concatenate(sizes)
    if len(lengths) != N + HELD:
        raise ValueError("Wrong number of utterances")
    bank = None
    offset = 0
    for block, want in zip(record["blocks"], stamp["batches"], strict=True):
        path = data.cache_path(block, arm)
        if digest(path) != want:
            raise ValueError("Features changed")
        with np.load(path) as payload:
            item = dict(payload)
        data.validate(block, arm, item)
        h = item["states"]
        if bank is None:
            bank = torch.empty((int(lengths.sum()), h.shape[1]))
        if h.shape[1] != bank.shape[1]:
            raise ValueError("Different representation widths")
        bank[offset : offset + len(h)] = torch.from_numpy(h)
        offset += len(h)
    if offset != len(bank):
        raise ValueError("Missing frames")
    return readout.FrameSet(bank, torch.from_numpy(lengths))


def target(arm, seed):
    return data.ROOT / "predictions" / arm / f"{seed}.npz"


def fit_once(bank, labels, seed):
    import torch

    from scripts import v6_language_fit as readout

    train, valid, test = split(seed, labels)
    rng_seed = SPEC["fit"]["init"]
    torch.manual_seed(rng_seed)
    rand = torch.Generator().manual_seed(rng_seed)
    epoch, correct, probs = readout.train(
        bank, torch.from_numpy(labels), (train, valid, test), CLASSES, rand
    )
    answer = {
        "train": train,
        "valid": valid,
        "test": test,
        "probs": probs.numpy(),
        "fit": np.array([epoch, correct]),
    }
    validate(answer, labels, seed)
    return answer


def run(arm, seconds):
    start = time.monotonic()
    record = data.inventory()
    labels = labels_for(record)
    bank = None
    stamp = provenance(record, arm)
    for seed in SEEDS:
        path = target(arm, seed)
        bind = stamp | {"seed": seed}
        if cached(path, bind):
            continue
        if time.monotonic() - start >= seconds:
            print("Paused", arm, seed)
            return
        if bank is None:
            import torch

            torch.set_num_threads(1)
            bank = frames(record, arm, stamp)
        answer = fit_once(bank, labels, seed)
        save(path, bind, answer)
        print(arm, seed, answer["fit"].tolist(), round(time.monotonic() - start, 2), flush=True)


def gather(record):
    labels = labels_for(record)
    rates = np.array([rate for b in record["blocks"] for rate in b["rates"]])
    if len(rates) != N + HELD:
        raise ValueError("Incorrect split size")
    baselines = [modes(labels, rates, split(seed, labels)[0]) for seed in SEEDS]
    results = {k: np.stack([run[k] for run in baselines]) for k in SPEC["baselines"]}
    receipts = {}
    for arm in ARMS:
        stamp = provenance(record, arm)
        preds = []
        runs = []
        for seed in SEEDS:
            path = target(arm, seed)
            if not cached(path, stamp | {"seed": seed}):
                raise ValueError(f"Missing or changed probe {arm} {seed}")
            with np.load(path) as archive:
                item = dict(archive)
            validate(item, labels, seed)
            runs.append(
                {
                    "sha": digest(path),
                    "seed": seed,
                    "epoch": int(item["fit"][0]),
                    "correct_valid": int(item["fit"][1]),
                }
            )
            preds.append(item["probs"].argmax(1))
        receipts[arm] = {"source": stamp["batches"], "fits": runs}
        results[arm] = np.stack(preds)
    summary = pins() | {
        "sha": {
            k: hashlib.sha256(v.astype("<i4").tobytes()).hexdigest() for k, v in results.items()
        },
        "heads": receipts,
        "test": HELD,
        "fits": len(ARMS) * len(SEEDS),
    }
    return results, summary


def freeze():
    _, stamp = gather(data.inventory())
    data.lock(data.SEALED, stamp)
    print("Sealed", stamp["fits"], stamp["test"], len(stamp["sha"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=[*ARMS, "freeze"])
    parser.add_argument("--seconds", type=int, default=1200)
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("Expected positive duration")
    if args.arm == "freeze":
        freeze()
    else:
        run(args.arm, args.seconds)
