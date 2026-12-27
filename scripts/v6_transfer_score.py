import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import log_softmax

from scripts.v6_cache import digest

EXPERIMENT = Path("experiments/encoder_v6")
WORK = Path("out/encoder_v6/release")
PLAN = json.loads((EXPERIMENT / "release_plan.json").read_bytes())
DOMAINS = ("cremad", "ravdess")
CONTROL = PLAN["report"]["preexisting_weights"]


def validate(rows):
    corpus = np.asarray([r["corpus"] for r in rows])
    y = np.asarray([r["label_idx"] for r in rows])
    votes = np.asarray([r["soft_target"] for r in rows], dtype=np.float64)
    if (
        not rows
        or len({r["id"] for r in rows}) != len(rows)
        or any(r["split"] != "test" or not r["speaker"] for r in rows)
        or set(corpus) != set(DOMAINS)
        or y.shape != (len(rows),)
        or y.dtype.kind not in "iu"
        or y.min() < 0
        or np.any(y >= np.where(corpus == "cremad", 6, 8))
        or votes.shape != (len(rows), 8)
        or not np.isfinite(votes).all()
        or votes.min() < 0
        or not np.allclose(votes.sum(axis=1), 1, atol=0.0005)
    ):
        raise ValueError("Unexpected held row")
    return corpus, y, votes


def values(logits, corpus, y, votes):
    if logits.shape != votes.shape or not np.isfinite(logits).all():
        raise ValueError("Mismatched logits")
    raw = logits.argmax(1)
    six = corpus == "cremad"
    acted = np.where(six, logits[:, :6].argmax(1), raw) == y
    full = raw == y
    logp = log_softmax(logits.astype(np.float64), axis=1)
    p = np.exp(logp)
    listener = votes.argmax(1)
    agreed = six & (votes.max(1) > 0.5)
    heard = raw == listener
    calibration = p.max(1) - votes[np.arange(len(y)), raw]
    return {
        "acted": (acted, np.ones(len(y), bool)),
        "cremad": (acted, six),
        "ravdess": (acted, ~six),
        "unrestricted": (full, np.ones(len(y), bool)),
        "listener": (heard, agreed),
        "neutral_fp": (raw != 4, agreed & (listener == 4)),
        "nonneutral": (heard, agreed & (listener != 4)),
        "listener_ce": (-(votes * logp).sum(1), six),
        "listener_brier": (((p - votes) ** 2).sum(1), six),
        "listener_confidence_bias": (calibration, six),
    }


def speaker_metrics(rows, logits, baseline=None):
    corpus, y, votes = validate(rows)
    actual = values(logits, corpus, y, votes)
    previous = values(baseline, corpus, y, votes) if baseline is not None else {}
    cfg = PLAN["report"]
    rng = np.random.default_rng(cfg["seed"])
    membership = []
    for domain in DOMAINS:
        positions = np.flatnonzero(corpus == domain)
        actors, index = np.unique(
            [rows[i]["speaker"] for i in positions], return_inverse=True
        )
        n = len(actors)
        samples = rng.integers(0, n, size=(cfg["draws"], n))
        membership.append((positions, index, samples, n))
    output = {}
    for name, (data, mask) in actual.items():
        x = data.astype(np.float64)
        if previous:
            x -= previous[name][0]
        means = []
        replicates = []
        support = 0
        for positions, actor, samples, count in membership:
            ok = mask[positions]
            if not ok.any():
                continue
            indexes = actor[ok]
            m = x[positions][ok]
            n = np.bincount(indexes, minlength=count)
            t = np.bincount(indexes, weights=m, minlength=count)
            means.append(m.mean())
            support += int((n > 0).sum())
            sizes = n[samples].sum(1)
            replicates.append(
                np.divide(
                    t[samples].sum(1),
                    sizes,
                    out=np.full(len(sizes), np.nan),
                    where=sizes > 0,
                )
            )
        if not means:
            raise ValueError(f"Empty {name} panel")
        draws = np.mean(replicates, axis=0)
        draws = draws[np.isfinite(draws)]
        lo, hi = np.quantile(draws, [0.025, 0.975])
        output[name] = {
            "mean": float(np.mean(means)),
            "lo": float(lo),
            "hi": float(hi),
            "valid": len(draws),
            "speakers": support,
            "n": int(mask.sum()),
        }
    return output


def pinned(name, results=EXPERIMENT, base=WORK):
    if name not in PLAN["models"]:
        raise ValueError("Unknown encoder")
    path = results / f"release_{name}_dev.json"
    if not path.is_file():
        raise ValueError("Missing development lock")
    from scripts import v6_transfer_data as data

    item = json.loads(path.read_bytes())
    model = base / name / "encoder.pt"
    if (
        item["model"] != name
        or not model.is_file()
        or digest(model) != item["weights"]
        or item["source"] != data.provenance(name, item["source"]["weights"])
        or item["script"] != digest(Path(__file__).with_name("v6_transfer_fit.py"))
    ):
        raise ValueError("Development lock mismatch")
    selected = item["selected"]
    grid = item["grid"]
    expected = [(p, l2) for p in PLAN["pools"][name] for l2 in PLAN["train"]["l2"]]
    if (
        not grid
        or [(r["reader"], r["penalty"]) for r in grid] != expected
        or selected != min(range(len(grid)), key=lambda i: grid[i]["loss"])
        or not all(np.isfinite(r["loss"]) for r in grid)
        or not all(f["converged"] for f in grid[selected]["fits"])
    ):
        raise ValueError("Unverified development selection")
    return model


def cohort():
    from v6_data import aligned

    rows, frames, teacher = aligned()
    del teacher
    indices = np.asarray([i for i, r in enumerate(rows) if r["split"] == "test"])
    selected = [rows[i] for i in indices]
    validate(selected)
    seen = {(r["corpus"], r["speaker"]) for r in rows if r["split"] != "test"}
    expected = [(1476, 18), (300, 5)]
    for (n, count), domain in zip(expected, DOMAINS, strict=True):
        items = [r for r in selected if r["corpus"] == domain]
        speakers = {(domain, r["speaker"]) for r in items}
        if len(items) != n or len(speakers) != count or speakers & seen:
            raise ValueError("Different actor partition")
    return selected, frames, indices


def checkpoint(name):
    from scripts import v6_transfer_data as data

    return data.CONTROL["guided_medium232"] if name == CONTROL else pinned(name)


def labels_key(rows):
    import hashlib

    return hashlib.sha256(
        json.dumps(
            [
                (r["id"], r["n_ticks"], r["speaker"], r["label_idx"], r["soft_target"])
                for r in rows
            ],
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def raw_and_live(rows, current, previous=None):
    left, live = current
    result = speaker_metrics(rows, live, None if previous is None else previous[1])
    a = speaker_metrics(rows, left, None if previous is None else previous[0])
    result["actor_raw"] = {
        key: a[key] for key in ("cremad", "ravdess", "acted", "unrestricted")
    }
    return result


def verify_control(report):
    baseline = json.loads((EXPERIMENT / "affect_test.json").read_bytes())
    votes = baseline["listener"][CONTROL]
    if (
        abs(
            report["actor_raw"]["acted"]["mean"] - baseline["mean"]["accuracy"][CONTROL]
        )
        > 1e-9
        or report["listener"]["n"] != votes["n"]
        or abs(report["listener"]["mean"] - votes["accuracy"]) > 1e-9
        or abs(report["neutral_fp"]["mean"] - votes["neutral_false_positive"]) > 1e-9
    ):
        raise ValueError("Different control results for the original 232-hour model")


def predict(name):
    import torch
    from v6_evaluate import calibrated, infer

    from adaptive_s2s.affect_runtime import load_model
    from scripts import v6_transfer_data as data

    torch.set_num_threads(1)
    data.require_inputs()
    path = checkpoint(name)
    root = WORK / name
    root.mkdir(parents=True, exist_ok=True)
    source = digest(path)
    rows, frames, indices = cohort()
    model = torch.load(path, map_location="cpu", weights_only=True)
    net = load_model(model)
    actor, listener, _ = infer(net, frames, rows, indices, batch_size=20)
    live = calibrated(actor, listener, model["calibration"])
    report = raw_and_live(rows, (actor, live))
    if name == CONTROL:
        verify_control(report)
    output = root / "test.npz"
    np.savez(output, actor=actor, live=live)
    meta = {
        "model": name,
        "source": source,
        "code": digest(Path(__file__)),
        "parameters": sum(p.numel() for p in net.parameters()),
        "rows": labels_key(rows),
        "logits": digest(output),
        "metrics": report,
    }
    (root / "test.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    print(
        name,
        meta["parameters"],
        "raw",
        report["actor_raw"]["acted"]["mean"],
        "live",
        report["acted"]["mean"],
        "majority",
        report["listener"]["mean"],
        "neutral_fp",
        report["neutral_fp"]["mean"],
    )


def observations(name, rows):
    root = WORK / name
    result = json.loads((root / "test.json").read_bytes())
    saved = root / "test.npz"
    if (
        result["model"] != name
        or result["source"] != digest(checkpoint(name))
        or result["code"] != digest(Path(__file__))
        or result["rows"] != labels_key(rows)
        or result["logits"] != digest(saved)
    ):
        raise ValueError("Stored predictions disagree with the frozen cohort")
    with np.load(saved, allow_pickle=False) as z:
        logits = z["actor"], z["live"]
    if raw_and_live(rows, logits) != result["metrics"]:
        raise ValueError("Stored predictions give different outcomes")
    if name == CONTROL:
        verify_control(result["metrics"])
    return result, logits


def contrast(expanded):
    from scripts import v6_transfer_data as data

    data.require_inputs()
    first, other = PLAN["report"]["primary"]
    domains = (
        PLAN["models"]
        if expanded
        else [k for k in PLAN["models"] if k not in (first, other)]
    )
    models = [*domains, CONTROL]
    for k in models:
        checkpoint(k)
    rows, _, _ = cohort()
    entries = {k: observations(k, rows) for k in models}
    matches = [tuple(PLAN["report"]["secondary"]), ("joint", "guided_medium232")]
    matches.extend((k, CONTROL) for k in domains)
    if expanded:
        matches.extend([(first, other), (first, "joint"), (other, "joint")])
    contrasts = {}
    for k, l in matches:
        metric = raw_and_live(rows, entries[k][1], entries[l][1])
        contrasts[f"{k}_minus_{l}"] = metric
        print(k, l, metric["actor_raw"]["acted"], metric["listener"])
    result = {
        "plan": digest(EXPERIMENT / "release_plan.json"),
        "scope": PLAN["scope"],
        "wide": expanded,
        "models": {k: r for k, (r, _) in entries.items()},
        "contrasts": contrasts,
    }
    output = WORK / (
        "release_wide_test.json" if expanded else "release_parent_test.json"
    )
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=(*PLAN["models"], CONTROL, "report", "parents")
    )
    args = parser.parse_args()
    if args.action in ("parents", "report"):
        contrast(args.action == "report")
    else:
        predict(args.action)
