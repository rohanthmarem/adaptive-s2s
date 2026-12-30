from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from scripts import v6_acts_cue as cue
from scripts import v6_fresh_requests as panel
from scripts import v6_local_choice as reader
from scripts import v6_local_choice_run as trained
from scripts import v6_rav_ratings_data as ratings
from scripts import v6_tone_memory_inputs as audio
from scripts.v6_cache import digest
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed, write_once
from scripts.v6_tone_memory_fit import fingerprint

PLAN = Path("experiments/encoder_v6/fresh_transfer_plan.json")
SEAL = PLAN.with_name("fresh_transfer_predictions.json")
SCORE = PLAN.with_name("fresh_transfer_score.json")
PINS = {
    PLAN: "2221cc4c5fec81ff81143c53bd9af1211d3a983c875b9fbc7966bce1ccfccc36",
    trained.FIT: "e48c08084e8a2f4e8875e6bcf8bd1184b24f86bf56c044e23bcdde2a557f2ef4",
    Path(
        "scripts/v6_fresh_requests.py"
    ): "e96a76afb2c50a06fa65d8a2a18217fe06758a94efb357769082b98072775af4",
    Path(
        "scripts/v6_fresh_requests_metrics.py"
    ): "8d4842a249f315fa6f4d26415ed8e397cb19e01d27180a56cd653e4f0e38c17b",
}
TEST = (8, 11, 12, 18, 22)
VALIDATION = (7, 20, 21)
DIMS = (24, 2, 2, 2)


def roster(records):
    ids = []
    for actor, rep, statement, style in product(range(1, 25), (1, 2), (1, 2), (1, 4)):
        key = f"03-01-{style:02d}-01-{statement:02d}-{rep:02d}-{actor:02d}.wav"
        entry = records.get(key)
        split = (
            "test"
            if actor in TEST
            else "validation"
            if actor in VALIDATION
            else "train"
        )
        if (
            not entry
            or entry["actor"] != actor
            or entry["split"] != split
            or not entry["id"]
        ):
            raise ValueError("Incomplete or mismatched RAVDESS roster")
        ids.append(entry["id"])
    if len(set(ids)) != len(ids):
        raise ValueError("Repeated RAVDESS recording")
    return np.array(ids).reshape(DIMS)


def locate(names, ids):
    address = {key: i for i, key in enumerate(names)}
    if len(address) != len(names) or not set(ids.ravel()) <= address.keys():
        raise ValueError("Missing or duplicate recording in the feature store")
    return np.asarray([address[key] for key in ids.ravel()]).reshape(ids.shape)


def topics(messages):
    return np.asarray([panel.STATEMENTS.index(item[-1][1]) for item in messages])


def decide(edges, select, prob):
    if (
        edges.shape != (len(select), 2)
        or edges.dtype != np.float64
        or not np.isfinite(edges).all()
        or select.shape != (len(edges),)
        or select.dtype.kind not in "iu"
        or not np.isin(select, (0, 1)).all()
        or prob.ndim != 4
        or prob.shape[1:] != (2, 2, 2)
        or prob.dtype != np.float32
        or not np.isfinite(prob).all()
        or (prob < 0).any()
        or (prob > 1).any()
    ):
        raise ValueError("Invalid cue, request, or endpoint")
    p = prob[:, :, select, :].astype(np.float64)
    with np.errstate(over="raise", invalid="raise"):
        return ((1 - p) * edges[:, 0, None] + p * edges[:, 1, None]).astype(np.float32)


def _rows(pred):
    dev = audio._ordered("development", pred)
    all_rows = json.loads(
        audio._verified(
            audio.META, committed(PLAN.with_name("chunk_inputs.json"))["split"]
        ).read_bytes()
    )
    held = [r for r in all_rows if r["fold"] == -1 and r["corpus"] == "ravdess"]
    info = pred["trajectory"]["ravdess"]
    if (
        len(dev) != 7106
        or len(held) != info["n"]
        or len(held) != 300
        or info["ids"] != audio._identity([r["id"] for r in held])
    ):
        raise ValueError("Changed listener order or split")
    return dev, held


def _gather(split, rows, source, indices, bases):
    wf = source["parts"]["wf"]
    original = source["original"]["inputs"]
    size = source["rows"]
    if (
        wf["inputs"]["split"] != split
        or wf["inputs"]["branch"] != "wf"
        or wf["inputs"]["reference"] != original
        or original["domain"] != split
        or wf["rows"] != size
        or size != (12674 if split == "development" else 300)
        or not np.all((0 <= indices) & (indices < len(rows)))
        or len(np.unique(indices)) != len(indices)
    ):
        raise ValueError("Changed WF listener bank")
    step = audio.STEP
    path = audio.ROOT / "listener_reference" / split / "guided_medium232.npz"
    delta = audio.ROOT / "innovation/listener" / split / "wide_delta.npz"
    result = np.full((len(indices), *audio.SHAPE), np.nan, np.float32)
    with (
        audio._anchor(path, original["anchored"], size, 640) as small,
        audio._anchor(delta, original["second"]["wide_delta"], size, 1280) as wide,
    ):
        offsets = (indices // step) * step
        for offset in sorted(set(offsets.tolist())):
            block = rows[offset : offset + step]
            n = len(block)
            anchor = small(offset, n)
            both = wide(offset, n).reshape(n, 2, 2, 320)
            if not np.array_equal(anchor, both[:, :, 0].reshape(n, 640)):
                raise ValueError("Broken anchor alignment")
            taps = audio._moment_block(
                audio.POOL / split / "wf" / f"{offset:05d}.npz", wf, block, offset
            )
            local = offsets == offset
            selected = indices[local] - offset
            for k, (x, width, basis) in enumerate(
                zip(
                    (anchor, both[:, :, 1].reshape(n, 640), *taps),
                    audio.WIDTHS,
                    bases,
                    strict=True,
                )
            ):
                if (
                    x.shape != (n, width)
                    or x.dtype != np.float32
                    or not np.isfinite(x).all()
                ):
                    raise ValueError("Changed source view")
                result[local, k] = audio._project(basis, x[selected])
    return result


def _legacy(features, fit, pred, held, addresses):
    scores = []
    for spec in fit["models"]["gated"]["cases"][0]:
        path = audio.POOL / "heads" / f"gated.0.{spec['seed']}.npz"
        with np.load(audio._verified(path, spec["file"]), allow_pickle=False) as f:
            head = dict(f)
        scale = spec["inverse_temperature"]
        if float(head["inverse_temperature"]) != scale or not 0.25 <= scale <= 3:
            raise ValueError("Changed calibration")
        scores.append(audio._empty_logits(head, features) * np.float32(scale))
    z = np.stack(scores)
    codes = audio._codes(z)
    record = pred["arrays"]["gated"]["ravdess"]
    path = audio.POOL / "prediction/gated.ravdess.npz"
    with np.load(audio._verified(path, record["sha"]), allow_pickle=False) as f:
        saved = f["logits"]
    if list(saved.shape) != record["shape"] or not np.array_equal(
        saved[:, 2], np.broadcast_to(saved[:, 2, :1], saved[:, 2].shape)
    ):
        raise ValueError("Inconsistent history intervention")
    target = saved[:, 2, 0][:, addresses]
    actual = z[:, held]
    if (
        actual.shape != (3, 40, 8)
        or not np.allclose(actual, target, atol=5e-5, rtol=0)
        or not np.array_equal(codes[held], audio._codes(target))
    ):
        raise ValueError("RAVDESS readout mismatch")
    return np.where(codes < 0, 0.5, codes).astype(np.float32), float(
        np.max(np.abs(actual - target))
    )


def listen():
    pred = committed(PLAN.with_name("wf_readout_predictions.json"))
    fit = committed(PLAN.with_name("wf_readout_fit.json"))
    plan = committed(PLAN.with_name("wf_readout_plan.json"))
    if (
        fit["models"]["gated"]["selected"] != 0
        or plan["selection"]["names"][2] != "empty"
        or plan["selection"]["exponents"][0] != 0
        or tuple(plan["views"]["gated"]) != audio.NAMES
    ):
        raise ValueError("Changed listener")
    dev, test = _rows(pred)
    ids = roster(ratings.records())
    addresses = locate([r["id"] for r in dev + test], ids).ravel()
    held = addresses >= len(dev)
    if not np.array_equal(
        held.reshape(DIMS),
        np.broadcast_to(np.isin(np.arange(1, 25), TEST)[:, None, None, None], DIMS),
    ):
        raise ValueError("Actor overlap")
    bases = [
        audio._basis(
            audio.POOL / "pca" / f"{name}.npz",
            fit["metadata"]["projection"][name],
            width,
        )
        for name, width in zip(audio.NAMES, audio.WIDTHS, strict=True)
    ]
    features = np.empty((len(addresses), *audio.SHAPE), np.float32)
    features[~held] = _gather(
        "development",
        dev,
        committed(PLAN.with_name("wf_readout_inputs.json")),
        addresses[~held],
        bases,
    )
    local = addresses[held] - len(dev)
    features[held] = _gather("ravdess", test, pred["sources"]["ravdess"], local, bases)
    hard, peak = _legacy(features, fit, pred, held, local)
    return features, hard, peak


def predict():
    plan = committed(PLAN)
    expected = {Path(k): v for k, v in plan["pins"].items()} | PINS
    if any(sha(k) != v for k, v in expected.items()):
        raise ValueError("Unregistered P59 dependency")
    audio.signature()
    _, state, weights = trained.frozen_fit()
    messages = panel.blind()
    if (
        len(messages) != 490
        or tuple(panel.VOICES) != ("NEU", "SAD")
        or any(len(m) != 4 or m[-1][0] != "user" for m in messages)
    ):
        raise ValueError("Unexpected public panel")
    select = topics(messages)
    with reader.reader() as rows:
        edges = np.stack([reader.endpoints(state, m, rows=rows) for m in messages])
    features, hard, peak = listen()
    probs = {k: v.reshape(DIMS) for k, v in cue.predict(weights, features).items()}
    matched = probs["matched"]
    probs.update(
        {
            "binary": np.where(
                matched == 0.5, np.float32(0.5), (matched > 0.5).astype(np.float32)
            ),
            "eight": hard.reshape(DIMS),
            "neutral": np.zeros_like(matched),
            "uncertain": np.full_like(matched, 0.5),
        }
    )
    if set(probs) != (set(plan["arms"]) - {"oracle", "exchanged"}):
        raise ValueError("Required cue interventions missing")
    predictions = {k: decide(edges, select, x) for k, x in probs.items()}
    receipt = {
        "study": "P59",
        "protocol": sha(PLAN),
        "reader": sha(trained.FIT),
        "source": sha(Path("scripts/v6_fresh_transfer.py")),
        "actors": 24,
        "prompts": 490,
        "decisions_per_arm": int(predictions["matched"].size),
        "clips": len(features),
        "held_logit_max_error": peak,
        "held_routes_identical": True,
        "held_clips": 40,
        "features": fingerprint({"views": features}),
        "public": panel.public_digest(),
        "endpoints": fingerprint({"edges": edges, "topic": select}),
        "cues": fingerprint(probs),
        "predictions": {k: fingerprint({k: x}) for k, x in predictions.items()},
    }
    return receipt, probs, predictions, edges, select


def acoustic(x):
    neutral, sad = np.moveaxis(x.astype(np.float64), -1, 0)
    hit = np.stack((neutral < 0.5, sad > 0.5), axis=-1)
    both = hit.all(axis=-1)

    def count(flag):
        return {
            "hits": int(flag.sum()),
            "n": int(flag.size),
            "rate": float(flag.mean()),
        }

    return {
        "accuracy": count(hit),
        "both": count(both),
        "neutral": count(hit[..., 0]),
        "sad": count(hit[..., 1]),
        "ordered": count(sad > neutral),
        "ties": count(x == 0.5),
        "brier": float(((neutral**2 + (1 - sad) ** 2) * 0.5).mean()),
    }, both.mean(axis=(1, 2))


def difference(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.shape != (24,) or not np.isfinite([a, b]).all():
        raise ValueError("Expected matched rates for 24 actors")
    d = a - b
    rng = np.random.Generator(np.random.PCG64(59069))
    boot = d[rng.integers(0, len(d), size=(20000, len(d)))].mean(axis=1)
    return {
        "gain": float(d.mean()),
        "positive": int((d > 0).sum()),
        "negative": int((d < 0).sum()),
        "tied": int((d == 0).sum()),
        "interval": np.quantile(boot, [0.025, 0.975]).tolist(),
    }


def _summaries(raw):
    return {
        k: {name: value for name, value in obj.items() if name != "actor_means"}
        if isinstance(obj, dict)
        else obj
        for k, obj in raw.items()
    }


def _take_rates(x, metrics):
    result = []
    for rep in range(2):
        doubled = np.repeat(x[:, rep : rep + 1], 2, axis=1)
        row = metrics(doubled)["metrics"]["strict4"]
        result.append(
            {"hits": row["hits"] // 2, "n": row["n"] // 2, "rate": row["rate"]}
        )
    return result


def score():
    expected = committed(SEAL)
    receipt, probs, predictions, edges, select = predict()
    if expected != receipt:
        raise ValueError("Blind P59 replay mismatch")
    from scripts.v6_fresh_requests_metrics import metrics

    if not np.array_equal(select, [k.topic for k in panel.key()]):
        raise ValueError("Key and public topics differ")
    probs["oracle"] = np.broadcast_to(np.array([0.0, 1.0], np.float32), DIMS)
    probs["exchanged"] = probs["matched"][..., ::-1]
    for arm in ("exchanged", "oracle"):
        predictions[arm] = decide(edges, select, probs[arm])
    if not np.array_equal(predictions["matched"][..., ::-1], predictions["exchanged"]):
        raise ValueError("Incorrect donor intervention")
    legacy = np.isin(np.arange(1, 25), TEST)
    subsets = {
        "all": np.ones(24, dtype=bool),
        "legacy_test": legacy,
        "legacy_development": ~legacy,
    }
    report = {}
    contrasts = {}
    counts = committed(PLAN.with_name("fresh_requests_plan.json"))["metrics"][
        "n_per_actor"
    ]
    for key, mask in subsets.items():
        block = {}
        for name, x in predictions.items():
            raw = metrics(x[mask])
            measures = raw["metrics"]
            for metric, n in counts.items():
                actual = (
                    raw["no_rule"]["go"] if metric == "no_rule" else measures[metric]
                )
                if actual["n"] != n * int(mask.sum()):
                    raise ValueError("Counterfactual grid coverage changed")
            rates, both = acoustic(probs[name][mask])
            if key == "all":
                contrasts[name] = {
                    k: measures[k]["actor_means"] for k in ("strict4", "joint8")
                } | {"acoustic_pair": both}
            block[name] = {
                "metrics": _summaries(measures),
                "no_rule": _summaries(raw["no_rule"]),
                "acoustic": rates,
                "strict4_takes": _take_rates(x[mask], metrics),
            }
        report[key] = {"actors": int(mask.sum()), "arms": block}
    main = report["all"]["arms"]["matched"]
    deltas = {
        k: {m: difference(contrasts["matched"][m], y) for m, y in v.items()}
        for k, v in contrasts.items()
        if k != "matched"
    }
    passing = {
        "joint8": main["metrics"]["joint8"]["hits"] > 0,
        "both_takes": all(t["hits"] > 0 for t in main["strict4_takes"]),
        "content": all(
            main["metrics"][k]["rate"] >= 0.875 for k in ("fixed", "override")
        ),
        "speech": all(
            deltas[k]["joint8"]["interval"][0] > 0 for k in ("shuffled", "exchanged")
        ),
    }
    scale = all(deltas[k]["joint8"]["interval"][0] > 0 for k in ("small", "wide"))
    return {
        "study": "P59",
        "predictions": sha(SEAL),
        "groups": report,
        "matched_minus": deltas,
        "criteria": passing,
        "evidence": all(passing.values()),
        "scale_gain": scale,
        "promotion": False,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("predict", "verify", "score", "replay"))
    args = p.parse_args()
    if args.action in ("predict", "verify"):
        path = SEAL
        result = predict()[0]
    else:
        path = SCORE
        result = score()
    if args.action in ("verify", "replay"):
        if committed(path) != result:
            raise ValueError("Staged P59 receipt mismatch")
    else:
        write_once(path, result)
    print("P59", args.action, digest(path), result.get("evidence"))


if __name__ == "__main__":
    main()
