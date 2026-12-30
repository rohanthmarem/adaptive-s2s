import hashlib
import math
import re
import time

import numpy as np


ARMS = ("baseline", "pointer", "swap", "flip")
STOPS = (248046, 248044)
READER = ("ids", "prior", "current", "cue")
N = {"train": 1024, "dev": 64}
FOLDS = 4
WIDTH = 1024
CAP = 48
RIDGE = 0.1
PHASES = ("train_reader_ns", "dev_reader_ns", "pointer_and_routing_ns", "fit_ns", "decode_ns")


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def arrays(table, layout):
    require(set(table) == set(layout), "Unexpected numeric fields")
    for key, (kind, shape) in layout.items():
        a = table[key]
        require(
            type(a) is np.ndarray and a.dtype == kind and a.shape == shape and np.isfinite(a).all(),
            f"Wrong array {key}",
        )


def lengths(ids):
    valid = ids >= 0
    require(
        ids.min() >= -1 and ids.max() < 248320 and valid[..., 0].all()
        and not (valid[..., 1:] & ~valid[..., :-1]).any(),
        "Empty, hole or wrong vocabulary",
    )
    return valid.sum(-1)


def validate(table, split):
    n = N[split]
    layout = {
        "ids": (np.int64, (n, 192)), "cue": (np.int64, (n,)),
        "plans": (np.int64, (n, 3, 2, 256)),
        **{k: (bool, (n, 192)) for k in ("prior", "current", "clause")},
    }
    if split == "train":
        layout.update({
            "targets": (np.int64, (n, 2, CAP)), "state": (np.int64, (n,)), "fold": (np.int64, (n,)),
        })
    else:
        layout["baseline"] = (np.int64, (n, 2, 256))
    arrays(table, layout)
    lengths(table["ids"])
    require(np.isin(table["cue"], (0, 1)).all(), "P44 missing-cue replacement required")
    for key in ("prior", "current", "clause"):
        mask = table[key]
        require(
            mask.any(1).all() and not (mask & (table["ids"] < 0)).any()
            and (np.count_nonzero(np.diff(mask, axis=1), axis=1) <= 2).all()
            and not mask[:, 0].any() and not mask[:, -1].any(),
            "Empty or discontinuous reader span",
        )
    require(
        not (table["clause"] & ~table["prior"]).any()
        and (192 - table["prior"][:, ::-1].argmax(1) < table["current"].argmax(1)).all(),
        "Unexpected selection or message boundary",
    )
    lengths(table["plans"])
    views = table["plans"].reshape(n, 6, 256)
    require(
        all((views[:, i] != views[:, j]).any(1).all() for i in range(6) for j in range(i)),
        "Collapsed plan condition",
    )
    if split == "dev":
        lengths(table["baseline"])
        require((table["baseline"][:, 0] != table["baseline"][:, 1]).any(1).all(), "Identical P46 hints")
        return
    refs = table["targets"]
    count = lengths(refs)
    last = np.take_along_axis(refs, count[..., None] - 1, axis=-1)
    require(
        count.min() >= 2 and int(count.sum()) == 22104 and (last == STOPS[0]).all()
        and (np.isin(refs, STOPS).sum(-1) == 1).all() and (refs[:, 0] != refs[:, 1]).any(1).all(),
        "Wrong P46 training targets",
    )
    require(np.isin(table["state"], (0, 1, 2)).all(), "Unknown pointer label")
    for fold in range(FOLDS):
        require(
            np.array_equal(
                np.bincount(table["state"][table["fold"] == fold], minlength=3), [96, 96, 64],
            ),
            "Unbalanced opening fold",
        )


def ridge(train, state, folds, dev):
    require(
        train.ndim == dev.ndim == 2 and len(train) and len(dev) and train.shape[1] == dev.shape[1]
        and state.shape == folds.shape == (len(train),) and state.dtype == folds.dtype == np.int64
        and np.isin(state, (0, 1, 2)).all() and set(folds) == set(range(FOLDS)),
        "Bad pointer populations",
    )

    def unit(x):
        x = x.astype(np.float64)
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        require(np.isfinite(norm).all() and (norm > 0).all(), "Invalid clause state")
        return x / norm

    x, test = unit(train), unit(dev)
    y = np.eye(3)[state]

    def fit(keep):
        a, b = x[keep], y[keep]
        require((b.sum(0) > 0).all(), "Missing training class")
        u, v = a.mean(0), b.mean(0)
        z = a - u
        slope = z.T @ np.linalg.solve(z @ z.T + RIDGE * np.eye(len(z)), b - v)
        return np.vstack((slope, v - u @ slope))

    def predict(a, w):
        return (a @ w[:-1] + w[-1]).astype(np.float32)

    out = np.empty_like(y, dtype=np.float32)
    weights = []
    for fold in range(FOLDS):
        held = folds == fold
        w = fit(~held)
        weights.append(w)
        out[held] = predict(x[held], w)
    full = fit(slice(None))
    scores = predict(test, full)
    stack = np.stack([*weights, full])
    require(all(np.isfinite(a).all() for a in (out, scores, stack)), "Nonfinite pointer")
    return {"train_scores": out, "dev_scores": scores, "weights": stack}


def routes(outputs, split):
    state = outputs[split + "_scores"].argmax(1)
    margin = outputs[split + "_action"].mean(0, dtype=np.float32)
    require(np.isfinite(margin).all(), "Invalid P43 routing")
    return state, (margin > 0).astype(np.int64)


def views(table, predictions, split):
    state, act = routes(predictions, split)
    pos = np.arange(len(state))
    cards = table["plans"]
    primary = cards[pos, state, act]
    if split == "train":
        return primary
    return np.stack([
        table["baseline"][pos, act], primary,
        cards[pos, np.where(state == 2, 2, 1 - state), act], cards[pos, state, 1 - act],
    ])


def read(lm, readers, table):
    import torch
    import v6_grounded_extract as extract
    import v6_grounded_fit as fit

    require(
        (extract.TAP, extract.GROUP, fit.SEEDS) == (20, 16, (296311, 296312, 296313)),
        "Incorrect P43 settings",
    )
    features, _ = extract.collect(lm, {k: table[k] for k in READER}, [10533, 27083])
    action = fit.predict(readers, features)["attention"].numpy()
    repeat = fit.predict(readers, features)["attention"].numpy()
    require(
        action.shape == (3, len(table["ids"])) and action.dtype == np.float32 and np.isfinite(action).all()
        and action.tobytes() == repeat.tobytes(),
        "Invalid P43 scores or replay changed",
    )
    hidden = features["hidden"]
    mask = torch.from_numpy(table["clause"]).to(hidden.device)
    pooled = torch.cat([
        (x.float() * m[:, :, None]).sum(1) / m.sum(1, keepdim=True)
        for x, m in zip(hidden.split(64), mask.split(64), strict=True)
    ]).cpu().numpy()
    return pooled, action


def fit_adapter(lm, rows, refs):
    import torch
    import v6_free_reply_fit as fit

    require(
        (fit.BATCH, fit.EPOCHS, fit.INIT, fit.ORDER, fit.SCALE, fit.STOPS) == (8, 2, 296461, 296462, 128, STOPS),
        "Changed P46 training recipe",
    )
    rng = torch.Generator(device="cpu").manual_seed(fit.ORDER)
    orders = np.stack([torch.randperm(len(rows), generator=rng).numpy() for _ in range(fit.EPOCHS)])
    state, record = fit._fit(lm, rows, refs, orders, STOPS)
    return state, record, orders


def singletons(run, n):
    paths = np.empty((4, n, CAP), np.int64)
    repeat = np.empty((4, CAP), np.int64)
    clocks = np.empty((4, n, 3), np.int64)
    checks = np.empty(4, np.int64)
    for i in range(n):
        for j in range(4):
            arm = (i + j) % 4
            paths[arm, i], clocks[arm, i] = run(arm, i)
            if i == 0:
                repeat[arm], replay = run(arm, i)
                checks[arm] = replay[2]
                require(np.array_equal(paths[arm, i], repeat[arm]), "Fresh singleton replay changed")
    return {"paths": paths, "repeat": repeat, "clocks": clocks, "checks": checks}


def native(baseline, adapter, prompts):
    import torch
    import v6_free_reply_decode as decoder

    require(prompts.shape == (4, N["dev"], 256), "Four matched singleton panels required")
    modules, sizes = zip(*(
        decoder._inputs(model, rows, STOPS, CAP, 1)
        for model, rows in zip((baseline, adapter, adapter, adapter), prompts, strict=True)
    ), strict=True)
    device = modules[0][1].weight.device
    with torch.inference_mode(), torch.autocast(device.type, enabled=False):
        ids = torch.from_numpy(prompts).to(device)

        def one(arm, i):
            prefix = ids[arm, i:i + 1, :int(sizes[arm][i])]
            decoder._sync(device)
            start = time.perf_counter_ns()
            path, first, later, steps, polls = decoder._single(modules[arm], prefix, STOPS, CAP)
            elapsed = time.perf_counter_ns() - start
            require(steps == polls == int((path >= 0).sum()), "Unexpected singleton work")
            return path[0], (first, later, elapsed)

        return singletons(one, prompts.shape[1])


def run(lm, readers, old, baseline_record, train, dev, checkpoint):
    import torch
    import v6_free_reply_fit as fit

    validate(train, "train")
    validate(dev, "dev")
    metrics = {}
    output = {}
    features = []
    for split, table in (("train", train), ("dev", dev)):
        start = time.perf_counter_ns()
        state, output[split + "_action"] = read(lm, readers, table)
        metrics[split + "_reader_ns"] = time.perf_counter_ns() - start
        metrics[split + "_feature_sha"] = digest(state)
        features.append(state)
    start = time.perf_counter_ns()
    output.update(ridge(features[0], train["state"], train["fold"], features[1]))
    rows = views(train, output, "train")
    panels = views(dev, output, "dev")
    metrics["pointer_and_routing_ns"] = time.perf_counter_ns() - start
    metrics["train_prompt_sha"] = digest(rows)
    metrics["dev_prompt_sha"] = digest(panels)
    metrics["weights_sha"] = digest(output["weights"])
    start = time.perf_counter_ns()
    state, training, output["orders"] = fit_adapter(lm, rows, train["targets"])
    torch.cuda.synchronize()
    metrics["fit_ns"] = time.perf_counter_ns() - start
    require(
        all(training[k] == baseline_record[k] for k in ("initial", "order", "tokens", "updates", "parameters")),
        "P46 optimization budget changed",
    )
    torch.save(state, checkpoint)
    restored = torch.load(checkpoint, map_location="cpu", weights_only=True)
    adapter = fit.restore(lm, restored, training)
    baseline = fit.restore(lm, old, baseline_record)
    start = time.perf_counter_ns()
    output.update(native(baseline, adapter, panels))
    metrics["decode_ns"] = time.perf_counter_ns() - start
    return output, training, metrics


def uncertainty(scores, labels=None):
    top = scores.argmax(1)
    ordered = np.sort(scores.astype(np.float64), axis=1)
    gap = ordered[:, 2] - ordered[:, 1]
    p05, p50, p95 = np.quantile(gap, [0.05, 0.5, 0.95]).tolist()
    result = {
        "rows": len(scores), "predictions": np.bincount(top, minlength=3).tolist(),
        "gap": {"p05": p05, "median": p50, "p95": p95, "ties": int((gap == 0).sum()),
                "below_0.1": int((gap < 0.1).sum())},
    }
    if labels is not None:
        result.update({
            "correct": int((labels == top).sum()),
            "confusion_true_by_predicted": np.bincount(3 * labels + top, minlength=9).reshape(3, 3).tolist(),
            "errors_gap_below_0.1": int(((gap < 0.1) & (labels != top)).sum()),
        })
    return result


def teacher_cost(prompts, refs, orders):
    prefix = lengths(prompts)
    targets = lengths(refs)
    expanded = prefix[:, None] + targets - 1
    padded = expanded[orders.reshape(-1, 8)].max(axis=(1, 2))
    return {
        "prompt_tokens": int(prefix.sum()) * 4,
        "target_tokens": int(targets.sum()) * 2,
        "causal_input_positions": int(expanded.sum()) * 2,
        "padded_positions": int(padded.sum()) * 16,
        "max_context": int(padded.max()),
    }


def reader_cost(table):
    sizes = lengths(table["ids"])
    shortest = sizes.min()
    return {
        "rows": len(sizes), "prompt_tokens": int(sizes.sum()),
        "replay_tokens": int(shortest) * min(16, int((sizes == shortest).sum())),
    }


def timing_ns(ns):
    p50, p95 = np.quantile(ns, [0.50, 0.95]).tolist()
    return {"p50": p50, "p95": p95, "max": int(ns.max())}


def generation_cost(prefix, paths, repeat, clocks, checks, elapsed):
    count = lengths(paths)
    stop = np.take_along_axis(paths, count[..., None] - 1, axis=2)[..., 0]
    stopped = np.isin(stop, STOPS)
    require(
        (np.isin(paths, STOPS).sum(2) == stopped).all() and (stopped | (count == CAP)).all(),
        "Interrupted path or nonterminal stop",
    )
    require(np.array_equal(paths[:, 0], repeat), "Incorrect replay")
    first, later, wall = np.moveaxis(clocks, -1, 0)
    require(
        (first > 0).all() and (later >= 0).all() and ((later == 0) == (count == 1)).all()
        and (checks > 0).all() and (wall > 0).all()
        and (wall <= elapsed).all() and (first <= wall).all() and (later <= wall - first).all()
        and sum(map(int, wall.flat)) + sum(map(int, checks)) <= elapsed,
        "Inconsistent decode clocks",
    )
    panel = {}
    for i, arm in enumerate(ARMS):
        extra = int(count[i].sum()) - len(count[i])
        panel[arm] = {
            "rows": len(count[i]), "prompt_tokens": int(prefix[i].sum()),
            "generated_including_stop": int(count[i].sum()), "post_prefill_positions": extra,
            "replay_prompt_tokens": int(prefix[i, 0]), "replay_generated_tokens": int(count[i, 0]),
            "stops": {str(s): int((stop[i] == s).sum()) for s in STOPS},
            "capped": int((~stopped[i]).sum()), "replay_ns": int(checks[i]),
            "first_token_ns": timing_ns(first[i]), "response_ns": timing_ns(wall[i]),
            "mean_later_token_ns": int(later[i].sum()) / extra if extra else None,
            "total_ns": int(wall[i].sum()),
        }
    return panel


def check(train, dev, output, training, metrics, baseline):
    n = N["dev"]
    arrays(output, {
        "train_scores": (np.float32, (1024, 3)), "train_action": (np.float32, (3, 1024)),
        "dev_scores": (np.float32, (n, 3)), "dev_action": (np.float32, (3, n)),
        "weights": (np.float64, (5, WIDTH + 1, 3)), "orders": (np.int64, (2, 1024)),
        "paths": (np.int64, (4, n, CAP)), "repeat": (np.int64, (4, CAP)),
        "clocks": (np.int64, (4, n, 3)), "checks": (np.int64, (4,)),
    })
    hashes = {"train_feature_sha", "dev_feature_sha", "train_prompt_sha", "dev_prompt_sha", "weights_sha"}
    require(
        set(metrics) == set(PHASES) | hashes
        and all(type(metrics[k]) is int and 0 < metrics[k] <= 1200 * 10**9 for k in PHASES)
        and all(re.fullmatch("[0-9a-f]{64}", metrics[k]) for k in hashes),
        "Invalid run clocks or fingerprints",
    )
    orders = output["orders"]
    positive = [*training["epoch_mean_ce"], training["max_grad_norm"]]
    require(
        set(training) == set(baseline)
        and all(training[k] == baseline[k] for k in ("order", "initial", "parameters", "updates", "tokens"))
        and training["order"] == digest(orders) and (np.sort(orders, axis=1) == np.arange(1024)).all()
        and len(positive) == 3 and all(type(x) is float and math.isfinite(x) and x > 0 for x in positive)
        and re.fullmatch("[0-9a-f]{64}", training["final"]) and training["final"] != training["initial"],
        "Wrong order, adapter or training budget",
    )
    w = output["weights"]
    require(
        digest(w) == metrics["weights_sha"] and np.allclose(w[:, :-1].sum(-1), 0, atol=1e-7)
        and np.allclose(w[:, -1].sum(-1), 1, atol=1e-7)
        and all(np.allclose(output[s + "_scores"].sum(1), 1, atol=1e-5) for s in N),
        "Wrong ridge scores or parameters",
    )
    a = views(train, output, "train")
    b = views(dev, output, "dev")
    require(
        digest(a) == metrics["train_prompt_sha"] and digest(b) == metrics["dev_prompt_sha"],
        "Changed prompt routing",
    )
    none = routes(output, "dev")[0] == 2
    require(
        np.array_equal(output["paths"][1, none], output["paths"][2, none]),
        "No-op swap changed singleton generation",
    )
    costs = generation_cost(
        lengths(b), output["paths"], output["repeat"], output["clocks"], output["checks"], metrics["decode_ns"],
    )
    state = train["state"]
    scores = output["train_scores"]
    return {
        "decoding": costs, "reader": {"train": reader_cost(train), "dev": reader_cost(dev)},
        "pointer_minus_baseline_prefill_tokens": costs["pointer"]["prompt_tokens"] - costs["baseline"]["prompt_tokens"],
        "fit": teacher_cost(a, train["targets"], orders),
        "pointer": {
            "training_oof": uncertainty(scores, state),
            "by_fold": [
                uncertainty(scores[train["fold"] == i], state[train["fold"] == i]) for i in range(FOLDS)
            ],
            "dev_blind": uncertainty(output["dev_scores"]),
        },
        "predicted_none_swap_identity_rows": int(none.sum()),
    }
