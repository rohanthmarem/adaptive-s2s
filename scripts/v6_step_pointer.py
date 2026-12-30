import math
import re
import time

import numpy as np

if __package__:
    from scripts import v6_fact_pointer as old
else:
    import v6_fact_pointer as old


STRATA = ("seen", "extra")
SPLITS = ("train", *STRATA)
ROWS = {"train": 1024, "seen": 64, "extra": 64}
WORDS = 16
TAIL = 64
WIDTH = 4096
RIDGE = 0.1
PAD = -1e9
PHASES = ("prefix_ns", "rank_ns", "reader_ns", "route_ns", "fit_ns", "decode_ns")
ORDER = ((0, 1, 2, 3), (1, 0, 3, 2), (2, 3, 0, 1), (3, 2, 1, 0))
require = old.require


def groups(table):
    _, rows, indices, repeats = np.unique(
        table["history"], axis=0, return_index=True, return_inverse=True, return_counts=True,
    )
    ix = indices.reshape(-1)
    require((repeats == 16).all(), "Expected sixteen instances per literal prefix")
    for key in ("words", "start", "fold"):
        if key in table:
            require(np.array_equal(table[key][rows][ix], table[key]), "Inconsistent prefix annotations")
    return rows, ix


def validate(table, split):
    n = ROWS[split]
    layout = {
        "history": (np.int64, (n, 192)), "words": (np.int64, (n, WORDS, 2)),
        "head": (np.int64, (n, 256)), "cards": (np.int32, (n, WORDS, 3, 2, TAIL)),
    }
    if split == "train":
        layout.update(targets=(np.int64, (n, 2, 48)), fold=(np.int64, (n,)), start=(np.int64, (n,)))
    else:
        layout["plans"] = (np.int64, (n, 3, 2, 256))
    if split == "extra":
        layout.update({
            "ids": (np.int64, (n, 192)), "cue": (np.int64, (n,)),
            "ridge": (np.float64, (1025, 3)),
            **{k: (bool, (n, 192)) for k in ("prior", "current", "clause")},
        })
    else:
        layout.update(scores=(np.float32, (n, 3)), action=(np.float32, (3, n)))
    old.arrays(table, layout)
    start, end = np.moveaxis(table["words"], -1, 0)
    valid = start >= 0
    sizes = old.lengths(table["history"])
    require(
        (valid.sum(1) >= 3).all() and not (valid[:, 1:] & ~valid[:, :-1]).any()
        and (table["words"][~valid] == -1).all()
        and (start[valid] > 0).all() and (end[valid] > start[valid]).all()
        and (end.max(1) == sizes).all() and not ((start[:, 1:] < end[:, :-1]) & valid[:, 1:]).any(),
        "Missing, reversed or overlapping word boundaries",
    )
    rows, _ = groups(table)
    cards = table["cards"]
    flat = cards[valid]
    lengths = old.lengths(flat)
    head = old.lengths(table["head"])
    variants = flat.reshape(-1, 6, TAIL)
    require(
        (cards[~valid] == -1).all()
        and (head[np.nonzero(valid)[0], None, None] + lengths <= 256).all()
        and np.array_equal(flat[:, 2], cards[np.nonzero(valid)[0], 0, 2])
        and all((variants[:, i] != variants[:, j]).any(1).all() for i in range(6) for j in range(i)),
        "Changed, collapsed or overflowing hypothesis",
    )
    if split == "train":
        y = table["start"]
        require(
            ((0 <= y) & (y < valid.sum(1))).all()
            and np.array_equal(np.sort(table["fold"][rows]), np.repeat(np.arange(4), 16)),
            "Incomplete out-of-fold training labels",
        )
        target = table["targets"]
        count = old.lengths(target)
        require(
            count.min() >= 2 and int(count.sum()) == 22104
            and (np.take_along_axis(target, count[..., None] - 1, axis=2) == old.STOPS[0]).all()
            and (np.isin(target, old.STOPS).sum(2) == 1).all()
            and (target[:, 0] != target[:, 1]).any(1).all(),
            "P46 reference budget or stops changed",
        )
    else:
        old.lengths(table["plans"])
    if split == "extra":
        old.lengths(table["ids"])
        require(
            np.isin(table["cue"], (0, 1)).all()
            and np.array_equal(table["ids"][table["history"] >= 0], table["history"][table["history"] >= 0])
            and table["clause"].any(1).all() and not (table["clause"] & ~table["prior"]).any()
            and (table["clause"].argmax(1) > sizes).all()
            and np.allclose(table["ridge"][:-1].sum(1), 0, atol=1e-7)
            and abs(table["ridge"][-1].sum() - 1) < 1e-7,
            "Unexpected extension selector or reader",
        )
    else:
        require(np.allclose(table["scores"].sum(1), 1, atol=1e-5), "Invalid D36 pointer scores")


def prefix_features(lm, table):
    import torch
    import v6_grounded_extract as extract

    require((extract.TAP, extract.GROUP) == (20, 16), "Changed Qwen extraction settings")
    rows, _ = groups(table)
    ids = table["history"][rows]
    lengths = old.lengths(ids)
    offsets = table["words"][rows]
    device = lm.get_input_embeddings().weight.device
    vectors = np.zeros((*offsets.shape[:2], WIDTH), np.float32)
    checks = 0
    with torch.inference_mode(), torch.autocast(device.type, enabled=False):
        probes = torch.tensor([10533, 27083], device=device)
        for index, (size, points) in enumerate(extract.groups(lengths)):
            tokens = torch.from_numpy(ids[points, :size].copy()).to(device)
            delta, hidden = extract._forward(lm, tokens, probes, True)
            if index == 0:
                repeated, again = extract._forward(lm, tokens, probes, True)
                require(torch.equal(delta, repeated) and torch.equal(hidden, again), "Prefix replay changed")
                checks = int(tokens.numel())
            embed = lm.get_input_embeddings()(tokens).float()
            words = offsets[points]
            r, c = np.nonzero(words[..., 0] >= 0)
            left, right = words[r, c].T
            batch, begin, end = [torch.as_tensor(a.copy(), device=device) for a in (r, left, right)]
            before = hidden[batch, begin - 1].float()
            last = hidden[batch, end - 1].float()
            sums = embed.cumsum(1)
            mean = (sums[batch, end - 1] - sums[batch, begin - 1]) / (end - begin)[:, None]
            parts = [torch.nn.functional.normalize(x) for x in (before, last, last - before, mean)]
            vectors[points[r], c] = (torch.cat(parts, 1) / 2).cpu().numpy()
    mask = offsets[..., 0] >= 0
    x = vectors[mask].astype(np.float64)
    require(np.allclose((x * x).sum(1), 1, atol=1e-5), "Nonfinite or empty word feature")
    return x, checks


def blocks(table):
    rows, mapping = groups(table)
    sizes = (table["words"][rows, :, 0] >= 0).sum(1)
    return rows, mapping, sizes


def pair_design(sizes, labels, keep):
    require(
        sizes.shape == labels.shape == keep.shape and keep.dtype == bool and keep.any()
        and (sizes > 1).all() and ((0 <= labels) & (labels < sizes)).all(),
        "Invalid training boundaries",
    )
    starts = np.cumsum(sizes) - sizes
    group = np.repeat(np.arange(len(sizes)), sizes)
    good = starts + labels
    other = np.flatnonzero(keep[group] & (np.arange(len(group)) != good[group]))
    weight = 1.0 / np.sqrt(sizes[group[other]] - 1)
    return good[group[other]], other, weight


def ranker(kernel, sizes, labels, keep):
    a, b, weight = pair_design(sizes, labels, keep)
    parts = kernel[a] - kernel[b]
    gram = (parts[:, a] - parts[:, b]) * weight[:, None] * weight[None, :]
    alpha = np.linalg.solve(gram + RIDGE * np.eye(len(a)), weight) * weight
    dual = np.zeros(len(kernel))
    np.add.at(dual, a, alpha)
    dual[b] = -alpha
    return dual


def crossfit(kernel, sizes, labels, folds):
    require(
        kernel.shape == (sizes.sum(), sizes.sum()) and folds.shape == sizes.shape
        and set(folds) == set(range(4)) and np.isfinite(kernel).all(),
        "Incomplete opening folds or training kernel",
    )
    return np.stack([
        ranker(kernel, sizes, labels, folds != held)
        for held in range(5)
    ])


def scores(kernel, sizes, mapping, dual, folds=None):
    weights = dual[-1] if folds is None else dual[folds].repeat(sizes, axis=0)
    logits = (kernel @ weights if folds is None else np.einsum("ij,ij->i", kernel, weights))
    require(np.isfinite(logits).all() and (np.abs(logits) < -PAD / 2).all(), "Invalid span scores")
    out = np.full((len(sizes), WORDS), PAD, np.float32)
    out[np.arange(WORDS) < sizes[:, None]] = logits
    return out[mapping]


def span_fit(tables, features):
    train = tables["train"]
    rows, _, sizes = blocks(train)
    x = features["train"]
    kernel = x @ x.T
    dual = crossfit(kernel, sizes, train["start"][rows], train["fold"][rows])
    outputs = {"dual": dual, "weights": dual @ x}
    for key in SPLITS:
        local, mapping, count = blocks(tables[key])
        fold = train["fold"][local] if key == "train" else None
        gram = kernel if key == "train" else features[key] @ x.T
        outputs[key + "_kernel"] = gram
        outputs[key + "_span"] = scores(gram, count, mapping, dual, fold)
    return outputs


def extension(table, pooled):
    norms = np.linalg.norm(pooled.astype(np.float64), axis=1, keepdims=True)
    require(np.isfinite(norms).all() and (norms > 0).all(), "Invalid extension reader state")
    w = table["ridge"]
    return ((pooled / norms) @ w[:-1] + w[-1]).astype(np.float32)


def routing(table, split, output):
    if split == "extra":
        return {"dev_scores": output["extra_scores"], "dev_action": output["extra_action"]}
    return {"dev_scores": table["scores"], "dev_action": table["action"]}


def compose(table, start, state, action):
    rows = np.arange(len(start))
    require(
        start.shape == state.shape == action.shape == (len(table["head"]),)
        and np.isin(state, (0, 1, 2)).all() and np.isin(action, (0, 1)).all()
        and ((0 <= start) & (start < WORDS)).all() and (table["words"][rows, start, 0] >= 0).all(),
        "Invalid predicted plan",
    )
    tail = table["cards"][rows, start, state, action]
    counts = old.lengths(tail)
    initial = old.lengths(table["head"])
    require((initial + counts <= 256).all(), "Truncated plan")
    result = table["head"].copy()
    i, j = np.nonzero(tail >= 0)
    result[i, initial[i] + j] = tail[i, j]
    return result


def views(table, split, output):
    state, act = old.routes(routing(table, split, output), "dev")
    selected = output[split + "_span"].argmax(1)
    primary = compose(table, selected, state, act)
    if split == "train":
        return primary
    baseline = table["plans"][np.arange(len(state)), state, act]
    swap = compose(table, selected, np.where(state == 2, 2, 1 - state), act)
    flip = compose(table, selected, state, 1 - act)
    require(
        np.array_equal((primary == swap).all(1), state == 2) and (primary != flip).any(1).all(),
        "Collapsed control prompts",
    )
    return np.stack((baseline, primary, swap, flip))


def adjacent(one):
    paths = np.empty((4, 64, old.CAP), np.int64)
    repeat = np.empty((4, old.CAP), np.int64)
    clocks = np.empty((4, 64, 3), np.int64)
    checks = np.empty(4, np.int64)
    for i in range(64):
        for arm in ORDER[i % 4]:
            paths[arm, i], clocks[arm, i] = one(arm, i)
        if i == 0:
            for arm in range(4):
                repeat[arm], sample = one(arm, i)
                checks[arm] = sample[2]
                require(np.array_equal(paths[arm, i], repeat[arm]), "Fresh singleton replay changed")
    return {"paths": paths, "repeat": repeat, "clocks": clocks, "checks": checks}


def native(baseline, adapter, prompts):
    import torch
    import v6_free_reply_decode as decoder

    require(prompts.shape == (4, 64, 256), "Expected matched full singleton panels")
    modules, sizes = zip(*(
        decoder._inputs(model, ids, old.STOPS, old.CAP, 1)
        for model, ids in zip((baseline, adapter, adapter, adapter), prompts, strict=True)
    ), strict=True)
    device = modules[0][1].weight.device
    with torch.inference_mode(), torch.autocast(device.type, enabled=False):
        ids = torch.from_numpy(prompts).to(device)

        def one(arm, i):
            prefix = ids[arm, i:i + 1, :int(sizes[arm][i])]
            decoder._sync(device)
            before = time.perf_counter_ns()
            path, first, later, steps, polls = decoder._single(modules[arm], prefix, old.STOPS, old.CAP)
            elapsed = time.perf_counter_ns() - before
            require(steps == polls == int((path >= 0).sum()), "Unexpected singleton work")
            return path[0], (first, later, elapsed)

        return adjacent(one)


def run(lm, readers, baseline_state, baseline_record, tables, checkpoint):
    import torch
    import v6_free_reply_fit as fit

    metrics = {}
    features = {}
    start = time.perf_counter_ns()
    for key in SPLITS:
        features[key], metrics[key + "_replay_tokens"] = prefix_features(lm, tables[key])
        metrics[key + "_feature_sha"] = old.digest(features[key])
    metrics["prefix_ns"] = time.perf_counter_ns() - start
    start = time.perf_counter_ns()
    output = span_fit(tables, features)
    metrics["weights_sha"] = old.digest(output["weights"])
    metrics["rank_ns"] = time.perf_counter_ns() - start
    start = time.perf_counter_ns()
    extra = tables["extra"]
    pooled, output["extra_action"] = old.read(lm, readers, extra)
    output["extra_pooled"] = pooled
    output["extra_scores"] = extension(extra, pooled)
    metrics["reader_ns"] = time.perf_counter_ns() - start
    start = time.perf_counter_ns()
    cards = {}
    for key, table in tables.items():
        cards[key] = views(table, key, output)
        metrics[key + "_prompt_sha"] = old.digest(cards[key])
    metrics["route_ns"] = time.perf_counter_ns() - start
    start = time.perf_counter_ns()
    state, record, output["orders"] = old.fit_adapter(lm, cards["train"], tables["train"]["targets"])
    torch.cuda.synchronize()
    metrics["fit_ns"] = time.perf_counter_ns() - start
    training_budget(record, baseline_record, output["orders"])
    torch.save(state, checkpoint)
    adapter = fit.restore(lm, torch.load(checkpoint, map_location="cpu", weights_only=True), record)
    baseline = fit.restore(lm, baseline_state, baseline_record)
    start = time.perf_counter_ns()
    for key in STRATA:
        now = time.perf_counter_ns()
        decoded = native(baseline, adapter, cards[key])
        metrics[key + "_native_ns"] = time.perf_counter_ns() - now
        output.update({key + "_" + k: v for k, v in decoded.items()})
    metrics["decode_ns"] = time.perf_counter_ns() - start
    return output, record, metrics


def training_budget(record, baseline, orders):
    require(
        set(record) == set(baseline)
        and all(record[k] == baseline[k] for k in ("order", "initial", "parameters", "updates", "tokens"))
        and record["order"] == old.digest(orders) and (np.sort(orders, axis=1) == np.arange(1024)).all()
        and len(record["epoch_mean_ce"]) == 2
        and all(type(x) is float and math.isfinite(x) and x > 0
                for x in [*record["epoch_mean_ce"], record["max_grad_norm"]])
        and re.fullmatch("[0-9a-f]{64}", record["final"])
        and record["final"] not in {record["initial"], baseline["final"]},
        "Training budget, order or learned state changed",
    )


def output_layout(tables):
    count = {key: int(blocks(table)[2].sum()) for key, table in tables.items()}
    total = count["train"]
    layout = {
        "orders": (np.int64, (2, 1024)), "dual": (np.float64, (5, total)),
        "weights": (np.float64, (5, WIDTH)), "extra_action": (np.float32, (3, 64)),
        "extra_scores": (np.float32, (64, 3)), "extra_pooled": (np.float32, (64, 1024)),
    }
    for key in SPLITS:
        layout[key + "_kernel"] = (np.float64, (count[key], total))
        layout[key + "_span"] = (np.float32, (ROWS[key], WORDS))
    for key in STRATA:
        for name, shape in (("paths", (4, 64, 48)), ("repeat", (4, 48)), ("clocks", (4, 64, 3)), ("checks", (4,))):
            layout[key + "_" + name] = (np.int64, shape)
    return layout


def audit_ridge(train, output):
    rows, _, sizes = blocks(train)
    y, folds = train["start"][rows], train["fold"][rows]
    kernel, dual = output["train_kernel"], output["dual"]
    weights = output["weights"]
    require(
        np.allclose(kernel, kernel.T, atol=1e-10) and np.allclose(np.diag(kernel), 1, atol=1e-5)
        and np.allclose(weights @ weights.T, dual @ kernel @ dual.T, rtol=1e-7, atol=1e-7),
        "Invalid training kernel or primal weights",
    )
    for held, vector in enumerate(dual):
        a, b, w = pair_design(sizes, y, folds != held)
        prediction = kernel @ vector
        flow = (1.0 - prediction[a] + prediction[b]) * w**2 / RIDGE
        recovered = np.zeros_like(vector)
        np.add.at(recovered, a, flow)
        recovered[b] = -flow
        require(
            np.array_equal(vector[np.repeat(folds == held, sizes)], np.zeros(int(sizes[folds == held].sum())))
            and np.allclose(recovered, vector, rtol=1e-7, atol=1e-7),
            "Fold contamination or incorrect pairwise ridge",
        )


def rank_summary(table, key, output):
    rows, mapping, sizes = blocks(table)
    train = key == "train"
    fold = table["fold"][rows] if train else None
    gram = output[key + "_kernel"]
    rank = output[key + "_span"]
    expected = scores(gram, sizes, mapping, output["dual"], fold)
    require(
        (np.abs(gram) <= 1.0001).all() and np.allclose(expected, rank, atol=1e-6, rtol=1e-6)
        and np.array_equal(expected.argmax(1), rank.argmax(1)),
        "Changed word boundary routing",
    )
    ix = rank[rows].argmax(1)
    ordered = np.sort(rank[rows].astype(np.float64), axis=1)
    gap = ordered[:, -1] - ordered[:, -2]
    report = {
        "unique_prefixes": len(rows), "rows": len(mapping), "word_candidates": int(sizes.sum()),
        "ties": int((gap == 0).sum()), "gap_p05_p50_p95": np.quantile(gap, [0.05, 0.5, 0.95]).tolist(),
        "single_word": int((ix == sizes - 1).sum()), "full_prefix": int((ix == 0).sum()),
    }
    if train:
        diff = ix - table["start"][rows]
        report.update(
            exact=int((diff == 0).sum()), too_early=int((diff < 0).sum()), too_late=int((diff > 0).sum()),
            exact_by_fold=[int((diff[fold == f] == 0).sum()) for f in range(4)],
        )
    return report


def check(tables, output, record, metrics, baseline):
    old.arrays(output, output_layout(tables))
    hashes = {"weights_sha"} | {s + end for s in SPLITS for end in ("_prompt_sha", "_feature_sha")}
    clocks = set(PHASES) | {s + "_native_ns" for s in STRATA}
    require(
        set(metrics) == clocks | hashes | {s + "_replay_tokens" for s in SPLITS}
        and all(type(metrics[k]) is int and 0 < metrics[k] < 1380 * 10**9 for k in clocks)
        and sum(metrics[s + "_native_ns"] for s in STRATA) <= metrics["decode_ns"]
        and all(re.fullmatch(r"[0-9a-f]{64}", metrics[k]) for k in hashes)
        and metrics["weights_sha"] == old.digest(output["weights"]),
        "Invalid timing or digest",
    )
    train = tables["train"]
    training_budget(record, baseline, output["orders"])
    audit_ridge(train, output)
    recomputed = extension(tables["extra"], output["extra_pooled"])
    require(
        np.allclose(output["extra_scores"], recomputed, rtol=1e-6, atol=1e-6)
        and np.array_equal(output["extra_scores"].argmax(1), recomputed.argmax(1)),
        "Changed D36 extension pointer",
    )
    spans = {}
    costs = {}
    for key, table in tables.items():
        rows, _ = groups(table)
        sizes = old.lengths(table["history"][rows])
        replay = int(sizes.min()) * min(16, int((sizes == sizes.min()).sum()))
        require(metrics[key + "_replay_tokens"] == replay, "Prefix replay work changed")
        spans[key] = rank_summary(table, key, output) | {
            "prefix_tokens": int(sizes.sum()), "replay_tokens": replay,
        }
        prompts = views(table, key, output)
        require(metrics[key + "_prompt_sha"] == old.digest(prompts), "Changed routed prompts")
        if key == "train":
            teacher = old.teacher_cost(prompts, train["targets"], output["orders"])
            continue
        paths = output[key + "_paths"]
        state, _ = old.routes(routing(table, key, output), "dev")
        none = state == 2
        require(np.array_equal(paths[1, none], paths[2, none]), "No-op slot control changed")
        panel = old.generation_cost(
            old.lengths(prompts), paths, output[key + "_repeat"], output[key + "_clocks"],
            output[key + "_checks"], metrics[key + "_native_ns"],
        )
        costs[key] = {
            "decoding": panel, "none_identity": int(none.sum()),
            "extra_prefill": panel["pointer"]["prompt_tokens"] - panel["baseline"]["prompt_tokens"],
            "selector": old.uncertainty(routing(table, key, output)["dev_scores"]),
        }
    return {"span": spans, "extension_reader": old.reader_cost(tables["extra"]), "fit": teacher, "strata": costs}
