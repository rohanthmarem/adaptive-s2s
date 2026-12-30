import math
import re
import time

import numpy as np

if __package__:
    from scripts import v6_fact_pointer as old
    from scripts import v6_step_pointer as step
else:
    import v6_fact_pointer as old
    import v6_step_pointer as step


require = old.require
ROWS = {"train": 768, "probe": 256}
ARMS = ("uniform", "weighted")
ALPHA = 0.25
BLIND = frozenset((*old.READER, "clause", "history", "words", "head", "cards"))
LABELS = frozenset(("state", "start", "fold", "targets", "identifier"))
HEX = re.compile("[0-9a-f]{64}")


def layout(name):
    n = ROWS[name]
    fields = {
        "ids": (np.int64, (n, 192)), "cue": (np.int64, (n,)),
        **{k: (bool, (n, 192)) for k in ("prior", "current", "clause")},
        "history": (np.int64, (n, 192)), "words": (np.int64, (n, step.WORDS, 2)),
        "head": (np.int64, (n, 256)), "cards": (np.int32, (n, step.WORDS, 3, 2, step.TAIL)),
    }

    if name == "train":
        fields.update({
            "targets": (np.int64, (n, 2, old.CAP)), "identifier": (bool, (n, 2, old.CAP)),
            **{k: (np.int64, (n,)) for k in ("start", "state", "fold")},
        })
    return fields


def validate_references(targets, identifier, state):
    counts = old.lengths(targets)
    eos = np.take_along_axis(targets, counts[..., None] - 1, axis=2)
    require(
        counts.min() >= 2 and (eos == old.STOPS[0]).all()
        and (np.isin(targets, old.STOPS).sum(2) == 1).all()
        and (targets[:, 0] != targets[:, 1]).any(1).all() and np.isin(state, (0, 1, 2)).all(),
        "Missing distinct training references, state or natural stop",
    )

    marked = identifier.sum(2)
    first = identifier.argmax(2)
    require(
        ((marked > 0) == (state != 2)[:, None]).all() and (marked <= 3).all()
        and (marked[:, 0] == marked[:, 1]).all()
        and ((first + marked) < counts).all()
        and (np.logical_and(identifier, targets >= min(old.STOPS)).sum() == 0)
        and np.array_equal(
            targets[:, 0][identifier[:, 0]], targets[:, 1][identifier[:, 1]],
        )
        and (np.logical_or(~identifier, np.arange(targets.shape[2]) < (first + marked)[..., None])).all(),
        "Identifier spans do not match both training replies or touch stops",
    )


def validate(table, name):
    old.arrays(table, layout(name))
    ids = table["ids"]
    old.lengths(ids)
    size = old.lengths(table["history"])
    visible = table["history"] >= 0
    require(
        np.isin(table["cue"], (0, 1)).all()
        and np.array_equal(ids[visible], table["history"][visible])
        and np.array_equal(table["head"][:, :192][visible], ids[visible]),
        "Unresolved cue or history mismatch",
    )
    for key in ("prior", "current", "clause"):
        mask = table[key]
        require(
            mask.any(1).all() and not (mask & (ids < 0)).any()
            and (np.count_nonzero(np.diff(mask, axis=1), axis=1) == 2).all()
            and not mask[:, 0].any() and not mask[:, -1].any(),
            "Empty or broken reader span",
        )
    require(
        not (table["clause"] & ~table["prior"]).any()
        and (table["clause"].argmax(1) > size).all()
        and (192 - table["prior"][:, ::-1].argmax(1) < table["current"].argmax(1)).all(),
        "Misplaced prior selection",
    )
    start, end = np.moveaxis(table["words"], -1, 0)
    valid = start >= 0
    require(
        (valid.sum(1) >= 3).all() and not (valid[:, 1:] & ~valid[:, :-1]).any()
        and (table["words"][~valid] == -1).all()
        and (start[valid] > 0).all() and (end[valid] > start[valid]).all()
        and (end.max(1) == size).all() and not ((start[:, 1:] < end[:, :-1]) & valid[:, 1:]).any(),
        "Ambiguous prefix boundaries",
    )
    rows, index = step.groups(table)
    cards = table["cards"]
    flat = cards[valid]
    lengths = old.lengths(flat)
    head = old.lengths(table["head"])
    variants = flat.reshape(-1, 6, step.TAIL)
    require(
        (cards[~valid] == -1).all()
        and (head[np.nonzero(valid)[0], None, None] + lengths <= 256).all()
        and np.array_equal(flat[:, 2], cards[np.nonzero(valid)[0], 0, 2])
        and all((variants[:, i] != variants[:, j]).any(1).all() for i in range(6) for j in range(i)),
        "Collapsed, truncated or missing hypothesis",
    )
    if name == "train":
        selected = table["start"]
        require(
            ((0 <= selected) & (selected < valid.sum(1))).all()
            and np.array_equal(np.sort(table["fold"][rows]), np.repeat(np.arange(4), 12)),
            "Bad refit label or opening fold",
        )
        validate_references(table["targets"], table["identifier"], table["state"])
        require(
            all(np.array_equal(np.bincount(table["state"][index == i], minlength=3), [6, 6, 4])
                for i in range(len(rows))),
            "Lost training states",
        )


def packets(tables):
    require(tables.keys() == ROWS.keys(), "Unexpected D41 split")
    for name, table in tables.items():
        validate(table, name)
    all_prefixes = np.concatenate([tables[k]["history"] for k in ROWS])
    require(len(np.unique(all_prefixes, axis=0)) == 64, "Overlapping train and probe prefixes")


def token_weights(lengths, marked, rr, cc):
    n = marked.sum(1)
    share = np.where(n[rr] > 0, ALPHA, 0.0)
    ordinary = (1.0 - share) / lengths[rr]
    extra = share * marked[rr, cc] / np.maximum(n[rr], 1)
    return (ordinary + extra).astype(np.float32)


def weighted_loss(model, prompts, targets, identifier):
    import torch
    import v6_free_reply_fit as fit

    head = fit._tied_head(model)
    replies = targets.reshape(-1, old.CAP)
    starts = np.repeat(fit._lengths(prompts, len(head.weight)), 2)
    lengths = fit._lengths(replies, len(head.weight))
    rows = np.full((len(replies), int((starts + lengths).max()) - 1), old.STOPS[1], np.int64)
    for i, (start, size) in enumerate(zip(starts, lengths, strict=True)):
        rows[i, :start] = prompts[i // 2, :start]
        rows[i, start:start + size - 1] = replies[i, :size - 1]
    rr, cc = np.nonzero(replies >= 0)
    device = head.weight.device
    token_ids = torch.from_numpy(rows).to(device)
    labels = torch.from_numpy(replies[rr, cc]).to(device)
    weights = torch.from_numpy(token_weights(lengths, identifier.reshape(replies.shape), rr, cc)).to(device)
    pos = torch.from_numpy(rr * rows.shape[1] + starts[rr] + cc - 1).to(device)
    embeds = model.get_input_embeddings()(token_ids)
    hidden = model.model(inputs_embeds=embeds, use_cache=False).last_hidden_state
    states = hidden.flatten(0, 1).index_select(0, pos)
    values = [
        fit.checkpoint(fit._logp, head, h, y, use_reentrant=False, preserve_rng_state=False)
        for h, y in zip(states.split(64), labels.split(64), strict=True)
    ]
    return -torch.dot(torch.cat(values), weights) / len(replies)


def weighted_fit(lm, prompts, train, orders):
    import torch
    import v6_free_reply_fit as fit

    adapter = fit.Reversal(lm, seed=fit.INIT)
    start = fit.fingerprint(adapter.export())
    model = adapter.bind(lm)
    params = tuple(adapter.parameters())
    optimizer = torch.optim.AdamW(params, lr=0.001, weight_decay=0.01, foreach=False)
    losses, norms = [], []
    for order in orders:
        stats = []
        for rows in order.reshape(-1, fit.BATCH):
            optimizer.zero_grad(set_to_none=True)
            ce = weighted_loss(model, prompts[rows], train["targets"][rows], train["identifier"][rows])
            (ce * fit.SCALE).backward()
            for p in params:
                p.grad.div_(fit.SCALE)
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            if not (torch.isfinite(ce) & (ce > 0) & (norm > 0)):
                raise FloatingPointError("Invalid weighted teacher loss or gradient")
            stats.append(ce.detach())
            norms.append(norm.detach())
            optimizer.step()
        losses.append(float(torch.stack(stats).mean()))
    optimizer.zero_grad(set_to_none=True)
    state = adapter.export()
    if any(not p.isfinite().all() for p in state.values()) or fit.fingerprint(state) == start:
        raise FloatingPointError("Invalid weighted adapter")
    return state, {
        "initial": start, "final": fit.fingerprint(state), "order": old.digest(orders),
        "parameters": sum(p.numel() for p in params), "updates": len(norms), "epoch_mean_ce": losses,
        "tokens": int((train["targets"] >= 0).sum()) * len(orders), "max_grad_norm": float(torch.stack(norms).max()),
    }


def train_routes(table, x, pooled, action):
    rows, mapping, sizes = step.blocks(table)
    folds = table["fold"][rows]
    kernel = x @ x.T
    dual = step.crossfit(kernel, sizes, table["start"][rows], folds)
    selector = old.ridge(pooled, table["state"], table["fold"], pooled[:1])
    return {
        "dual": dual, "weights": dual @ x, "ridge": selector["weights"],
        "train_kernel": kernel, "train_span": step.scores(kernel, sizes, mapping, dual, folds),
        "train_pooled": pooled, "train_scores": selector["train_scores"], "train_action": action,
    }


def apply_routes(table, x, train_x, fitted, pooled, action):
    require(table.keys() == BLIND, "Forbidden probe fields")
    _, mapping, sizes = step.blocks(table)
    kernel = x @ train_x.T
    return {
        "probe_kernel": kernel, "probe_span": step.scores(kernel, sizes, mapping, fitted["dual"]),
        "probe_action": action, "probe_pooled": pooled,
        "probe_scores": step.extension({"ridge": fitted["ridge"][-1]}, pooled),
    }


def plan(table, outputs, name):
    state, act = old.routes(outputs, name)
    start = outputs[name + "_span"].argmax(1)
    return step.compose(table, start, state, act)


def adjacent(one, count):
    paths = np.empty((2, count, old.CAP), np.int64)
    clocks = np.empty((2, count, 3), np.int64)
    forwards = np.empty((2, count), np.int64)
    order = np.empty((count, 2), np.int64)
    for i in range(count):
        for j, arm in enumerate((i % 2, 1 - i % 2)):
            order[i, j] = arm
            paths[arm, i], clocks[arm, i], forwards[arm, i] = one(arm, i)
    return {"paths": paths, "clocks": clocks, "forwards": forwards, "sequence": order}


def run(lm, readers, tables, out):
    import torch
    import v6_free_reply_decode as decode
    import v6_free_reply_fit as fit
    import v6_reply_reduction as audit

    packets(tables)
    train = tables["train"]
    stats, metrics, arrays, prompts, models = {}, {}, {}, {}, {}

    def begin():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        return time.perf_counter_ns()

    def finish(start, key):
        torch.cuda.synchronize()
        metrics[key + "_ns"] = time.perf_counter_ns() - start
        metrics[key + "_bytes"] = torch.cuda.max_memory_allocated()

    start = begin()
    train_x, metrics["train_replay"] = step.prefix_features(lm, train)
    arrays.update(train_routes(train, train_x, *old.read(lm, readers, train)))
    prompts["train"] = plan(train, arrays, "train")
    finish(start, "train_route")
    metrics["train_prompt_sha"] = old.digest(prompts["train"])
    print("training_routes", metrics["train_route_ns"], flush=True)

    for arm in ARMS:
        start = begin()
        if arm == "uniform":
            state, stats[arm], arrays["orders"] = old.fit_adapter(lm, prompts["train"], train["targets"])
        else:
            state, stats[arm] = weighted_fit(lm, prompts["train"], train, arrays["orders"])
        finish(start, arm + "_fit")
        path = out / (arm + ".pt")
        with path.open("xb") as handle:
            torch.save(state, handle)
        models[arm] = fit.restore(lm, torch.load(path, map_location="cpu", weights_only=True), stats[arm])
        metrics[arm + "_base"] = audit.model_hash(lm)
        print("trained", arm, stats[arm]["updates"], metrics[arm + "_fit_ns"], flush=True)
    check_fit(stats, arrays["orders"], train)

    start = begin()
    held = tables["probe"]
    x, metrics["probe_replay"] = step.prefix_features(lm, held)
    arrays.update(apply_routes(held, x, train_x, arrays, *old.read(lm, readers, held)))
    prompts["probe"] = plan(held, arrays, "probe")
    finish(start, "probe_route")
    metrics["probe_prompt_sha"] = old.digest(prompts["probe"])

    begin_decode = time.perf_counter_ns()
    modules, sizes, ids = {}, {}, {}
    for arm in ARMS:
        start = begin()
        modules[arm], sizes[arm] = decode._inputs(models[arm], prompts["probe"], old.STOPS, old.CAP, 1)
        ids[arm] = torch.from_numpy(prompts["probe"]).to(modules[arm][1].weight.device)
        finish(start, arm + "_setup")
        metrics[arm + "_decode_bytes"] = metrics[arm + "_setup_bytes"]

    def one(a, i):
        arm = ARMS[a]
        start = begin()
        prefix = ids[arm][i:i + 1, :int(sizes[arm][i])]
        path, first, later, steps, polls = decode._single(modules[arm], prefix, old.STOPS, old.CAP)
        torch.cuda.synchronize()
        elapsed = time.perf_counter_ns() - start
        key = arm + "_decode_bytes"
        metrics[key] = max(metrics[key], torch.cuda.max_memory_allocated())
        require(steps == polls == int((path >= 0).sum()), "Unexpected decode work")
        return path[0], (first, later, elapsed), steps

    with torch.inference_mode(), torch.autocast("cuda", enabled=False):
        arrays.update(adjacent(one, ROWS["probe"]))
    metrics["decode_ns"] = time.perf_counter_ns() - begin_decode
    return arrays, stats, metrics


def check_fit(stats, orders, train):
    require(
        set(stats) == set(ARMS) and orders.shape == (2, ROWS["train"]) and orders.dtype == np.int64
        and (np.sort(orders, axis=1) == np.arange(ROWS["train"])).all()
        and not np.array_equal(*orders),
        "Invalid training orders",
    )
    for rec in stats.values():
        require(
            set(rec) == {"tokens", "order", "parameters", "updates", "initial", "final", "epoch_mean_ce", "max_grad_norm"}
            and (rec["parameters"], rec["updates"], rec["tokens"]) == (
                36864, 192, 2 * int((train["targets"] >= 0).sum()),
            )
            and rec["order"] == old.digest(orders)
            and HEX.fullmatch(rec["initial"]) and HEX.fullmatch(rec["final"])
            and len(rec["epoch_mean_ce"]) == 2
            and all(type(v) is float and math.isfinite(v) and v > 0 for v in [*rec["epoch_mean_ce"], rec["max_grad_norm"]]),
            "Training budget, objective or order mismatch",
        )
    a, b = (stats[arm] for arm in ARMS)
    require(
        a["initial"] == b["initial"] and len({a["initial"], a["final"], b["final"]}) == 3,
        "Changed initialization or missing distinct trained states",
    )


def output_layout(tables):
    words = {name: int(step.blocks(table)[2].sum()) for name, table in tables.items()}
    total, n = words["train"], ROWS["probe"]
    fields = {
        "dual": (np.float64, (5, total)), "weights": (np.float64, (5, step.WIDTH)),
        "ridge": (np.float64, (5, old.WIDTH + 1, 3)), "orders": (np.int64, (2, ROWS["train"])),
        "paths": (np.int64, (2, n, old.CAP)), "clocks": (np.int64, (2, n, 3)),
        "forwards": (np.int64, (2, n)), "sequence": (np.int64, (n, 2)),
    }
    for name, count in ROWS.items():
        fields.update({
            name + "_kernel": (np.float64, (words[name], total)),
            name + "_span": (np.float32, (count, step.WORDS)),
            name + "_scores": (np.float32, (count, 3)),
            name + "_pooled": (np.float32, (count, old.WIDTH)),
            name + "_action": (np.float32, (3, count)),
        })
    return fields


def audit_selector(train, arrays):
    pooled = arrays["train_pooled"].astype(np.float64)
    unit = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
    y = np.eye(3)[train["state"]]
    expected = np.empty_like(arrays["train_scores"])
    for held, weights in enumerate(arrays["ridge"]):
        keep = train["fold"] != held
        fitted = unit[keep] @ weights[:-1] + weights[-1]
        errors = y[keep] - fitted
        require(
            np.allclose(errors.mean(0), 0, atol=1e-7)
            and np.allclose(unit[keep].T @ errors, old.RIDGE * weights[:-1], atol=1e-7, rtol=1e-7),
            "State selector used the wrong training folds",
        )
        if held < old.FOLDS:
            expected[~keep] = unit[~keep] @ weights[:-1] + weights[-1]
    probe = step.extension({"ridge": arrays["ridge"][-1]}, arrays["probe_pooled"])
    for key, predicted in (("train_scores", expected), ("probe_scores", probe)):
        require(
            np.allclose(arrays[key], predicted, rtol=1e-6, atol=1e-6)
            and np.array_equal(arrays[key].argmax(1), predicted.argmax(1)),
            "Changed saved slot decisions",
        )


def decode_cost(paths, clocks, forwards, prefix, setup):
    lengths = old.lengths(paths)
    last = paths[np.arange(len(paths)), lengths - 1]
    stopped = np.isin(last, old.STOPS)
    require(
        (np.isin(paths, old.STOPS).sum(1) == stopped).all()
        and (stopped | (lengths == old.CAP)).all() and np.array_equal(forwards, lengths),
        "Interrupted, nonterminal or replayed path",
    )
    first, later, wall = clocks.T
    require(
        (first > 0).all() and (later >= 0).all() and ((later == 0) == (lengths == 1)).all()
        and (wall > 0).all() and (wall < 1500 * 10**9).all()
        and (first <= wall).all() and (later <= wall - first).all(),
        "Impossible singleton timings",
    )
    generated = int(lengths.sum())
    prompt = int(prefix.sum())
    incremental = generated - len(paths)
    return {
        "rows": len(paths), "prompt_tokens": prompt, "generated_tokens": generated,
        "forwards": int(forwards.sum()), "causal_input_positions": prompt + incremental,
        "capped": int((~stopped).sum()), "stops": {str(s): int((last == s).sum()) for s in old.STOPS},
        "setup_ns": setup, "native_ns": int(wall.sum()), "elapsed_ns": int(wall.sum()) + setup,
        "first_token_ns": old.timing_ns(first), "response_ns": old.timing_ns(wall),
        "mean_later_token_ns": int(later.sum()) / incremental if incremental else None,
    }


def check_metrics(metrics, base):
    phases = {"train_route", "probe_route"} | {a + k for a in ARMS for k in ("_setup", "_fit")}
    clocks = {k + "_ns" for k in phases} | {"decode_ns"}
    peaks = {k + "_bytes" for k in phases} | {a + "_decode_bytes" for a in ARMS}
    keys = {k + end for k in ROWS for end in ("_replay", "_prompt_sha")} | {a + "_base" for a in ARMS}
    require(
        set(metrics) == clocks | peaks | keys
        and all(type(metrics[k]) is int and 0 < metrics[k] < 1500 * 10**9 for k in clocks)
        and all(type(metrics[k]) is int and 0 < metrics[k] < 16 * 2**30 for k in peaks)
        and all(type(metrics[k + "_replay"]) is int for k in ROWS)
        and all(metrics[a + "_base"] == base for a in ARMS),
        "D41 phase budget, memory or base changed",
    )
    return sum(metrics[k] for k in clocks if not k.endswith("_setup_ns"))


def route_cost(table, key, arrays, metrics):
    rows, _ = step.groups(table)
    reader = old.reader_cost(table)
    prefix = old.reader_cost({"ids": table["history"][rows]})
    require(prefix["replay_tokens"] == metrics[key + "_replay"], "Prefix replay budget changed")
    return {
        "reader": reader, "prefix": prefix,
        "forward_tokens": sum(item[k] for item in (reader, prefix) for k in ("prompt_tokens", "replay_tokens")),
        "elapsed_ns": metrics[key + "_route_ns"], "peak_bytes": metrics[key + "_route_bytes"],
        "span": step.rank_summary(table, key, arrays),
        "state": old.uncertainty(arrays[key + "_scores"], table.get("state")),
    }


def check(tables, arrays, stats, metrics, base):
    packets(tables)
    old.arrays(arrays, output_layout(tables))
    accounted = check_metrics(metrics, base)
    train = tables["train"]
    check_fit(stats, arrays["orders"], train)
    step.audit_ridge(train, arrays)
    audit_selector(train, arrays)
    routes, prompts = {}, {}
    for name, table in tables.items():
        routes[name] = route_cost(table, name, arrays, metrics)
        prompts[name] = plan(table, arrays, name)
        require(old.digest(prompts[name]) == metrics[name + "_prompt_sha"], "Private prompt changed")
    require(
        np.array_equal(arrays["sequence"], (np.arange(ROWS["probe"])[:, None] + np.arange(2)) % 2),
        "Unbalanced adjacent order",
    )
    teacher = old.teacher_cost(prompts["train"], train["targets"], arrays["orders"])
    lengths = old.lengths(prompts["probe"])
    costs = {}
    for i, arm in enumerate(ARMS):
        native = decode_cost(
            arrays["paths"][i], arrays["clocks"][i], arrays["forwards"][i], lengths, metrics[arm + "_setup_ns"],
        )
        adapter_ns = metrics[arm + "_fit_ns"]
        costs[arm] = {
            "fit": teacher | {
                "id_target_tokens": int(train["identifier"].sum()) * 2, "adapter_ns": adapter_ns,
                "with_route_ns": adapter_ns + routes["train"]["elapsed_ns"],
                "with_route_forward_tokens": teacher["padded_positions"] + routes["train"]["forward_tokens"],
                "peak_allocated_bytes": max(metrics[arm + "_fit_bytes"], routes["train"]["peak_bytes"]),
            },
            "decode": native | {
                "with_route_ns": native["elapsed_ns"] + routes["probe"]["elapsed_ns"],
                "with_route_forward_tokens": native["causal_input_positions"] + routes["probe"]["forward_tokens"],
                "peak_allocated_bytes": max(metrics[arm + "_decode_bytes"], routes["probe"]["peak_bytes"]),
            },
        }
    require(
        sum(item["decode"]["elapsed_ns"] for item in costs.values()) <= metrics["decode_ns"],
        "Unaccounted pair timings",
    )
    return {"shared": routes, "charged": costs, "accounted_ns": accounted}
