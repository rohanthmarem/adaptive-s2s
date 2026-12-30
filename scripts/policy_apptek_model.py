from __future__ import annotations

import numpy as np

from scripts import policy_apptek_data as data
from scripts import policy_hvb_fit as base


ARMS = tuple(data.PLAN["fit"]["arms"])
CONTROLS = ("missing", "swap", "shuffled")
FITTED = set(ARMS) - {"prior", *CONTROLS}


def validate(items, bank, source):
    roles = {"hcrc": ("g", "f"), "apptek": ("customer",)}[source]
    data.require(all(q.source == source and q.role in roles for q in items), "wrong_source")
    base.check_views(items, {name: bank[name] for name in ("small", "large")})
    data.require(set(bank) == {"small", "large", "channel"} and bank["channel"].shape == (len(items), 8)
                 and np.isfinite(bank["channel"]).all(), "bad_channel_features")
    data.require(all(q.current and q.history and q.caller != q.agent and q.duration > 0 for q in items),
                 "bad_pre_cut_input")


def kernels(train, x, target, y, check):
    def text(view):
        a = [view(r) for r in train]
        b = a if train is target else [view(r) for r in target]
        return base.lexical(a, b, check)

    def timing(q, history):
        return base.timing(q, history) + [q.ticks]

    def clock(history):
        a = [timing(r, history) for r in train]
        b = a if train is target else [timing(r, history) for r in target]
        return base.dense(a, b)

    def acoustic(name, lo=0, hi=None):
        check()
        a = x[name][:, lo:hi]
        b = a if x is y else y[name][:, lo:hi]
        return base.dense(a, b)

    c = text(lambda q: q.current)
    yield "current", c
    h = .5 * (text(lambda q: q.previous) + text(base.role_text))
    yield "history", h
    kernel = c + h + c * h
    yield "lexical", kernel
    kernel = kernel + clock(True)
    yield "timed", kernel
    channel = acoustic("channel")
    kernel = kernel + channel
    yield "channel", kernel
    prosody = acoustic("small", 0, 20)
    cheap = kernel + prosody
    yield "cheap", cheap
    interaction = .5 * (1 + c + h)
    yield "small", cheap + interaction * acoustic("small", 20)
    yield "early", cheap + interaction * acoustic("large", 0, 2048)
    late = np.zeros_like(cheap)
    for k in (1, 2, 3):
        late += acoustic("large", 2048 * k, 2048 * (k + 1)) / 3
    yield "acoustic_only", late
    yield "without_history", c + clock(False) + channel + prosody + .5 * (1 + c) * late
    yield "full", cheap + interaction * late
    if train is not target:
        exchange = np.arange(len(target))
        for i, j in data.match(target):
            exchange[i], exchange[j] = j, i
        yield "missing", cheap
        yield "swap", cheap + interaction * late[exchange]
        yield "shuffled", cheap + interaction * late[data.permutation(target)]


def tokens(items):
    return data.key([q.token for q in items])


def train(items, bank, truth, check):
    validate(items, bank, "hcrc")
    data.require(len(truth) == len(items) and set(truth) == {0, 1}, "training_class_coverage")
    labels, weights = np.asarray(truth, dtype=np.float64), base.issue_weights(items)
    fits = {arm: base.solve(k, labels, weights, check) for arm, k in kernels(items, bank, items, bank, check)}
    data.require(set(fits) == FITTED, "incomplete_fit")
    return {"tokens_sha256": tokens(items), "models": fits, "prior": float(np.average(labels, weights=weights))}


def packet(items, arms):
    data.require(set(arms) == set(ARMS) and all(len(ps) == len(items) and all(
        type(p) in (int, float) and 0 <= p <= 1 for p in ps) for ps in arms.values()), "incomplete_forecast")
    return {"tokens_sha256": tokens(items), "arms": arms,
            "pairs": [list(x) for x in data.match(items)], "permutation": data.permutation(items)}


def forecast(refs, x, fitted, held, y, check):
    validate(refs, x, "hcrc")
    validate(held, y, "apptek")
    data.require(fitted["tokens_sha256"] == tokens(refs) and set(fitted["models"]) == FITTED, "changed_training")
    training_people = {p for q in refs for p in (q.caller, q.agent)}
    data.require(not training_people.intersection(p for q in held for p in (q.caller, q.agent))
                 and not {q.issue for q in refs}.intersection(q.issue for q in held), "cross_source_identity")
    arms = {"prior": [fitted["prior"]] * len(held)}
    for arm, kernel in kernels(refs, x, held, y, check):
        fit = fitted["models"]["full" if arm in CONTROLS else arm]
        arms[arm] = base.response(kernel, fit).tolist()
        check()
    return packet(held, arms)
