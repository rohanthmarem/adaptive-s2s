from hashlib import sha256
from time import perf_counter

import numpy as np

from inkling_duplex.reasoning_audition import (
    BLOCK, RANK, WIDTH, action_ids, block, finite, moments, pairs, raw_views, text_features,
)
from inkling_duplex.reasoning_gain import prepare
from scripts.reasoning_audition_design import VALUES
from scripts.reasoning_gain_fit import factors
from scripts.reasoning_gain_store import check, digest


SEED = 940031
STEPS = 512
BATCH = 128
ARMS = ("full", "hard", "gain", "logits", "prosody", "text", "shuffled")


def instruction_fit(text, decisions):
    n = len(text)
    check(
        text.shape == (n, WIDTH) and decisions.shape == (n, 2) and decisions.dtype.kind in "iu"
        and (decisions >= 0).all() and (decisions < [4, 2]).all(), "Instruction train geometry",
    )
    x = finite(text, (n, WIDTH))
    y = np.column_stack((np.eye(4)[decisions[:, 0]], np.eye(2)[decisions[:, 1]]))
    weights = x.T @ np.linalg.solve((x @ x.T) / WIDTH + np.eye(n) * 0.1, y) / WIDTH
    return finite(weights, (WIDTH, 6))


def instruction_predict(text, weights):
    output = finite(text, (len(text), WIDTH)) @ finite(weights, (WIDTH, 6))
    check(np.isfinite(output).all(), "Nonfinite instruction scores")
    return np.column_stack((output[:, :4].argmax(1), output[:, 4:].argmax(1))).astype(np.int32)


def initialize():
    rng = np.random.Generator(np.random.PCG64(SEED))
    return {
        "V": rng.normal(0, WIDTH ** -0.5, (WIDTH, RANK)).astype(np.float32),
        "W": rng.normal(0, (1 + 2 * BLOCK) ** -0.5, (1 + 2 * BLOCK, RANK)).astype(np.float32),
        "U": np.zeros((RANK, WIDTH), np.float32),
    }


def schedule(count):
    check(count > 0, "Empty training set")
    rng = np.random.Generator(np.random.PCG64(SEED))
    steps = STEPS * BATCH
    return np.concatenate([rng.permutation(count) for _ in range((steps + count - 1) // count)])[:steps].reshape(STEPS, BATCH)


def ordered_batch(indices, training, text):
    lookup = text["table"]
    pair_ids, slots = np.divmod(indices, lookup.shape[1])
    base = training["pairs"][pair_ids]
    choices = np.stack((base, base[:, ::-1]), axis=1).reshape(-1, 2)
    prompt_ids = lookup[training["line"][pair_ids], slots].repeat(2)
    return choices, prompt_ids


def targets(votes, pair, factors_):
    n = len(pair)
    check(
        pair.shape == (n, 2) and pair.dtype.kind in "iu" and pair.min() >= 0 and pair.max() < len(votes)
        and factors_.shape == (n, 2) and (factors_ >= 0).all() and (factors_ < [4, 2]).all(),
        "Target indices",
    )
    payoffs = np.column_stack((
        votes[pair, factors_[:, 0, None]],
        np.array(VALUES, dtype=np.float32)[factors_[:, 1]] / 100,
    )).astype(np.float32)
    check(np.all((payoffs >= 0) & (payoffs <= 1)), "Vote fractions")
    mass = np.exp((payoffs - payoffs.max(axis=1, keepdims=True)) / np.float32(0.1))
    return mass / mass.sum(axis=1, keepdims=True)


def loss_gradient(weights, context, acoustic, neutral, readout, expected):
    left, right = context @ weights["V"], acoustic @ weights["W"]
    mix = left * right
    tied = weights["U"] @ readout.T
    logits = neutral + mix @ tied
    shifted = logits - logits.max(1, keepdims=True)
    exps = np.exp(shifted)
    partition = exps.sum(1, keepdims=True)
    loss = (np.log(partition[:, 0]) - (expected * shifted[:, :3]).sum(1)).mean()
    grad = exps / partition
    grad[:, :3] -= expected
    grad /= len(logits)
    cross = grad @ tied.T
    return float(loss), {
        "V": context.T @ (cross * right),
        "W": acoustic.T @ (cross * left),
        "U": (mix.T @ grad) @ readout,
    }


def update(weights, first, second, grads, step):
    norm = sum(float(np.sum(x * x)) for x in grads.values()) ** 0.5
    check(np.isfinite(norm) and 1 <= step <= STEPS, "Nonfinite gradient or step")
    for name, value in weights.items():
        g = grads[name] / np.float32(max(1.0, norm))
        m, v = first[name], second[name]
        m *= 0.9
        m += 0.1 * g
        v *= 0.999
        v += 0.001 * (g * g)
        value *= 1 - 0.002 * 0.01
        value -= 0.002 * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
        check(value.dtype == np.float32 and np.isfinite(value).all(), "Invalid AdamW update")
    return norm


def train_arm(training, text, context, features, schedule_, votes, guard):
    weights = initialize()
    count = sum(w.size for w in weights.values())
    check(count == 33552, "Unmatched parameter count")
    first = {k: np.zeros_like(w) for k, w in weights.items()}
    second = {k: np.zeros_like(w) for k, w in weights.items()}
    start = perf_counter()
    initial = digest(weights)
    order = sha256()
    losses = []
    max_norm = 0.0
    readout = text["readout"]
    neutral = text["h"].astype(np.float32) @ readout.T
    for step, chunk in enumerate(schedule_, start=1):
        guard()
        choices, prompt_ids = ordered_batch(chunk, training, text)
        order.update(choices.tobytes())
        order.update(prompt_ids.tobytes())
        acoustic = pairs(features[choices[:, 0]], features[choices[:, 1]])
        expected = targets(votes, choices, text["instructions"][prompt_ids])
        loss, grads = loss_gradient(weights, context[prompt_ids], acoustic, neutral[prompt_ids], readout, expected)
        check(np.isfinite(loss) and len(choices) == 2 * BATCH, "Invalid training step")
        losses.append(loss)
        max_norm = max(max_norm, update(weights, first, second, grads, step))
    check(len(losses) == STEPS, "Incomplete fixed budget")
    return weights, {
        "steps": len(losses), "batch_decisions": BATCH * 2, "parameters": count,
        "initial": initial, "order": order.hexdigest(), "fitted": digest(weights),
        "first_loss": losses[0], "last_loss": losses[-1], "max_gradient": max_norm,
        "seconds": perf_counter() - start,
    }


def check_gain(bank, gain, values, guard):
    if gain is None:
        return
    for i in range(len(bank["x"])):
        if i % 128 == 0:
            guard()
        token = prepare(bank["x"][i], bank["y"][i], int(bank["ticks"][i]), gain)
        check(
            np.array_equal(values[i, :4], np.eye(4)[token.code])
            and np.allclose(token.delta.ravel(), values[i, 4:], rtol=1e-6, atol=1e-7),
            "Changed prior gain readout",
        )


def validate_train(data, text):
    n, m = len(data["x"]), len(data["pairs"])
    check(0 < n <= 1416 and 0 < m <= 3540 and m * 32 <= 113280, "Training quota")
    check(
        data["pairs"].shape == (m, 2) and data["line"].shape == (m,)
        and data["pairs"].min() >= 0 and data["pairs"].max() < n and (data["line"] >= 0).all()
        and (data["line"] < 4).all() and (data["pairs"][:, 0] != data["pairs"][:, 1]).all()
        and np.array_equal(np.sort(data["shuffle"]), np.arange(n)) and np.all(data["shuffle"] != np.arange(n)),
        "Invalid training join",
    )
    votes = finite(data["votes"], (n, 4))
    check((votes >= 0).all() and (votes.sum(1) <= 1.000001).all(), "Training audience")
    check(
        text["h"].shape == (64, WIDTH) and text["h"].dtype == np.float16
        and text["readout"].shape == (67, WIDTH) and text["readout"].dtype == np.float32
        and text["table"].shape == (4, 16) and np.array_equal(np.sort(text["table"].ravel()), np.arange(64))
        and text["instructions"].shape == (64, 2) and len(set(text["request_hashes"])) == 64,
        "Unexpected neutral competition",
    )
    check(
        np.array_equal(text["instructions"][text["table"]], np.tile([[g, c] for g in range(4) for c in range(2)], (4, 2, 1))),
        "Training instruction order",
    )


def fit(training, text, guard):
    validate_train(training, text)
    x, y, ticks = (training[k] for k in ("x", "y", "ticks"))
    gain = training["gain"]
    if gain is not None:
        check(np.array_equal(gain["codes"], text["gains"]), "P86 codes disagree")
    state, _, _ = factors(x, y, ticks)
    raw = raw_views(x, y, ticks, state, gain, training["prosody"])
    if gain is not None:
        check_gain(training, gain, raw["gain"], guard)
    weights, metrics = {}, {}
    text_stats = moments(text["h"])
    context = text_features(text["h"], text_stats)
    stats = {k: moments(v) for k, v in raw.items()}
    order = schedule(len(training["pairs"]) * 16)
    for arm in ARMS:
        if arm == "gain" and gain is None:
            continue
        source = "full" if arm == "shuffled" else arm
        values = block(raw[source], stats[source])
        votes = training["votes"]
        if arm == "shuffled":
            votes = votes[training["shuffle"]]
        weights[arm], metrics[arm] = train_arm(training, text, context, values, order, votes, guard)
    check(
        len({m["order"] for m in metrics.values()}) == len({m["initial"] for m in metrics.values()}) == 1,
        "Unmatched training",
    )
    bridge = {
        "tokens": list(action_ids(text["tokens"])), "factors": state, "gain": gain,
        "text": text_stats, "weights": weights, "moments": stats, "instruction": instruction_fit(context, text["instructions"]),
    }
    return bridge, {
        "arms": metrics, "unique_pair_prompts": len(training["pairs"]) * 16,
        "unique_decisions_per_arm": len(training["pairs"]) * 32,
        "decisions_per_arm": STEPS * BATCH * 2, "seed": SEED,
        "gain_available": gain is not None, "unique_clips": len(x),
    }
