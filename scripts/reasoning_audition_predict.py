from time import perf_counter

import numpy as np

from inkling_duplex.reasoning_audition import (
    ACTIONS, GOAL_COLUMNS, Take, block, choose, commands, intervene, pairs, raw_views, text_features,
)
from inkling_duplex.tone_router import route_tone
from scripts.reasoning_audition_design import FOIL, VALUES
from scripts.reasoning_audition_fit import ARMS, check_gain, instruction_predict
from scripts.reasoning_gain_store import check, digest, sha


def listener(logits):
    check(
        logits.shape == (len(logits), 8) and logits.dtype.kind == "f" and np.isfinite(logits).all(),
        "Invalid posterior input",
    )
    y = logits.astype(np.float64)
    mass = np.exp(y - y.max(1, keepdims=True))
    return (mass / mass.sum(1, keepdims=True))[:, GOAL_COLUMNS]


def structured(post, queries, instructions):
    check(
        instructions.ndim == 2 and instructions.shape[1] == 2 and instructions.dtype.kind in "iu"
        and (instructions >= 0).all() and (instructions < [4, 2]).all()
        and queries.shape == (len(queries), 3) and queries.dtype.kind in "iu"
        and (queries[:, :2] >= -1).all() and (queries[:, :2] < len(post)).all()
        and (queries[:, 2] >= 0).all() and (queries[:, 2] < len(instructions)).all()
        and post.shape == (len(post), 4) and (post >= 0).all() and (post <= 1).all(),
        "Structured decision bounds",
    )
    ok = queries[:, :2].min(1) >= 0
    a, b, prompts = queries[ok].T
    goal, cost = instructions[prompts].T
    payoff = np.column_stack((post[a, goal], post[b, goal], np.array(VALUES)[cost] / 100))
    result = np.full(len(queries), -1, dtype=np.int8)
    result[ok] = payoff.argmax(1)
    return result


def exchange(values, a, b, residual):
    earlier, current = values[a], values[b]
    if residual:
        earlier[:, 8:], current[:, 8:] = current[:, 8:].copy(), earlier[:, 8:].copy()
    return pairs(earlier, current)


def alternatives(grid):
    check(grid.ndim == 4 and grid.shape[1:] == (4, 2, 2), "Expected both orders, costs and four goals")
    return {
        "take_swap": grid[:, :, :, ::-1].copy(),
        "cost_swap": grid[:, :, ::-1, :].copy(),
        "goal_swap": grid[:, FOIL, :, :],
    }


def check_inputs(bank, rows, bridge):
    n = len(bank["x"])
    check(
        set(bank) == {"x", "y", "ticks", "prosody"} and 300 < n <= 516
        and rows.dtype.kind == "i" and rows.shape == (11040, 3)
        and (rows[:, :2] >= -1).all() and (rows[:, :2] < n).all()
        and (rows[:, 2] >= 0).all() and (rows[:, 2] < 32).all()
        and np.array_equal(np.unique(rows[:, :2][rows[:, :2] >= 0]), np.arange(n))
        and set(bridge["weights"]) == {k for k in ARMS if k != "gain" or bridge["gain"] is not None},
        "Evaluation input inventory",
    )
    valid = rows[:, :2].min(1) >= 0
    check((rows[valid, 0] != rows[valid, 1]).all() and valid.sum() % 16 == 0, "Repeated take or partial query grid")
    return valid


def native_predict(session, bank, queries, bridge, language, guard):
    rows = queries["rows"]
    check(set(queries) == {"texts", "rows"} and len(queries["texts"]) == 32, "Blind query schema")
    valid = check_inputs(bank, rows, bridge)
    a, b, prompts = rows[valid].T
    captured, ids, info = session.capture(queries["texts"], language)
    check(
        captured["tokens"] == bridge["tokens"] and captured["prefix"] == bridge["prefix"]
        and set(captured["request_hashes"]).isdisjoint(bridge["request_hashes"]), "Held request identity",
    )
    if bridge["gain"] is not None:
        check(np.array_equal(bridge["gain"]["codes"], session.apple.gains), "Replaced native gain code")
    h = captured["h"]
    context = text_features(h, bridge["text"])
    inferred = instruction_predict(context, bridge["instruction"])
    begin = perf_counter()
    raw = raw_views(bank["x"], bank["y"], bank["ticks"], bridge["factors"], bridge["gain"], bank["prosody"])
    if "gain" in raw:
        check_gain(bank, bridge["gain"], raw["gain"], guard)
    blocks = {k: block(v, bridge["moments"][k]) for k, v in raw.items()}
    projection_s = perf_counter() - begin
    outputs, durations = {}, {}
    for name in (*ARMS, "residual_swap"):
        if name == "gain" and bridge["gain"] is None:
            continue
        guard()
        start = perf_counter()
        source = "full" if name in ("shuffled", "residual_swap") else name
        params = bridge["weights"]["full" if name == "residual_swap" else name]
        vectors = exchange(blocks[source], a, b, name == "residual_swap")
        states = intervene(h[prompts], context[prompts], vectors, params)
        prepared = perf_counter()
        tokens, unique = session.greedy(states)
        end = perf_counter()
        check(
            tokens.shape == unique.shape == (len(a),) and tokens.dtype == np.int32
            and unique.dtype == bool and (tokens >= 0).all(), "Missing native decisions",
        )
        action = np.full(len(rows), -1, np.int8)
        action[valid] = commands(np.where(unique, tokens, -1), bridge["tokens"])
        outputs[name] = {
            "raw": tokens, "unique": unique, "actions": action, "states_sha256": sha(states.tobytes()),
        }
        durations[name] = {"prepare_s": prepared - start, "readout_s": end - prepared, "rows": len(states)}
        del states, vectors
    takes = [Take(bank["x"][i], bank["y"][i], bank["ticks"][i]) for i in (a[0], b[0])]
    start = perf_counter()
    dispatch = choose(session, ids[prompts[0]], *takes, bridge)
    single = perf_counter() - start
    first = outputs["full"]
    selected = first["actions"][np.flatnonzero(valid)[0]]
    check(
        dispatch.token_id == (int(first["raw"][0]) if first["unique"][0] else -1)
        and dispatch.action == (ACTIONS[selected] if selected >= 0 else None),
        "Single-turn dispatch disagrees with batch",
    )
    post = listener(bank["y"])
    blind = {
        "native": outputs, "inferred": inferred, "predicted": structured(post, rows, inferred),
        "hard": route_tone(bank["y"]).codes, "present": valid,
        "context_sha256": sha(h.tobytes()), "query_sha256": digest(queries),
    }
    report = info | {
        "timings": durations, "feature_s": projection_s, "single_turn_s": single,
        "single_turn_parity": True, "decisions_per_arm": len(rows),
        "available_per_arm": int(valid.sum()), "absent_per_arm": int((~valid).sum()),
    }
    return blind, report


def canonical(actions, inverse):
    check(actions.shape == inverse.shape and actions.size % 16 == 0, "Incomplete decision ledger")
    return actions[inverse].reshape(-1, 4, 2, 2)


def seal_controls(blind, bank, queries, key):
    check(blind["query_sha256"] == digest(queries), "Query mismatch")
    rows = queries["rows"]
    inverse = key["inverse"]
    check(
        inverse.shape == (len(rows),) and np.array_equal(np.sort(inverse), np.arange(len(rows))),
        "Row permutation changed",
    )
    actions = {k: canonical(v["actions"], inverse) for k, v in blind["native"].items()}
    actions["predicted"] = canonical(blind["predicted"], inverse)
    oracle = structured(listener(bank["y"]), rows, key["instructions"])
    actions["structured"] = canonical(oracle, inverse)
    actions.update(alternatives(actions["full"]))
    valid = canonical(blind["present"], inverse)
    check((valid == valid[:, :1, :1, :1]).all(), "Partial intervention availability")
    for number, label in enumerate(("first", "second", "again")):
        actions[label] = np.where(valid, number, -1).astype(np.int8)
    for choice in actions.values():
        check(
            choice.shape == valid.shape and choice.dtype == np.int8 and (choice[~valid] == -1).all()
            and (choice >= -1).all() and (choice <= 2).all(), "Invalid sealed command",
        )
    return {"blind": blind, "actions": actions}


def replay(prior, observed, controls):
    check(set(prior) == set(observed) == {"blind", "actions"}, "Replay fields")
    check(
        set(prior["actions"]) == set(observed["actions"]) == set(controls) | {"full"},
        "Missing control in replay",
    )
    for arm, decisions in prior["actions"].items():
        check(
            decisions.shape == (690, 4, 2, 2) and np.array_equal(decisions, observed["actions"][arm]),
            "Incomplete or different replay",
        )
    check(digest(prior) == digest(observed), "Raw confidences, tokens, states or indices changed")
    return {"exact": True, "panels": 2, "actors": 23, "arms": len(prior["actions"]), "rows_per_arm": 11040}
