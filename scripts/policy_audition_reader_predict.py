from hashlib import sha256
from time import perf_counter

import numpy as np

from inkling_duplex import policy_audition_reader as reader
from inkling_duplex import reasoning_audition as frozen
from inkling_duplex.tone_router import route_tone
from scripts.policy_audition_reader_design import DECISIONS, PROMPTS
from scripts.reasoning_audition_fit import instruction_predict
from scripts.reasoning_gain_store import check, digest


NATIVE = ("native_fixed", "native_learned", "native_raw", "native_no_audio", "learned_no_audio", "frozen_full")
ANALYTIC = ("direct", "raw", "decomposed_raw", "ridge_raw", "old_probe_raw", "learned_direct", "no_audio")
NO_AUDIO = ("native_no_audio", "learned_no_audio")
CHUNK = 1024


def check_inputs(bank, queries, bridge, old):
    check(
        set(bank) == {"x", "y", "ticks", "prosody"} and bank["x"].shape == (516, 960)
        and bank["y"].shape == (516, 8) and bank["ticks"].shape == (516,)
        and len(np.unique(bank["x"], axis=0)) == 516
        and bridge["tokens"] == old["tokens"] and bridge["prefix"] == old["prefix"]
        and digest(bridge["factors"]) == digest(old["factors"])
        and digest(bridge["audio_stats"]) == digest(old["moments"]["full"]), "Mismatched take or bridge",
    )
    rows = queries["rows"]
    check(
        set(queries) == {"texts", "rows"} and len(set(queries["texts"])) == len(queries["texts"]) == PROMPTS
        and rows.shape == (DECISIONS, 3) and rows.dtype == np.int32 and rows.min() >= 0
        and np.array_equal(np.unique(rows[:, :2]), np.arange(516)) and (rows[:, 0] != rows[:, 1]).all()
        and np.array_equal(np.unique(rows[:, 2]), np.arange(PROMPTS))
        and len(np.unique(rows, axis=0)) == len(rows), "Unexpected blind inputs",
    )
    unordered = np.sort(rows[:, :2], axis=1)
    pairs, counts = np.unique(unordered, axis=0, return_counts=True)
    check(
        len(pairs) == 690 and (counts == 128).all()
        and np.array_equal(np.unique(rows[:, [1, 0, 2]], axis=0), np.unique(rows, axis=0)),
        "Incomplete swap pairs",
    )


def instruction_posteriors(captured, positions, bridge, old, guard):
    check(
        captured["tokens"] == bridge["tokens"] and captured["chat"] == bridge["chat"]
        and captured["prefix"] == bridge["prefix"]
        and len(set(captured["request_hashes"])) == PROMPTS
        and set(captured["request_hashes"]).isdisjoint(bridge["request_hashes"] + old["request_hashes"])
        and "mentions" not in captured, "Blind text identity",
    )
    lengths = captured["lengths"]
    offset = 0
    outputs = []
    for i in range(0, len(lengths), 32):
        guard()
        counts = lengths[i:i + 32]
        end = offset + int(counts.sum())
        outputs.append(reader.read_request(positions[offset:end], counts, bridge["reader"]))
        offset = end
    check(offset == len(positions), "Truncated held states")
    return {name: np.concatenate([item[name] for item in outputs]) for name in ("joint", "decomposed")}


def probe(h, stats, weights):
    labels = instruction_predict(frozen.text_features(h, stats), weights)
    return np.eye(8)[labels[:, 0] * 2 + labels[:, 1]]


def expected_inputs(h, posts, bank, bridge, old):
    check(set(posts) == {"joint", "decomposed"} and h.shape == (PROMPTS, frozen.WIDTH), "Forecast schema")
    for values in posts.values():
        check(len(reader.simplex(values, 8)) == PROMPTS, "Incomplete reader")
    prior = reader.simplex(bridge["prior"][None], 5)
    raw, corrected, blocks = reader.listen(bank["x"], bank["y"], bank["ticks"], bridge)
    q = posts | {
        "ridge": probe(h, bridge["text"], bridge["ridge"]),
        "old_probe": probe(h, old["text"], old["instruction"]),
    }
    return q, {
        "raw": raw, "direct": corrected, "block": blocks, "prior": prior,
        "hard": route_tone(bank["y"]).codes,
    }


def analytic(q, audio, rows, bridge):
    a, b, p = rows.T
    outputs = {}
    for arm in ANALYTIC:
        posterior = q[{"ridge_raw": "ridge", "old_probe_raw": "old_probe", "decomposed_raw": "decomposed"}.get(arm, "joint")]
        post = audio["raw"] if arm.endswith("raw") else audio["direct"]
        if arm == "no_audio":
            post = np.broadcast_to(audio["prior"], post.shape)
        learned = arm == "learned_direct"
        x = reader.task_features(posterior[p], post[a], post[b], learned=learned)
        values = x @ bridge["learned"]["analytic"] if learned else x[:, 1:]
        outputs[arm] = values.argmax(1).astype(np.int8)
    return outputs


def states(arm, rows, h, q, audio, bridge, old):
    if arm in NO_AUDIO:
        prior = np.broadcast_to(audio["prior"], (len(h), 5))
        learned = arm == "learned_no_audio"
        features = reader.task_features(q["joint"], prior, prior, learned=learned)
        yield reader.action_state(features, bridge, learned=learned)
        return
    check(arm in NATIVE, "Unknown native arm")
    if arm == "frozen_full":
        context = frozen.text_features(h, old["text"])
    for offset in range(0, len(rows), CHUNK):
        a, b, p = rows[offset:offset + CHUNK].T
        if arm == "frozen_full":
            pair = frozen.pairs(audio["block"][a], audio["block"][b])
            yield frozen.intervene(h[p], context[p], pair, old["weights"]["full"])
        else:
            post = audio["raw"] if arm == "native_raw" else audio["direct"]
            learned = arm == "native_learned"
            features = reader.task_features(q["joint"][p], post[a], post[b], learned=learned)
            yield reader.action_state(features, bridge, learned=learned)


def native_outputs(session, arm, iterator, rows, tokens, guard):
    state_sha = sha256()
    raw, unique = [], []
    start = perf_counter()
    readout = 0.0
    for values in iterator:
        guard()
        state_sha.update(values.tobytes())
        begin = perf_counter()
        ids, flags = session.greedy(values)
        readout += perf_counter() - begin
        check(
            ids.dtype == np.int32 and flags.dtype == bool and ids.shape == flags.shape == (len(values),)
            and (ids >= 0).all() and (ids < frozen.VOCAB).all(), "Unmasked native output",
        )
        raw.append(ids)
        unique.append(flags)
    raw, unique = np.concatenate(raw), np.concatenate(unique)
    evaluated = len(raw)
    if arm in NO_AUDIO:
        check(evaluated == PROMPTS, "Expected one audio-free state per request")
        raw, unique = raw[rows[:, 2]], unique[rows[:, 2]]
    check(len(raw) == DECISIONS, "Incomplete grid")
    action = frozen.commands(np.where(unique, raw, -1), tokens)
    return {
        "raw": raw, "unique": unique, "actions": action, "states_sha256": state_sha.hexdigest(),
    }, {"evaluated": evaluated, "decisions": len(raw), "readout_s": readout, "total_s": perf_counter() - start}


def single_checks(session, rows, ids, bank, bridge, old, native, guard):
    indices = np.unique(rows[:, 2], return_index=True)[1]
    timings = {}
    for arm in ("native_fixed", "native_learned", "frozen_full"):
        outcome = native[arm]
        start = perf_counter()
        for i in indices:
            guard()
            a, b, p = rows[i]
            turns = [frozen.Take(bank["x"][j], bank["y"][j], bank["ticks"][j]) for j in (a, b)]
            if arm == "frozen_full":
                item = frozen.choose(session, ids[p], *turns, old)
            else:
                item = reader.choose(session, ids[p], *turns, bridge, learned=arm == "native_learned")
            action = outcome["actions"][i]
            check(
                item.token_id == (int(outcome["raw"][i]) if outcome["unique"][i] else -1)
                and item.action == (frozen.ACTIONS[action] if action >= 0 else None), "Dispatch parity",
            )
        timings[arm] = {"matched": len(indices), "seconds": perf_counter() - start}
    return timings


def predict(session, bank, queries, bridge, old, language, guard):
    check_inputs(bank, queries, bridge, old)
    rows = queries["rows"]
    captured, positions, ids, report = session.contexts(queries["texts"], language)
    start = perf_counter()
    posts = instruction_posteriors(captured, positions, bridge, old, guard)
    del positions
    h = captured["h"]
    q, audio = expected_inputs(h, posts, bank, bridge, old)
    report["features_s"] = perf_counter() - start
    direct = analytic(q, audio, rows, bridge)
    native, timings = {}, {}
    for arm in NATIVE:
        chunks = states(arm, rows, h, q, audio, bridge, old)
        native[arm], timings[arm] = native_outputs(session, arm, chunks, rows, bridge["tokens"], guard)
    checks = single_checks(session, rows, ids, bank, bridge, old, native, guard)
    blind = {
        "native": native, "analytic": direct, "requests": q, "audio": audio, "h": h,
        "positions_sha256": report["positions_sha256"], "queries_sha256": digest(queries),
        "prompts_sha256": digest(ids),
    }
    return blind, report | {
        "timings": timings, "single_turn": checks, "rows_per_arm": len(rows),
        "native_arms": len(native), "analytic_arms": len(direct),
    }


def replay(first, second):
    check(
        set(first["native"]) == set(NATIVE) and set(first["analytic"]) == set(ANALYTIC)
        and all(v["actions"].shape == (DECISIONS,) for v in first["native"].values())
        and all(v.shape == (DECISIONS,) for v in first["analytic"].values())
        and digest(first) == digest(second), "Independent ungraded replay mismatch",
    )
    return {"exact": True, "rows_per_arm": DECISIONS, "families": 8, "prompts": PROMPTS, "actors": 23}


def verify(blind, bank, queries, bridge, old, guard):
    check_inputs(bank, queries, bridge, old)
    check(blind["queries_sha256"] == digest(queries), "Stale requests")
    h = blind["h"]
    q, audio = expected_inputs(h, {k: blind["requests"][k] for k in ("joint", "decomposed")}, bank, bridge, old)
    rows = queries["rows"]
    check(
        digest(blind["requests"]) == digest(q) and digest(blind["audio"]) == digest(audio)
        and digest(blind["analytic"]) == digest(analytic(q, audio, rows, bridge)),
        "Unreproducible analytic controls",
    )
    for arm in NATIVE:
        state_sha = sha256()
        for value in states(arm, rows, h, q, audio, bridge, old):
            guard()
            state_sha.update(value.tobytes())
        output = blind["native"][arm]
        raw, unique = output["raw"], output["unique"]
        check(
            raw.shape == unique.shape == (DECISIONS,) and raw.dtype == np.int32 and unique.dtype == bool
            and (raw >= 0).all() and (raw < frozen.VOCAB).all()
            and state_sha.hexdigest() == output["states_sha256"]
            and np.array_equal(output["actions"], frozen.commands(np.where(unique, raw, -1), bridge["tokens"])),
            "Unreproducible native grids",
        )
