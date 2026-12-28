import math
import time

import torch

if __package__:
    from scripts import reasoning_rehearsal as r
    from scripts import reasoning_rehearsal_model as model
    from scripts import reasoning_rehearsal_reader as reader
else:
    import reasoning_rehearsal as r
    import reasoning_rehearsal_model as model
    import reasoning_rehearsal_reader as reader

check = r.check


def pointer_cells(output, row, plan):
    count = plan["features"]
    size = count["max_words"] * count["max_span"]
    per_role = count["max_turns"] * size
    result = []
    for address, prob, missing in output:
        role, rest = divmod(int(address), per_role)
        turn, code = divmod(rest, size)
        if prob <= missing:
            result.append(reader.Entry(None, 0., missing))
        else:
            item = reader.extract(row["turns"][turn], turn, role, code, plan)
            result.append(reader.Entry(item, prob, missing))
    return result


def pointer_outputs(heads, writing, features, batch):
    scores = heads.pointer(writing.hidden, features.mask, batch.history, batch.present)
    posterior = scores.softmax(-1)
    values, ids = posterior[..., :-1].max(-1)
    return torch.stack((ids.float(), values, posterior[..., -1]), dim=-1).tolist()


def writes(heads, features, primary, arm):
    if arm == "lexical":
        return model.instructions(heads.isolated(features, True))
    if arm == "edits":
        return model.instructions(primary)
    if arm == "pointer":
        roles = primary.destinations.new_zeros(primary.destinations.shape)
        roles[..., 0] = 1.
    else:
        roles = getattr(heads, arm)(features, arm)[0].softmax(-1)[..., :2]
    return model.instructions(primary, roles)


def rollout(row, indices, items, plan, authority=None):
    state, trace, candidates = reader.State(), [], []
    for i, (text, loc) in enumerate(zip(row["turns"], indices, strict=True)):
        turn = items[loc]
        state.write(text, turn, plan)
        if authority is not None:
            trace.append([[reader.best(x[0]) for x in turn], state.trace(), authority[loc]])
            candidates.extend(e for e in state.entries[2:] if e.present() and e.item.turn == i)
    candidates.sort(key=lambda e: e.item.location())
    return state, trace, candidates


def controls(state, query, eligible, row, inverse, candidates):
    intent, _ = query
    sign = float(eligible and row["ratio"] > 1.)
    first = candidates[0] if candidates else reader.Entry()
    last = candidates[-1] if candidates else reader.Entry()
    return dict(fixed=reader.read(state, (intent, [sign, 1. - sign]), eligible),
                muted=reader.read(state, query, False), reversed=reader.read(state, (intent, inverse), eligible),
                latest=reader.read(reader.State(), query, eligible),
                first=reader.read(state, query, eligible, override=first),
                last=reader.read(state, query, eligible, override=last))


@torch.no_grad()
def predict(heads, bank, rows, order, plan, guard):
    check(not heads.training and len(rows) == len(order), "inference_mode")
    outputs = []
    size = plan["training"]["world_batch"] * plan["rows_per_world"]
    for offset in range(0, len(rows), size):
        guard()
        items = rows[offset:offset + size]
        frames = order[offset:offset + size]
        batch = model.layout(frames, items, plan, bank.values.device)
        features = bank.take(batch.source)
        primary = heads.writer(features)
        authority = primary.authority.argmax(-1).tolist()
        predictions = {arm: writes(heads, features, primary, arm) for arm in plan["learners"]}
        intents, directions = heads.query(bank.take(batch.current), batch.log_rate)
        reversed_probs = heads.query.direction(-batch.log_rate[:, None]).softmax(-1).tolist()
        requests = torch.cat((intents.softmax(-1), directions.softmax(-1)), -1).tolist()
        addresses = pointer_outputs(heads, primary, features, batch)
        histories = batch.history.tolist()
        for j, row in enumerate(items):
            eligible = r.valid_rate(row["ratio"], row["valid"], plan)
            query = requests[j][:5], requests[j][5:]
            arms, proof = {}, None
            for arm, proposals in predictions.items():
                indices = histories[j][:len(row["turns"])]
                state, trace, candidates = rollout(row, indices, proposals, plan, authority if arm == "edits" else None)
                pointer = pointer_cells(addresses[j], row, plan) if arm == "pointer" else None
                arms[arm] = reader.read(state, query, eligible, pointer=pointer)
                if arm == "edits":
                    proof = trace
                    arms.update(controls(state, query, eligible, row, reversed_probs[j], candidates))
            outputs.append(dict(id=row["id"], arms=arms, trace=proof))
    return outputs


def stats(values):
    ordered = sorted(values)
    return dict(n=len(values), median_ms=ordered[(len(ordered) - 1) // 2],
                p95_ms=ordered[math.ceil(len(ordered) * .95) - 1], max_ms=max(values))


def elapsed(device, fn):
    model.sync(device)
    start = time.perf_counter_ns()
    answer = fn()
    model.sync(device)
    return answer, (time.perf_counter_ns() - start) / 1e6


def query_one(heads, current, rate):
    intent, direction = heads.query(current, rate)
    return intent[0].softmax(-1).tolist(), direction[0].softmax(-1).tolist()


def write_history(arm, row, positions, features, batch, heads, plan):
    primary = None if arm == "lexical" else heads.writer(features)
    proposals = writes(heads, features, primary, arm)
    state = rollout(row, positions, proposals, plan)[0]
    pointer = None
    if arm == "pointer":
        pointer = pointer_cells(pointer_outputs(heads, primary, features, batch)[0], row, plan)
    return state, pointer


def read_current(cache, heads, current, rate, eligible):
    state, pointer = cache
    return reader.read(state, query_one(heads, current, rate), eligible, pointer=pointer)


def complete(answer, row, plan):
    raw, _ = answer
    r.verify_output(row, raw, plan)
    return reader.verbatim(raw) if raw["route"] != "abstain" else None


@torch.no_grad()
def timing(heads, bank, rows, order, plan, guard, lm=None, tokenizer=None):
    spec = plan["runtime"]
    device = bank.values.device
    stages = ("write", "cached_read", "uncached_read", "output_copy")
    table = {key: {arm: [] for arm in plan["learners"]} for key in stages}
    phases = {name: [] for name in ("turn_tokens", "turn_prefill", "incremental_write",
                                    "current_tokens", "current_prefill", "read_and_copy", "cold_total")}
    nbytes = {arm: 0 for arm in plan["learners"]}
    parity = dict(n=0, raw_equal=0, state_equal=0, max_score_gap=0.)
    ranked = sorted(range(len(rows)), key=lambda i: rows[i]["id"])
    turns = 0
    for tick in range(-spec["warmups"], spec["timing_pairs"]):
        guard()
        i = ranked[tick % len(rows)]
        row = rows[i]
        batch = model.layout([order[i]], [row], plan, device)
        positions = batch.history[0, :len(row["turns"])].tolist()
        features = bank.take(batch.source)
        current = bank.take(batch.current)
        eligible = r.valid_rate(row["ratio"], row["valid"], plan)
        if tick >= 0:
            turns += len(row["turns"])
        arms = plan["learners"]
        shift = tick % len(arms)
        for arm in [*arms[shift:], *arms[:shift]]:
            def write():
                return write_history(arm, row, positions, features, batch, heads, plan)

            def read(cache):
                return read_current(cache, heads, current, batch.log_rate, eligible)

            cache, a = elapsed(device, write)
            answer, b = elapsed(device, lambda: read(cache))
            full, c = elapsed(device, lambda: read(write()))
            _, d = elapsed(device, lambda: complete(answer, row, plan))
            check(full[0] == answer[0] and abs(full[1] - answer[1]) <= 1e-5, "cached_parity")
            if arm == "edits":
                batch_result = answer
                batch_state = cache[0].trace()
            stored = len(cache[0].pack())
            if cache[1] is not None:
                stored += len(r.wire.raw([[vars(e.item) if e.item else None, e.score, e.missing] for e in cache[1]]))
            nbytes[arm] = max(nbytes[arm], stored)
            if tick >= 0:
                for key, value in zip(stages, (a, b, c, d), strict=True):
                    table[key][arm].append(value)
        if lm is not None and 0 <= tick < spec["prefill_pairs"]:
            previous = {"turns": row["turns"][:-1]}
            prefix = rollout(previous, positions[:-1], model.instructions(heads.writer(features)), plan)[0]
            guard()
            turn = row["turns"][-1]

            def prefill(frame):
                return model.packed(model.capture(lm, [frame], plan), plan).take([0])

            def update():
                prefix.write(turn, model.instructions(heads.writer(turn_features))[0], plan)

            def readback():
                result = read_current((prefix, None), heads, query_features, batch.log_rate, eligible)
                complete(result, row, plan)
                return result

            turn_frame, a = elapsed(device, lambda: r.tokenize(tokenizer, turn, plan))
            turn_features, b = elapsed(device, lambda: prefill(turn_frame))
            _, c = elapsed(device, update)
            guard()
            query_frame, d = elapsed(device, lambda: r.tokenize(tokenizer, row["current"], plan))
            query_features, e = elapsed(device, lambda: prefill(query_frame))
            single, f = elapsed(device, readback)
            parity["n"] += 1
            parity["raw_equal"] += int(single[0] == batch_result[0])
            parity["state_equal"] += int(prefix.trace() == batch_state)
            parity["max_score_gap"] = max(parity["max_score_gap"], abs(single[1] - batch_result[1]))
            nbytes["edits"] = max(nbytes["edits"], prefix.nbytes())
            for key, value in zip(phases, (a, b, c, d, e, f, a + b + c + d + e + f), strict=True):
                phases[key].append(value)
    delta = {arm: stats([a - b for a, b in zip(table["cached_read"]["edits"], samples, strict=True)])
             for arm, samples in table["cached_read"].items() if arm != "edits"}
    return (dict(state_bytes=nbytes["edits"], arm_state_bytes=nbytes, parameters=heads.sizes(), history_turns=turns,
                 warmups=spec["warmups"], raw_ms=table, cold_ms=phases, delta_ms=delta, replay_last_and_current=parity,
                 cold_scope="last_confirmed_turn_and_current_readback_excluding_stored_prefix",
                 write_scope="complete_history_from_frozen_features",
                 uncached_scope="write_and_read_from_frozen_features",
                 output_scope="copy_with_provenance_check_no_decoder")
            | {k: {arm: stats(values) for arm, values in arms.items()} for k, arms in table.items()}
            | {k: stats(v) for k, v in phases.items() if v})
