from __future__ import annotations

from collections import defaultdict
from time import perf_counter_ns

import numpy as np

from scripts import v6_copy_reply_store as store
from scripts import v6_grounded_step as step
from scripts import v6_grounded_step_capture as capture
from scripts import v6_grounding_transfer as p82
from scripts.v6_rav_ratings_data import committed


REFERENCE_RULES = ("matched", "P58", "P68", "P61", "shuffled_support", "no_nli")


def panels(held):
    from scripts import v6_delivery_reply_inputs as replies
    from scripts import v6_grounding_transfer_run as frozen
    from scripts import v6_update_choice_run as paired
    from scripts import v6_update_transfer as transfer

    raw = store.local(frozen.PUBLIC).read_bytes()
    if step.digest(raw) != committed(frozen.INPUT)["public"]:
        raise ValueError("Changed P82 public inputs")
    prompts = store.prompt_packet("p46", ("ids", "prior"))
    priors = capture.old.prior_turns(
        prompts["ids"], prompts["prior"], capture.COUNTS["p46"], replies.tokenizer(),
    )
    result = {
        "held": capture.Packet(held),
        "p82": capture.Packet(tuple(map(step.Input, p82.visible(raw)))),
        "p46": capture.Packet(tuple(map(step.Input, priors))),
    }
    for name in ("P59", "p45", "novel"):
        messages = transfer.panel.blind() if name == "P59" else paired.inputs.data.blind(name)
        result[name] = capture.Packet(tuple(map(step.Input.from_messages, messages)), tuple(messages))
    if {k: len(p.items) for k, p in result.items()} != capture.COUNTS:
        raise ValueError("Incomplete P84 forecast inputs")
    return result


def frozen_surface():
    from scripts import v6_evidence_gate_run as gate
    from scripts import v6_grounding_transfer_run as frozen

    frozen._lineage()
    return gate.run.load(), gate.restore(False)


def rule_readers(state, item, rows, encoder):
    from scripts import v6_apply_policy_capture as live

    update = live.model.update
    q = item.messages()
    sentences, request = step.local.parse(q)
    policy = state.p68
    design, vectors, scores = step.policy.encode(policy.base, sentences, request, rows)
    old = step.local.evidence(sentences, request, vectors, scores)
    gates = update.signals(policy.base, sentences, scores) @ policy.weights[:-1] + policy.weights[-1]
    revised = update.decide(policy, design, gates[:, 0])
    inherited = (step.policy.select(old.rank @ state.old_rank), revised.index, revised.base_index)
    chosen, _, _, _, candidates, _ = live._one(state, q, rows, encoder)
    index = dict(zip(live.model.HEADS, chosen, strict=True))
    index.update(zip(("P58", "P68", "P61"), (-1 if k is None else int(k) for k in inherited), strict=True))
    if (
        not np.array_equal(step.candidates(policy.base, item, rows), candidates)
        or not np.array_equal(revised.logits, np.zeros(2) if revised.index is None else candidates[revised.index])
    ):
        raise ValueError("The baseline readers disagree about P61 actions")
    return [index[name] for name in REFERENCE_RULES], candidates


def reference(name, packet, state, gates, policy, rows, encoder, guard):
    table = capture.blanks(name, packet, True)
    samples = defaultdict(list)
    for i, item in enumerate(packet.items):
        if i % 8 == 0:
            guard()
        if name in capture.RULE:
            start = perf_counter_ns()
            indices, endpoints = rule_readers(policy, item, rows, encoder)
            samples["all_policies"].append(perf_counter_ns() - start)
            a, b = table["offsets"][i:i + 2]
            if endpoints.shape != (b - a, 2):
                raise ValueError("Missing frozen actions")
            table["index"][i] = indices
            table["candidates"][a:b] = endpoints
        if name in capture.FACT:
            table["permitted"][i] = p82.permitted(gates, item.history)
            for j, (label, method) in enumerate(zip(capture.BASE_FACT, p82.ARMS, strict=True)):
                replies = tuple(p82.reply(state, gates, item.history, method, sign) for sign in step.SIGNS)
                capture.fact_record(table, i, j, replies)
                for reply in replies:
                    step.surface.audit(state.decoder, (item.history,), reply)
                    _, first, elapsed = reply.timings_ns
                    samples[label + "_first"].append(first)
                    samples[label + "_total"].append(elapsed)
            capture.replay_row(state.decoder, item, i, name, table, True)
    guard()
    capture.validate(name, packet, table, True)
    return table, capture.summarize(samples)


def parity(name, packet, table, originals):
    from scripts import v6_apply_policy_capture as live

    audit, baseline, _ = originals[name]
    choices = live.selections(audit, baseline)
    if (
        not np.array_equal(audit["digests"], live.frozen.digests(packet.original))
        or any(not np.array_equal(audit[k], table[k]) for k in ("offsets", "candidates"))
        or not np.array_equal(table["index"], np.column_stack([choices[k] for k in REFERENCE_RULES]))
    ):
        raise ValueError("Legacy evidence support replay changed")


def forecast(packets, guard):
    from scripts import v6_apply_policy_run as old

    state, gates = frozen_surface()
    originals, proof = old.verified()
    policy = old.load()
    encoder = old.nli.Encoder()
    tables, clocks = {}, {}
    with old.model.reader() as rows:
        guard()
        for name, packet in packets.items():
            tables[name], clocks[name] = reference(name, packet, state, gates, policy, rows, encoder, guard)
            if name in originals:
                parity(name, packet, tables[name], originals)
    return capture.pack(tables), {"nli": encoder.stats(), "panels": clocks, "prior_replay": proof}


def predict(packets, values, guard):
    from scripts import v6_apply_policy_run as old
    from scripts import v6_grounded_step_encoder as features

    state, _ = frozen_surface()
    base = old.load().p68.base
    encoder = features.Encoder()
    from scripts import v6_grounded_step_fit as fit

    states = fit.restore(values)
    tables, clocks = {}, {}
    with step.policy.reader() as rows:
        guard()
        for name, packet in packets.items():
            tables[name], clocks[name] = capture.learned(
                name, packet, states, encoder, fit.infer, base, rows, state.decoder, guard,
            )
    if store.fingerprint(values) != store.fingerprint(fit.arrays(states)):
        raise ValueError("Reader state changed during forecast")
    return capture.pack(tables), {"encoder": encoder.stats(), "panels": clocks}
