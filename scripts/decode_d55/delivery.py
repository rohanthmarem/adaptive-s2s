from __future__ import annotations

import gc
import hashlib
import os
from time import perf_counter_ns as now, process_time_ns as cpu, thread_time_ns

from . import pin, require, sha
from .capture import capture, render
from .inventory import read_pcm
from .shadow import LIMIT, STOPS


def chain(key, ids):
    state = hashlib.blake2b(key=key, digest_size=32)
    values = []
    for token in ids[:LIMIT]:
        state.update(int(token).to_bytes(4, "little"))
        values.append(state.hexdigest())
    return values


def native(session, row, transcript, payload):
    import numpy as np
    from inkling_duplex.sentence_preview import Revocation, _Request
    from inkling_duplex.tone_reply import _usable

    agent = session.agent
    if row["alignment"] != "ok":
        row["identity"]["status"] = "asr_" + row["alignment"]
        return None
    if not _usable(np.frombuffer(payload, dtype="<f4"), transcript):
        row["identity"]["status"] = "invalid_input"
        return None
    prompt = render(agent, transcript)
    if not 1 <= len(prompt) <= 224:
        row["identity"]["status"] = "invalid_prompt"
        return None
    request = _Request(session, "preview", Revocation())
    delivery = request.run(prompt, row["identity"]["hard_code"])
    return request, delivery, prompt


def describe(agent, row, result, key):
    from inkling_duplex.sentence_preview import _assemble, _ids, _pcm

    identity = row["identity"]
    identity.update(prompt=None, ordinary_ids=None, native_ids=None, terminal=None, text=None,
                    route=None, segments=None, pcm=None)
    reply = row["reply"] = dict(prefix=[], steps=[], frames=[], releases=[], work=[],
                                request=None, decision=None, issue=None, complete=None)
    if result is None:
        return
    trial, measured, prompt = result
    tokens = trial.observed
    ordinary = [token for token in tokens if token < 248044 and token not in agent.special]
    work = measured["work"]
    require(measured["prompt"] == _ids(prompt) and measured["tokens"] == _ids(tokens)
            and measured["code"] == identity["hard_code"] and measured["mode"] == "preview"
            and len(tokens) == len(trial.steps) == measured["generated"] and 1 <= len(tokens) <= 192
            and measured["status"] in {"accepted", "incomplete", "blocked", "repeated_trigram",
                                       "changed_head", "empty"}, "native decision")
    route = dict(mode=measured["mode"], offer=measured["offer_after"], split=getattr(trial, "split", None),
                 native=measured["native_status"], repeats=measured["repeats"],
                 preview=[w["preview"] for w in work], accepted=[w["released"] for w in work])
    identity.update(status=measured["status"], terminal=measured["terminal"], prompt=_ids(prompt),
                    native_ids=_ids(tokens), ordinary_ids=_ids(ordinary), text=measured["text"], route=pin(route))
    reply.update(prefix=chain(key, ordinary), request=trial.start, steps=trial.steps, route=route,
                 decision=trial.start + measured["decision_ns"], prompt_size=len(prompt),
                 wall=measured["wall_ns"], cpu=measured["cpu_ns"], work=work)
    audio = measured["audio"]
    if measured["status"] != "accepted":
        require(not trial.queue and audio is None and not any(route["accepted"]), "unauthorized audio")
        return
    require(trial.terminal == "stop" and tokens[-1] in STOPS and tokens[:-1] == ordinary
            and trial.native["status"] == "candidate" and not trial.native["incomplete"]
            and not trial.native["limited"] and trial.native["phrases"] == 1
            and trial.text and sha(trial.text.encode()) == identity["text"]
            and len(trial.works) == len(trial.queue) > 0 and all(route["accepted"])
            and audio["nonzero"] > 0, "accepted reply")
    chunks = [_pcm(audio_chunk) for audio_chunk in trial.queue]
    pcm = _assemble(trial.queue)
    require(_pcm(pcm) == audio["pcm"] and len(pcm) == audio["frames"]
            and trial.works[0].released == trial.start + audio["first_nonzero_ready_ns"], "PCM readback")
    identity.update(pcm=audio["pcm"], segments=pin([audio["segments"], chunks]))
    reply.update(frames=[len(chunk) for chunk in trial.queue], releases=[w.released for w in trial.works],
                 issue=trial.works[0].issued, complete=trial.works[0].end,
                 stall=audio["projected_stall_ns"], projected=trial.start + audio["projected_first_nonzero_ns"])


def turn(session, streams, payload, slot, arm, key, mx):
    agent = session.agent
    before = agent.generator.released
    row = dict(slot=slot, arm=arm, samples=len(payload) // 4, identity={"input": sha(payload)}, memory={})
    mx.synchronize()
    start_cpu, thread = cpu(), thread_time_ns()
    row["start"] = now()
    text, sealed = capture(agent, streams, payload, row, mx.synchronize)
    require(agent.generator.released - before == len(sealed.log["streams"]), "draft not released")
    mx.synchronize()
    result = native(session, row, text, payload)
    mx.synchronize()
    row.update(end=now(), cpu=cpu() - start_cpu, foreground_cpu=thread_time_ns() - thread)
    row["draft"] = sealed.log | {"prefix": chain(key, sealed.ids)}
    row["leases"] = agent.generator.released - before
    require(row["leases"] == len(sealed.log["streams"]) + int(result is not None), "lease count")
    describe(agent, row, result, key)
    return row


def serve(agent, streams, payloads, contract, journal, report, admitted):
    import mlx.core as mx
    from inkling_duplex.sentence_preview import OnsetKokoro, OnsetSession
    from scripts import decode_d45_stage, decode_d47, v6_call
    from scripts.v6_sentence_preview_record import voice_runtime

    voice_runtime()
    require(decode_d45_stage.verify_voice() == contract.runtime, "voice runtime")
    started = now()
    voice = OnsetKokoro(cpu_bundle=v6_call.KOKORO, cpu_threads=1)
    with OnsetSession(agent.generator, agent.vocab, voice) as session:
        session.agent = agent
        session.warm()
        report["voice_warm_ns"] = now() - started
        gc.collect()
        baseline = decode_d47.checkpoint(report["memory"], "before_turns", mx=mx)
        report["prepared"] = now()
        report["setup_wall_ns"] = report["prepared"] - admitted
        report["setup_cpu_ns"] = cpu() - report["start_cpu"]
        keys = {slot: os.urandom(32) for slot in payloads}
        for slot, arm in report["order"]:
            journal.start(slot, arm)
            row = turn(session, streams, payloads[slot], slot, arm, keys[slot], mx)
            gc.collect()
            active = decode_d47.checkpoint(row["memory"], "after_turn", mx=mx)
            row["retained"] = active - baseline
            row["settled"] = now()
            journal.finish(row)
            require(row["retained"] <= decode_d47.d42.CACHE_BYTES, "retained activations")
        report["released_leases"] = agent.generator.released


def resident(rows, order, journal):
    from scripts import decode_d47 as paced, decode_d48 as lane
    from scripts.local_gpu import acquire_gpu
    from scripts.reasoning_audio_repair.slim_pilot import bind

    require(paced.registration is lane.prior_contract, "D48 authority")
    report = dict(memory={}, order=order, admitted=now(), start_cpu=cpu())

    def inputs(assignment):
        return {slot: read_pcm(assignment[slot]) for slot, _ in order[::2]}

    with acquire_gpu("D55 shadow, resident P40"), bind(paced, "registration", lane.registration), \
            bind(paced, "input_bytes", inputs), bind(paced, "serve", serve):
        paced.run(rows, journal, report, report["admitted"])
    report.update(ended=now(), cpu=cpu() - report["start_cpu"], head=journal.head)
    return report
