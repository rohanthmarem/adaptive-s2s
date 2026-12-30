from __future__ import annotations

from contextlib import contextmanager
from copy import copy
from time import perf_counter_ns, process_time_ns
from types import SimpleNamespace

from scripts.reasoning_audio_repair.common import pin

from .draft import Draft, Weights, agreement
from .integrity import require
from .policy import CAP, STOPS, Guide
from .primitive import Twin, hardware
from .score import ARMS, OFFER, ORDER, PROMPT, WIDTH, measured
from .target import Target


def verified_path(observed, guide, width, offer):
    require(0 < offer <= len(observed) and observed[-1] in STOPS
            and all(token not in STOPS for token in observed[:-1]), "terminal_history")
    kinds = ["prefill"]
    for row, guess in zip(guide.checks, guide.guesses, strict=True):
        pos = len(kinds)
        require(0 <= guess < width and pos == row["after"] < offer
                and row["match"] is (guess == observed[pos]), "draft_history")
        kinds.append("pair")
        if row["used"]:
            require(row["match"] and len(kinds) < offer, "bonus_boundary")
            kinds.append("bonus")
    kinds.extend(["single"] * (len(observed) - len(kinds)))
    require(kinds == guide.kinds, "pull_order")


class Streams:
    def __init__(self, owner, weights, engine, request, arm, audit):
        self.owner = owner
        self.weights = weights
        self.engine = engine
        self.request = request
        self.arm, self.audit = arm, audit
        self.guide = None

    def current(self):
        return self.request.turn._current()

    def open_for(self, token):
        trial = self.request
        return (trial.proposal is None and not trial.repeats and len(trial.observed) < CAP - 1
                and token < 248044 and token not in trial.session.agent.special)

    @contextmanager
    def stream(self, prompt, code, stops, cap):
        from scripts.v6_tone_generate import TokenStream

        require(self.guide is None and self.current() and tuple(stops) == STOPS and cap == CAP, "stream_reuse")
        target = Target(self.owner, code, self.engine, self.audit)
        try:
            draft = Draft(target, self.weights, WIDTH[self.arm], self.audit)
            self.guide = Guide(target, draft, self, stops, cap)
            with TokenStream(self.guide, prompt, None, stops, cap) as stream:
                cache = stream._cache
                require(len(cache) == 24 and stream._index == 0, "fresh_stream")
                yield stream
            require(stream.closed and not cache and stream._generator is None and stream._input is None,
                    "stream_disposal")
        finally:
            if self.guide is not None:
                self.guide.close()
            else:
                target.close()


def issue(agent, trial, row, streams, mx, prompt, code):
    from scripts.reasoning_audio_repair.slim_pilot import bind

    trial.turn._claim()
    row.update(status="aborted", offer_ns=None, checks=[])
    with bind(agent, "generator", streams):
        cpu = process_time_ns()
        trial.start = perf_counter_ns()
        try:
            row["status"] = trial._decode(prompt, code)
            row["decision_ns"] = perf_counter_ns() - trial.start
        finally:
            trial.turn._discard()
            require(trial.turn._drain() is None and not trial.works and not trial.queue, "unexpected_audio")
            mx.synchronize()
            mx.clear_cache()
            row["wall_ns"] = perf_counter_ns() - trial.start
            row["cpu_ns"] = process_time_ns() - cpu
            row.update(terminal=trial.terminal, generated=len(trial.observed),
                       offer_after=trial.proposal.after_ids if trial.proposal else None,
                       steps_ns=[[a - trial.start, b - trial.start] for a, b in trial.steps])
            if isinstance(streams, Streams) and streams.guide is not None:
                row["checks"] = streams.guide.checks
                streams.request = None
                streams.guide.boundary = None


def observe(native, weights, engine, prompt, code, arm, audit, row):
    from inkling_duplex.sentence_preview import Revocation, _Request
    from scripts import decode_d47 as paced

    class Private(_Request):
        def _submit(self, text, preview=False):
            require(preview and self.turn._current() and self.proposal and text == self.proposal.sentence
                    and row["offer_ns"] is None, "unauthorized_offer")
            if arm != "native":
                self.session.agent.generator.guide.retire()
            row["offer_ns"] = perf_counter_ns() - self.start
            return True

    agent = copy(native)
    trial = Private(SimpleNamespace(agent=agent), "preview", Revocation())
    owner = native.generator.generator
    streams = (paced.FreshStreams(owner) if arm == "native" else Streams(owner, weights, engine, trial, arm, audit))
    row.update(arm=arm, target_vocab=owner.vocab, draft_vocab=WIDTH[arm])
    issue(agent, trial, row, streams, owner._mx, prompt, code)
    require(row["status"] == "accepted" and trial.turn._current() and trial.proposal and trial.split
            and row["offer_after"] == OFFER and not trial.repeats, "changed_approval")
    if arm == "native":
        require(streams.released == 1 and not audit, "native_stream")
        trace = []
    else:
        guide = streams.guide
        require(guide.closed and guide.terminal and guide.cache is guide.pending is None and not guide.shifts
                and guide.draft.cache is None and len(guide.kinds) == row["generated"]
                and len(guide.guesses) == guide.attempts, "branch_disposal")
        verified_path(trial.observed, guide, WIDTH[arm], row["offer_after"])
        trace = [guide.kinds, guide.guesses, [[r["shift"], r["match"], r["used"]] for r in guide.checks]]
        if audit:
            row["shadow"] = guide.target.proof
            row["common"] = agreement(guide.draft.counterfactual, guide.checks, trial.observed)
    row["trajectory_sha256"] = pin(trace)
    return trial


def screen(native, mtp, prompt_ids, code, stops, cap=192, *, expected, capture_identity, evidence):
    from inkling_duplex.sentence_preview import _ids
    from scripts import decode_d42 as d42
    from scripts.decode_d45_delivery import accepted
    from scripts.decode_d47 import FreshStreams

    from .audit import common, experiment, trajectory, verify_shadow
    from .contract import baseline

    require(type(native.generator) is FreshStreams and native.generator.released == 1
            and tuple(stops) == native.stops == STOPS and cap == CAP and native.control == "audio"
            and len(prompt_ids) == PROMPT and type(code) is int and 0 <= code < 4
            and _ids(prompt_ids) == expected["prompt_sha256"] and code == expected["code"], "private_input")
    owner = native.generator.generator
    mx = owner._mx
    evidence.update(device=hardware(mx), measured_candidate_audio=False, model_loads=1,
                    warm=[], audit=[], first=[], retained_bytes=[])
    start, cpu = perf_counter_ns(), process_time_ns()
    weights = Weights(owner, mtp)
    mtp.clear()
    engine = Twin(mx)
    mx.synchronize()
    mx.clear_cache()
    evidence.update(pack_ns=perf_counter_ns() - start, pack_cpu_ns=process_time_ns() - cpu,
                    mtp_bytes=weights.bytes, before=d42.memory(mx))
    anchors = {}
    schedules = (("audit", ARMS[1:]), ("first", ARMS), ("warm", [a for order in ORDER for a in order]))
    for name, order in schedules:
        for arm in order:
            audited = name == "audit"
            count = engine.calls
            row = {}
            evidence[name].append(row)
            mx.synchronize()
            trial = observe(native, weights, engine, prompt_ids, code, arm, audited, row)
            identity = accepted(prompt_ids, code, trial.observed, trial.text, trial.native, expected)
            row["identity_sha256"] = pin(identity)
            row["paired_calls"] = engine.calls - count
            stats = measured(row)
            require(row["identity_sha256"] == capture_identity
                    and trajectory(row) == anchors.setdefault(arm, trajectory(row)), "capture_or_path_drift")
            require(row["paired_calls"] == 151 * stats["attempts"], "missing_projection")
            if audited:
                verify_shadow(row["shadow"], stats)
                common(row, stats)
            del trial
            mx.synchronize()
            mx.clear_cache()
            delta = mx.get_active_memory() - evidence["before"]["active_bytes"]
            evidence["retained_bytes"].append(delta)
            require(delta <= d42.CACHE_BYTES and mx.get_cache_memory() == 0, "retained_graph")
    start, cpu = perf_counter_ns(), process_time_ns()
    del engine, weights
    mx.synchronize()
    mx.clear_cache()
    evidence.update(disposal_ns=perf_counter_ns() - start, disposal_cpu_ns=process_time_ns() - cpu,
                    after=d42.memory(mx))
    return experiment(evidence, baseline()["summary"]["warm"])["summary"]
