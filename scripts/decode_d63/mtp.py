from __future__ import annotations

from contextlib import contextmanager

from scripts.decode_d58.draft import Draft
from scripts.decode_d58.policy import CAP, CLIP, STOPS, VOCAB, Guide, valid
from scripts.decode_d58.score import WIDTH, digest, numbers
from scripts.decode_d58.screen import Streams
from scripts.decode_d58.target import Target
from scripts.reasoning_audio_repair.common import require

from .contract import FULL_TURN_BUDGET, OFFER, PROMPT, TOTAL


def permitted_full_turn(attempts, hits, *, budget=FULL_TURN_BUDGET):
    return attempts < budget and 3 * attempts - 10 * hits < 30


class FullTurnGuide(Guide):
    def __init__(self, target, draft, boundary, stops=STOPS, cap=CAP, *, budget=FULL_TURN_BUDGET):
        super().__init__(target, draft, boundary, stops=stops, cap=cap)
        require(type(budget) is int and 1 <= budget <= CAP, "mtp_budget")
        self.budget = budget
        self.retired_at = None
        self.retire_reason = None

    def retire(self, reason="external"):
        if not self.disabled and self.retired_at is None:
            self.retired_at = len(self.kinds)
            self.retire_reason = reason
        super().retire()

    def publish(self, branch, kind, shifted=()):
        self.validate(branch)
        self.current()
        if branch.state is not self.cache:
            self.cache[:] = branch.state
        self.target.committed(branch, self.cache)
        self.current()
        self.kinds.append(kind)
        self.last = branch.token
        self.terminal = self.last in STOPS or len(self.kinds) >= self.cap
        if self.terminal:
            self.retire("eos" if self.last in STOPS else "cap")
        elif not self.disabled:
            self.shifts.append((branch.hidden, (*shifted, self.last)))
        self.current()
        return self.last

    def _decision(self, tokens, cache, tone):
        ok = False
        try:
            if self.cache is None and not self.closed and type(cache) is list:
                self.cache = cache
            self.current()
            if (
                self.terminal
                or tone is not None
                or type(cache) is not list
                or not cache
                or self.cache is not cache
                or type(tokens) is not list
                or not tokens
                or len(tokens) > 224
                or (self.kinds and tokens != [self.last])
            ):
                raise ValueError("Changed D63 input or expired cache")
            for token in tokens:
                valid(token)
            if not self.kinds:
                result = self.publish(self.target.prefill(tokens, cache), "prefill", tokens[1:])
                ok = True
                return result
            if not self.disabled and not self.boundary.open_for(self.last):
                self.retire("boundary")
            self.current()
            if self.pending is not None:
                branch, self.pending = self.pending, None
                self.checks[-1]["used"] = True
                self.hits += 1
                result = self.publish(branch, "bonus")
                ok = True
                return result
            if (
                self.disabled
                or len(self.kinds) + 2 > self.cap
                or not permitted_full_turn(self.attempts, self.hits, budget=self.budget)
            ):
                if not self.disabled:
                    reason = (
                        "cap"
                        if len(self.kinds) + 2 > self.cap
                        else "budget"
                        if self.attempts >= self.budget
                        else "debt"
                    )
                    self.retire(reason)
                self.current()
                result = self.publish(self.target.single(self.last, cache), "single")
                ok = True
                return result
            result = self.pair()
            ok = True
            return result
        finally:
            if not ok:
                self.close()


class FullTurnStreams(Streams):
    def __init__(self, owner, weights, engine, request, arm="clip", audit=False, *, budget=FULL_TURN_BUDGET):
        super().__init__(owner, weights, engine, request, arm, audit)
        require(arm == "clip", "full_turn_arm")
        self.budget = budget

    def open_for(self, token):
        trial = self.request
        return (
            not trial.repeats
            and len(trial.observed) < CAP - 1
            and token < 248044
            and token not in trial.session.agent.special
        )

    @contextmanager
    def stream(self, prompt, code, stops, cap):
        from scripts.v6_tone_generate import TokenStream

        require(self.guide is None and self.current() and tuple(stops) == STOPS and cap == CAP, "stream_reuse")
        target = Target(self.owner, code, self.engine, self.audit)
        try:
            draft = Draft(target, self.weights, WIDTH[self.arm], self.audit)
            self.guide = FullTurnGuide(target, draft, self, stops, cap, budget=self.budget)
            with TokenStream(self.guide, prompt, None, stops, cap) as stream:
                cache = stream._cache
                require(len(cache) == 24 and stream._index == 0, "fresh_stream")
                yield stream
            require(
                stream.closed and not cache and stream._generator is None and stream._input is None,
                "stream_disposal",
            )
        finally:
            if self.guide is not None:
                self.guide.close()
            else:
                target.close()


def verified_full_turn_path(observed, guide, width=CLIP, *, budget=FULL_TURN_BUDGET):
    require(
        0 < len(observed) <= CAP
        and observed[-1] in STOPS
        and all(token not in STOPS for token in observed[:-1])
        and len(guide.checks) <= budget,
        "full_turn_terminal_history",
    )
    kinds = ["prefill"]
    for row, guess in zip(guide.checks, guide.guesses, strict=True):
        pos = len(kinds)
        require(
            0 <= guess < width
            and pos == row["after"] < len(observed)
            and row["match"] is (guess == observed[pos]),
            "full_turn_draft_history",
        )
        kinds.append("pair")
        if row["used"]:
            require(row["match"] and len(kinds) < len(observed), "full_turn_bonus_boundary")
            kinds.append("bonus")
    kinds.extend(["single"] * (len(observed) - len(kinds)))
    require(kinds == guide.kinds, "full_turn_pull_order")


def full_turn_measured(row, *, budget=FULL_TURN_BUDGET, total=TOTAL, prompt_tokens=PROMPT, natural_offer=OFFER):
    arm, steps = row["arm"], row["steps_ns"]
    require(arm == "clip" and row["status"] == "accepted" and row["terminal"] == "stop", "full_turn_refusal")
    numbers((row[k] for k in ("generated", "offer_after", "wall_ns", "cpu_ns", "decision_ns", "offer_ns")), 1)
    numbers((row["draft_vocab"], row["target_vocab"]))
    require(
        row["target_vocab"] == VOCAB
        and row["draft_vocab"] == CLIP
        and row["generated"] == len(steps) == total
        and 0 < row["offer_after"] < natural_offer,
        "full_turn_extent",
    )
    digest(row["identity_sha256"])
    digest(row["trajectory_sha256"])
    previous = 0
    for start, end in steps:
        numbers((start, end))
        require(previous <= start < end, "noncausal_pull")
        previous = end
    offer_after = row["offer_after"]
    require(
        steps[offer_after - 1][1] <= row["offer_ns"] <= steps[offer_after][0]
        and previous <= row["decision_ns"] <= row["wall_ns"],
        "changed_schedule",
    )
    checks = row["checks"]
    require(type(checks) is list and bool(checks), "missing_checks")
    cursor = 1
    hits = matches = charged = wasted = post_offer_attempts = post_natural_attempts = 0
    shift = prompt_tokens
    costs = {"draft_ns": 0, "verify_ns": 0, "draft_cpu_ns": 0, "verify_cpu_ns": 0}
    for i, item in enumerate(checks):
        numbers((item["after"], item["shift"]), 1)
        numbers(item[k] for k in costs)
        require(
            item["after"] == cursor < total
            and item["shift"] == shift
            and permitted_full_turn(i, hits, budget=budget),
            "full_turn_draft_schedule",
        )
        match, used = item["match"], item["used"]
        require(type(match) is type(used) is bool and used == (match and cursor + 1 < total), "unearned_bonus")
        require(
            0 < item["draft_ns"]
            and 0 < item["verify_ns"]
            and item["draft_ns"] + item["verify_ns"] <= steps[cursor][1] - steps[cursor][0],
            "unpaid_round",
        )
        if item["after"] >= offer_after:
            post_offer_attempts += 1
        if item["after"] >= natural_offer:
            post_natural_attempts += 1
        start = steps[cursor][0]
        cursor += 1 + used
        shift = 1 + used
        end = row["decision_ns"] if cursor == total else steps[cursor][0]
        charged += end - start
        for key in costs:
            costs[key] += item[key]
        hits += used
        matches += match
        if not used:
            wasted += item["verify_ns"]
    count = len(checks)
    require(cursor == total or not permitted_full_turn(count, hits, budget=budget), "premature_decline")
    first = steps[0][1]
    feedback = row["decision_ns"] - first
    require(0 <= charged <= feedback, "double_counted_round")
    return {
        "arm": arm,
        "budget": budget,
        "attempts": count,
        "matches": matches,
        "hits": hits,
        "singles": total - cursor,
        "post_offer_attempts": post_offer_attempts,
        "post_natural_attempts": post_natural_attempts,
        "last_check_after": checks[-1]["after"],
        "debt": 3 * count - 10 * hits,
        "no_bonus_verify_ns": wasted,
        "round_ns": charged,
        "first_id_ns": first,
        "feedback_ns": feedback,
        "other_ns": feedback - charged,
        "decoder_active_ns": sum(b - a for a, b in steps),
        "disposal_ns": row["wall_ns"] - row["decision_ns"],
        "offer_ns": row["offer_ns"],
        "decision_ns": row["decision_ns"],
        "wall_ns": row["wall_ns"],
        "cpu_ns": row["cpu_ns"],
        **costs,
    }
