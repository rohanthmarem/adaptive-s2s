from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil, isclose

from decode_opening_policy import Guess, anticipate, has_verified_readback
from synthesis_schedule import anchor

RATE = 24000
TICK = RATE * 32 // 1000
LAUNCH = 0.012
DEFER = 0.128
MIN_LONG = 0.90


@dataclass(frozen=True)
class Block:
    time: float
    samples: int


@dataclass(frozen=True)
class Change:
    blocks: tuple[Block, ...]
    reason: str
    omitted: int = 0
    proposal: int = 0
    match: int = 0
    advance_ms: float = 0


@dataclass(frozen=True)
class Trial:
    key: str
    group: str
    suite: str
    case: dict
    tokens: dict
    observed: dict
    metrics: dict
    index: int
    blocks: tuple[Block, ...]

    @classmethod
    def load(cls, info, case, tokens, observed):
        from synthesis_schedule import schedule

        plan = observed["schedule"]
        confirmations = observed["confirmations"]
        blocks = tuple(Block(b["ready_s"], b["samples"]) for b in observed["blocks"])
        if (
            observed["id"] != info["id"]
            or observed["text"] != tokens["text"]
            or observed["suite"] != info["suite"]
            or observed["arm"] != info["arm"]
            or "".join(tokens["pieces"]) != tokens["text"]
            or tokens["token_times"] != sorted(tokens["token_times"])
            or tokens["first_token_s"] != tokens["token_times"][0]
            or tokens["total_s"] < tokens["token_times"][-1]
            or schedule(tokens) != plan
            or len(plan) != len(blocks)
        ):
            raise ValueError("Drift in spoken text, schedule or token clock")
        for i, (phrase, confirm, block) in enumerate(zip(plan, confirmations, blocks, strict=True)):
            if (
                observed["blocks"][i]["index"] != i
                or block.samples <= 0
                or block.time < confirm[0]
                or confirm[1] != phrase["text"]
                or confirm[0] + 1e-4 < phrase["confirmed_s"]
            ):
                raise ValueError("Inconsistent committed blocks")
        n = anchor(observed["text"])
        for index, phrase in enumerate(plan):
            size = len(phrase["text"].split())
            if n < size:
                break
            n -= size
        else:
            raise ValueError("No anchored content")
        trial = cls(info["id"], info["group"], info["suite"], case, tokens, observed, info["metrics"], index, blocks)
        starts, end, gaps = time_blocks(blocks)
        metrics = trial.metrics
        if (
            not isclose(end / 24, metrics["final_ms"], abs_tol=1e-5)
            or not isclose(max(gaps) / 24, metrics["max_gap_ms"], abs_tol=1e-5)
            or not isclose(sum(gaps) / 24, metrics["gap_ms"], abs_tol=1e-5)
            or not starts[index] <= metrics["content_phrase_ms"] * 24 < starts[index] + blocks[index].samples
            or not starts[0] <= metrics["onset_ms"] * 24 < starts[0] + blocks[0].samples
        ):
            raise ValueError("The reference player clock does not reproduce")
        return trial

    @property
    def head(self):
        return self.observed["schedule"][0]

    @property
    def preserved(self):
        return Change(self.blocks, "unchanged")

    @property
    def events(self):
        return zip(self.tokens["pieces"], self.tokens["token_times"], strict=True)

    def dispatch(self, dictionary):
        preview = self.head["preview_s"]
        return anticipate(dictionary, ((word, at) for word, at in self.events if at < preview))


def time_blocks(blocks, phase_ms=0):
    starts, gaps = [], []
    stop = 0
    phase = phase_ms * RATE // 1000
    for block in blocks:
        arrival = phase + TICK * ceil((block.time * RATE - phase) / TICK)
        start = max(stop, arrival)
        gaps.append(start - stop if starts else 0)
        starts.append(start)
        stop = start + block.samples
    return starts, stop, gaps


def delay_first(trial, deadline, reason):
    first, *suffix = trial.blocks
    return Change((replace(first, time=max(first.time, deadline)), *suffix), reason)


def readback(trial, defer=DEFER):
    if not trial.case:
        return trial.preserved
    original = trial.observed
    eligible, decision = has_verified_readback(
        trial.case["user_text"],
        trial.case["cue_suffix"],
        trial.head["text"],
        original["confirmations"],
        trial.events,
        trial.blocks[0].time + defer,
    )
    if decision is None:
        return trial.preserved
    if eligible:
        return Change(trial.blocks[1:], "implicit_confirmation", omitted=1, proposal=1, match=1)
    return replace(delay_first(trial, decision, "retained_after_check"), proposal=1)


def omit_oracle(trial, ack_only=False):
    if not trial.index or (ack_only and trial.head["text"] != "Got it,"):
        return trial.preserved
    return Change(trial.blocks[trial.index :], "oracle_elision", omitted=trial.index, proposal=1, match=1)


def obstruct(trial, occupied_until):
    if len(trial.observed["renders"]) != len(trial.blocks):
        delay = max(0.0, occupied_until - trial.observed["renders"][0]["start_s"])
        return Change(tuple(replace(b, time=b.time + delay) for b in trial.blocks), "competing_preview", proposal=1)
    future = []
    for render, block in zip(trial.observed["renders"], trial.blocks, strict=True):
        delay = max(0, occupied_until - render["start_s"])
        finish = render["finish_s"] + delay
        future.append(replace(block, time=max(block.time, finish)))
        occupied_until = finish
    return Change(tuple(future), "mismatch", proposal=1)


def speculate(trial, guess, miss_cost, bounded=True):
    if guess is None or guess.at >= trial.head["preview_s"]:
        return trial.preserved
    head, *tail = trial.blocks
    records = trial.observed["renders"]
    launch = guess.at + LAUNCH
    if records[0]["text"] != trial.head["text"]:
        return obstruct(trial, launch + miss_cost)
    if guess.phrase != trial.head["text"]:
        return obstruct(trial, launch + miss_cost)
    render = records[0]
    if render["hit"]:
        return Change(trial.blocks, "prior_cache_hit", proposal=1, match=1)
    confirm = trial.observed["confirmations"][0][0]
    service = render["finish_s"] - render["start_s"]
    dispatch = head.time - max(render["finish_s"], confirm)
    if service < 0 or dispatch < 0:
        raise ValueError("Inconsistent render time")
    ready = max(confirm, min(launch, render["start_s"]) + service) + dispatch
    if bounded and head.samples < RATE * MIN_LONG:
        ready = max(ready, trial.head["preview_s"] + service + dispatch - TICK / RATE)
    return Change(
        (replace(head, time=ready), *tail), "verified", proposal=1, match=1, advance_ms=1000 * (head.time - ready)
    )


def exact_preview_oracle(trial):
    return Guess(trial.head["text"], trial.tokens["first_token_s"], 1)


def prefill_oracle(trial, count, overhead=0):
    events = trial.tokens["token_times"]
    if len(events) <= count:
        return trial.preserved
    first = events[0]
    lead = events[count] - first
    if lead <= overhead:
        return trial.preserved
    gain = min(lead, trial.head["preview_s"] - first) - overhead
    blocks = tuple(replace(block, time=block.time - gain) for block in trial.blocks)
    return Change(blocks, "oracle_prefill", proposal=1, match=1, advance_ms=gain * 1000)


def shift(trial, change, phase=0):
    before, end, gap = time_blocks(trial.blocks, phase)
    after, finish, new_gap = time_blocks(change.blocks, phase)
    if change.omitted > trial.index or [b.samples for b in change.blocks] != [
        b.samples for b in trial.blocks[change.omitted :]
    ]:
        raise ValueError("A content block was omitted or altered")
    source = trial.metrics
    first_delta = (after[0] - before[change.omitted]) / 24
    if change.omitted:
        first_delta += source["content_phrase_ms"] - source["onset_ms"]
    saved = (before[trial.index] - after[trial.index - change.omitted]) / 24
    return {
        "content": saved if source["content_word_ms"] is not None else None,
        "phrase": saved,
        "onset": -first_delta,
        "last": (end - finish) / 24,
        "before_gap": max(gap) / 24,
        "after_gap": max(new_gap) / 24,
    }
