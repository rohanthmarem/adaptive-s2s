from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace

from decode_opening_clock import Change

MAX_DRAFT = 4
MIN_SHARE = 0.70
MIN_GROUPS = 2


def proposals(dev, trigger=1):
    groups = defaultdict(list)
    for row in dev:
        pieces = row.tokens["pieces"]
        if len(pieces) > trigger:
            groups[tuple(pieces[:trigger])].append((row.group, pieces[trigger:]))
    result = {}
    for prompt, examples in groups.items():
        for size in range(MAX_DRAFT, 0, -1):
            counts = Counter(tuple(p[:size]) for _, p in examples if len(p) >= size)
            if not counts:
                continue
            top, hits = counts.most_common(1)[0]
            coverage = {g for g, p in examples if tuple(p[:size]) == top}
            if hits / len(examples) >= MIN_SHARE and len(coverage) >= MIN_GROUPS:
                result[prompt] = top
                break
    return result


@dataclass(frozen=True)
class Verification:
    trigger: int
    suggested: int
    accepted: int
    step: float
    bonus: float

    @property
    def rollback(self):
        return self.suggested - self.accepted

    def remap(self, event, extra, rollback):
        if event < self.step:
            return event
        return self.step + extra + (rollback if self.rollback else 0) + max(0, event - self.bonus)


def verify_trace(row, table, trigger=1, forced_failure=False, perfect=False):
    pieces = row.tokens["pieces"]
    chosen = table.get(tuple(pieces[:trigger]))
    if not chosen or len(pieces) < trigger:
        return None
    if row.tokens["server"]["predicted_n"] != len(pieces) + 1:
        raise ValueError("Ambiguous piece count on draft route")
    stream = row.tokens["token_times"] + [row.tokens["total_s"]]
    accepted = 0
    if not forced_failure:
        for draft, actual in zip(chosen, pieces[trigger:]):
            if not perfect and draft != actual:
                break
            accepted += 1
    return Verification(trigger, len(chosen), accepted, stream[trigger], stream[trigger + accepted])


def remap_blocks(trial, move):
    run = trial.observed
    worker = 0
    previous = 0
    out = []
    for phrase, confirmation, render, block in zip(
        run["schedule"], run["confirmations"], run["renders"], trial.blocks, strict=True
    ):
        if (
            render["text"] != phrase["text"]
            or render["start_s"] < max(previous, phrase["preview_s"])
            or render["finish_s"] < render["start_s"]
            or block.time < render["finish_s"]
        ):
            raise ValueError("Ambiguous speculative render order")
        wait = render["start_s"] - max(previous, phrase["preview_s"])
        previous = render["finish_s"]
        service = previous - render["start_s"]
        worker = max(worker, move(phrase["preview_s"])) + wait + service
        confirm = move(phrase["confirmed_s"]) + (confirmation[0] - phrase["confirmed_s"])
        publish = block.time - max(previous, confirmation[0])
        ready = max(worker, confirm) + publish
        if ready + 1e-9 < confirm or (out and ready < out[-1].time):
            raise ValueError("A replay would publish an unconfirmed or reordered phrase")
        out.append(replace(block, time=ready))
    return tuple(out)


def verify_clock(row, verification, extra_ms, rollback_ms):
    if verification is None:
        return row.preserved
    if extra_ms < 0 or rollback_ms < 0:
        raise ValueError("Negative verification cost")

    def move(event):
        return verification.remap(event, extra_ms / 1000, rollback_ms / 1000)

    new = remap_blocks(row, move)
    gain = verification.bonus - move(verification.bonus)
    return Change(
        new,
        "partial" if verification.rollback else "accepted",
        proposal=1,
        match=int(verification.rollback == 0),
        advance_ms=gain * 1000,
    )


def verify_greedy(prompt_length, confirmed, proposed, predictions, *, slots, remove, position):
    if (
        not confirmed
        or not proposed
        or prompt_length <= 0
        or len(predictions) != len(proposed) + 1
        or len(proposed) > min(MAX_DRAFT, slots)
        or any(type(x) is not int or x < 0 or x >= 199998 for x in (*confirmed, *proposed))
    ):
        raise ValueError("Invalid verification batch")
    end = prompt_length + len(confirmed) + len(proposed)
    if position() != end - 1:
        raise ValueError("Incorrect end position")
    accepted = 0
    for draft, actual in zip(proposed, predictions):
        if draft != actual:
            break
        accepted += 1
    next_position = prompt_length + len(confirmed) + accepted
    bonus = predictions[accepted]
    if type(bonus) is not int or not (0 <= bonus < 199998 or bonus == 200010):
        raise ValueError("Invalid generated continuation")
    if accepted != len(proposed) and not remove(next_position, -1):
        raise ValueError("Recurrent rollback refused")
    if position() != next_position - 1:
        raise ValueError("Recurrent position drift")
    return (*confirmed, *proposed[:accepted], bonus)
