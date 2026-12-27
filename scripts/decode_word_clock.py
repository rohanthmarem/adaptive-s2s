from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from itertools import pairwise
from statistics import median

from decode_opening_clock import RATE, time_blocks
from decode_release_boundary import ABBREVIATION, STALL_S, complete

from inkling_duplex.phrases import PhraseSplitter, speakable

MS = RATE // 1000
TRIGGERS = (
    ("Got", "Got it,"),
    ("Sound", "Sounds good,"),
    ("Oh nice", "Oh nice,"),
    ("Oh no", "Oh no."),
    ("Oh, ok", "Oh, okay."),
)
CLOSED = re.compile(
    "and|are|been|but|can|for|from|had|has|have|like|little|long|lot|may|might|more|much|not|our|really|such|"
    "than|that|the|their|then|there|they|this|too|very|was|were|what|when|which|who|with|would|you|your"
)
EMPHASIS = re.compile("amazing|awesome|cool|exciting|fantastic|fun|good|great|huge|incredible|lovely|nice|wonderful")
INTERJECTION = re.compile(r"(?:Oh[,!]?|Ah[,!]?|Wow[,!]?|Ha!|Ouch[,!]?|Yikes[,!]?|That(?:'s| is)|I'm|It(?:'s| is)) ")
QUESTION = re.compile(r"(?:Wait,|A whole|Every|Are you|Did you|Do you|You mean|What|How|Why) ")
GENERIC = re.compile(r"(?:Got it|Sounds good|Oh(?:,? (?:okay|no|nice|wow))|All right|I see)[.!?,]")
NOMINAL_STEP = 32
FAST_STEP = 8
LEAD_LIMIT = 0.80
PIECE_LIMIT = 0.09
MAX_TRIES = 3


@dataclass(frozen=True)
class Plan:
    predict: bool = False
    tick_ms: int = NOMINAL_STEP
    edges: bool = False
    tail: bool = False
    continuation: bool = False
    hold_ms: int = 0
    launch_ms: float = 3
    drain_ms: float = 20
    cap: bool = True
    speed_gate: bool = True
    force_miss: bool = False


@dataclass(frozen=True)
class Forecast:
    text: str
    start: float
    stop: float
    exact: bool


@dataclass(frozen=True)
class Dispatch:
    blocks: tuple
    attempts: int = 0
    accepted: bool = False
    work_ms: float = 0
    debit_ms: float = 0
    floor: float = 0
    tick_ms: int = NOMINAL_STEP
    target: int = 0


def guess(text, continuation=False):
    if not complete(text) or not re.fullmatch(r"[A-Za-z ,!'’]+", text) or text[-1] == " ":
        return None
    prefix = speakable(text)
    if not continuation:
        for trigger, phrase in TRIGGERS:
            if prefix.startswith(trigger) and phrase.startswith(prefix) and prefix != phrase:
                return phrase
    words = prefix.split()
    if not 2 <= len(words) <= 12 or not re.fullmatch(r"[a-zA-Z]{3,}", words[-1]) or ABBREVIATION.search(prefix + "."):
        return None
    last = words[-1].lower()
    if CLOSED.fullmatch(last):
        return None
    if QUESTION.match(prefix):
        return prefix + "?"
    if continuation:
        return prefix + "."
    if INTERJECTION.match(prefix):
        return prefix + ("!" if EMPHASIS.fullmatch(last) else ".")
    return None


def cadence(times):
    if not times or times[0] >= LEAD_LIMIT:
        return False
    steps = [b - a for a, b in pairwise(times)]
    return not steps or max(steps) < STALL_S and median(steps) < PIECE_LIMIT


def forecast(events, end, speed_gate=True, continuation=False):
    splitter = PhraseSplitter()
    splitter.emitted = int(continuation)
    active = None
    seen = []
    proposals = []

    def stop(at, target=None):
        nonlocal active
        if active:
            text, started = active
            proposals.append(Forecast(text, started, at, text == target))
            active = None

    for piece, at in events:
        if not math.isfinite(at) or at < 0 or seen and at < seen[-1]:
            raise ValueError("Nonmonotone public piece")
        if seen and at - seen[-1] >= STALL_S:
            stop(seen[-1] + STALL_S)
            return proposals
        seen.append(at)
        if "<" in piece or ">" in piece or "\x00" in piece or speed_gate and not cadence(seen):
            stop(at)
            return proposals
        committed = splitter.feed(piece)
        prospective = committed[0] if committed else splitter.preview()
        if prospective:
            stop(at, prospective)
            return proposals
        if active and not active[0].startswith(speakable(splitter.buffer)):
            stop(at)
        if (
            not active
            and len(proposals) < MAX_TRIES + 2 * continuation
            and (candidate := guess(splitter.buffer, continuation))
        ):
            active = (candidate, at)
    if not math.isfinite(end) or seen and end < seen[-1]:
        raise ValueError("Invalid stop clock")
    stop(min(end, seen[-1] + STALL_S) if seen else end)
    return proposals


def early_limit(samples):
    if samples < 0.9 * RATE:
        return 32
    if samples < 1.12 * RATE:
        return 64
    return 128


def after_opening(events):
    splitter = PhraseSplitter()
    for piece, at in events:
        if "<" in piece or ">" in piece:
            return
        if splitter.emitted:
            yield piece, at
            continue
        committed = splitter.feed(piece)
        if committed:
            if len(committed) != 1 or not GENERIC.fullmatch(committed[0]):
                return
            if splitter.buffer:
                yield splitter.buffer, at


def dispatch(trial, plan):
    if plan.drain_ms < 0 or plan.launch_ms < 0 or plan.hold_ms < 0 or plan.tick_ms not in (8, 16, 32):
        raise ValueError("Invalid forecast cost or callback period")
    times = [at for at in trial.tokens["token_times"] if at <= trial.head["confirmed_s"]]
    fast = not plan.speed_gate or cadence(times)
    tick = plan.tick_ms if fast else NOMINAL_STEP
    continuation = times[0] >= LEAD_LIMIT and plan.continuation and GENERIC.fullmatch(trial.head["text"])
    target = int(bool(continuation))
    if target == 0 and not plan.predict or len(trial.blocks) <= target:
        return Dispatch(trial.blocks, tick_ms=tick)
    block = trial.blocks[target]
    utterance = trial.observed["schedule"][target]
    requested = utterance["preview_s"]
    commit = trial.observed["confirmations"][target][0]
    record = trial.observed["renders"][target]
    pieces = after_opening(trial.events) if target else trial.events
    proposals = forecast(pieces, trial.tokens["total_s"], plan.speed_gate and not target, bool(target))
    original = record["start_s"]
    duration = record["finish_s"] - original
    ambiguous = original + 1e-7 < requested or record["text"] != utterance["text"]
    notify = block.time - max(record["finish_s"], commit)
    if duration < 0 or notify < 0 or any(p.stop > requested + 1e-7 for p in proposals):
        raise ValueError("Unmatched private render")
    busy = trial.blocks[target - 1].time if target else 0
    work = 0.0
    attempts = 0
    for p in proposals:
        launched = max(busy, p.start + plan.launch_ms / 1000)
        if launched >= p.stop:
            continue
        attempts += 1
        verified = p.exact and p.text == utterance["text"] and p.stop == requested
        if verified and not plan.force_miss and not ambiguous:
            if record["hit"]:
                attempts -= 1
                break
            finish = launched + duration
            ready = max(commit, finish) + notify
            floor = max(commit, requested + duration) if plan.cap and not target else 0
            blocks = trial.blocks[:target] + (replace(block, time=ready),) + trial.blocks[target + 1 :]
            return Dispatch(
                blocks, attempts=attempts, accepted=True, work_ms=work * 1000, floor=floor, tick_ms=tick, target=target
            )
        busy = (requested if p.exact and not verified else p.stop) + plan.drain_ms / 1000
        work += busy - launched
    debit = max(0, busy - original) if attempts else 0
    shifted = trial.blocks[:target] + tuple(replace(b, time=b.time + debit) for b in trial.blocks[target:])
    return Dispatch(shifted, attempts=attempts, work_ms=work * 1000, debit_ms=debit * 1000, tick_ms=tick, target=target)


@dataclass(frozen=True)
class Playback:
    starts: tuple
    end: int
    gap: int
    lead: int
    tail: int


def aligned(at, tick, phase):
    return phase * MS + tick * MS * math.ceil((at * RATE - phase * MS) / (tick * MS))


def player(trial, route, plan, quiet, phase=0):
    def arrival(at):
        return aligned(at, route.tick_ms, phase)

    first = route.blocks[0]
    if any(
        b.time < c[0] or b.samples != old.samples
        for b, c, old in zip(route.blocks, trial.observed["confirmations"], trial.blocks, strict=True)
    ):
        raise ValueError("Unconfirmed or changed release")
    start = arrival(first.time)
    if plan.hold_ms and trial.tokens["first_token_s"] >= LEAD_LIMIT and GENERIC.fullmatch(trial.head["text"]):
        next_time = route.blocks[1].time if len(route.blocks) > 1 else trial.tokens["total_s"]
        start = max(start, arrival(min(first.time + plan.hold_ms / 1000, next_time)))
    lead = quiet.head if plan.edges and route.tick_ms == FAST_STEP else 0
    if route.floor:
        earliest = aligned(route.floor, NOMINAL_STEP, phase) - early_limit(first.samples) * MS
        start = max(start, earliest)
        if start - lead < earliest:
            lead = 0
    elif first.samples < 1.12 * RATE:
        lead = 0
    stop = start + first.samples - lead
    tail = 0
    if plan.tail and quiet.tail:
        buffered = arrival(max(route.blocks[-1].time, trial.tokens["total_s"]))
        if buffered + route.tick_ms * MS <= stop - quiet.tail - quiet.guard:
            tail = quiet.tail
            stop -= tail
    starts = [start]
    worst = 0
    for block in route.blocks[1:]:
        at = max(stop, arrival(block.time))
        worst = max(worst, at - stop)
        starts.append(at)
        stop = at + block.samples
    return Playback(tuple(starts), stop, worst, lead, tail)


def compare(trial, route, plan, quiet, phase=0):
    before, end, gaps = time_blocks(trial.blocks, phase)
    after = player(trial, route, plan, quiet, phase)
    original_starts = time_blocks(trial.blocks)[0]
    head_offset = max(0, round(trial.metrics["onset_ms"] * MS) - original_starts[0])
    head = (before[0] - after.starts[0] + min(after.lead, head_offset)) / MS
    index = trial.index
    delta = (before[index] - after.starts[index]) / MS
    word = trial.metrics["content_word_ms"]
    original = original_starts[index]
    if word is not None and not original <= round(word * MS) < original + trial.blocks[index].samples:
        word = None
    word_head = 0 if word is None or index else min(after.lead, round(word * MS) - original)
    return {
        "word": delta + word_head / MS if word is not None else None,
        "phrase": delta if index else head,
        "onset": head,
        "final": (end - after.end) / MS,
        "old_gap": max(gaps) / MS,
        "gap": after.gap / MS,
        "head": after.lead,
        "tail": after.tail,
        "uncertain_cut": word is not None and index == 0 and round(word * MS) < original + after.lead,
        "word_before": None if word is None else word + (before[index] - original) / MS,
    }
