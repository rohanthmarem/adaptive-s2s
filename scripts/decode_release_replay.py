from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import pairwise
from math import isclose
from statistics import median

from decode_opening_clock import Block, time_blocks
from decode_release_boundary import STALL_S, events
from synthesis_schedule import anchor

from inkling_duplex.phrases import speakable

RATE = 24000
SHORT = 0.736
ON_DEMAND = 0.165242
MODES = ("current", "default", "cap2", "cap4", "min1", "guarded", "immediate", "lead", "late", "bounded")
BANKS = ("bank", "paced_bank")


class UnsafeSpeech(ValueError):
    pass


@dataclass(frozen=True)
class Job:
    text: str
    request: float
    commit: float | None
    cancel: float | None = None


def requests(stream):
    work = []
    pending = None
    for event in stream:
        if pending is not None:
            if event.op == "confirm" and pending.text == event.text:
                work.append(replace(pending, commit=event.at))
                pending = None
                continue
            work.append(replace(pending, cancel=event.at))
            pending = None
        if event.op == "preview" and event.text:
            pending = Job(event.text, event.at, None)
        elif event.op == "confirm":
            work.append(Job(event.text, event.at, event.at))
        elif event.op == "abort":
            raise UnsafeSpeech("Truncated or unsafe reply")
    if pending or not work or not any(j.commit is not None for j in work):
        raise UnsafeSpeech("Missing completed speech")
    return tuple(work)


def phrases(jobs):
    return [j.text for j in jobs if j.commit is not None]


def publication(job, complete, *, valid_until=None, current=True):
    if not current or job.cancel is not None or job.commit is None:
        return None
    ready = max(complete, job.commit)
    return ready if valid_until is None or ready < valid_until else None


@dataclass(frozen=True)
class Cost:
    service: float
    samples: int
    wait: float = 0
    notify: float = 0
    publish: float = 0


@dataclass(frozen=True)
class Reference:
    jobs: tuple[Job, ...]
    costs: tuple[Cost, ...]
    onset: float
    baseline: tuple[Block, ...] | None


def observed(trial):
    jobs = requests(events(trial.tokens, "current"))
    obs = trial.observed
    schedule = [(p["text"], p["preview_s"], p["confirmed_s"]) for p in obs["schedule"]]
    if [(j.text, j.request, j.commit) for j in jobs if j.commit is not None] != schedule:
        raise ValueError("The baseline punctuation preview does not reproduce")
    idx = 0
    previous = 0
    costs = []
    renders = iter(obs["renders"])
    record = next(renders, None)
    for job in jobs:
        if job.cancel is not None and (
            not record or record["text"] != job.text or record["start_s"] > job.cancel + 0.02
        ):
            costs.append(Cost(0, 0))
            continue
        if not record or record["text"] != job.text:
            raise ValueError("Cannot place measured TTS job")
        start, stop = record["start_s"], record["finish_s"]
        wait = start - max(previous, job.request)
        if wait < -1e-6 or stop < start:
            raise ValueError("Invalid render chronology")
        previous = stop
        if job.cancel is not None:
            costs.append(Cost(stop - start, 0, wait))
        else:
            block = trial.blocks[idx]
            confirm, text = obs["confirmations"][idx]
            if text != job.text or block.time < max(stop, confirm):
                raise ValueError("Playback before confirmation")
            costs.append(Cost(stop - start, block.samples, wait, confirm - job.commit, block.time - max(stop, confirm)))
            idx += 1
        record = next(renders, None)
    if record or idx != len(trial.blocks):
        raise ValueError("Unaccounted speaker work")
    starts = time_blocks(trial.blocks)[0]
    onset = trial.metrics["onset_ms"] / 1000 - starts[0] / RATE
    return Reference(jobs, tuple(costs), onset, trial.blocks)


def duration_weight(text):
    return sum(c.isalnum() for c in text) + 2 * len(text.split())


def fit(points):
    xs, ys = zip(*points, strict=True)
    x, y = sum(xs) / len(xs), sum(ys) / len(ys)
    slope = sum((a - x) * (b - y) for a, b in points) / sum((a - x) ** 2 for a in xs)
    return y - slope * x, slope


@dataclass(frozen=True)
class Proxy:
    duration: tuple[float, float]
    service: tuple[float, float]
    onset: float

    @classmethod
    def learn(cls, trials):
        data = []
        lags = []
        for trial in trials:
            ref = observed(trial)
            lags.append(ref.onset)
            for j, cost in zip(ref.jobs, ref.costs, strict=True):
                if j.commit is not None:
                    data.append((duration_weight(j.text), cost.samples / RATE, trial.observed["speed"], cost.service))
        return cls(
            fit([(x, d * speed) for x, d, speed, _ in data]),
            fit([(d, service) for _, d, _, service in data]),
            median(lags),
        )

    def estimate(self, text, speed):
        duration = max(0.20, self.duration[0] + self.duration[1] * duration_weight(text)) / speed
        service = max(0.05, self.service[0] + self.service[1] * duration)
        return Cost(service, round(duration * RATE))

    def reference(self, row, speed):
        jobs = requests(events(row, "current"))
        return Reference(jobs, tuple(self.estimate(j.text, speed) for j in jobs), self.onset, None)


@dataclass(frozen=True)
class Profile:
    duration: float = SHORT
    service: float = ON_DEMAND
    onset_extra: float = 0
    rest_scale: float = 1
    miss_drain: float | None = None


@dataclass(frozen=True)
class Outcome:
    jobs: tuple[Job, ...]
    blocks: tuple[Block, ...]
    onset: float
    changed: bool
    detached: bool
    cancellations: int
    service: float
    commit: float
    request: float
    hold: float
    word_offset: int
    declined: bool
    hit: bool

    def positions(self, phase=0):
        starts, end, gaps = time_blocks(self.blocks, phase)
        return {
            "onset": starts[0] / 24 + self.onset * 1000,
            "anchor_block": starts[self.word_offset] / 24,
            "end": end / 24,
            "gap": max(gaps) / 24,
            "gap_total": sum(gaps) / 24,
        }


def placement(parts, text):
    left = anchor(text)
    for index, part in enumerate(parts):
        size = len(part.split())
        if left < size:
            return index
        left -= size
    raise ValueError("Lost the first substantive word")


def launch(ready, commit, next_boundary, times, length, strategy):
    if strategy == "immediate":
        return ready
    if strategy == "late":
        return max(ready, next_boundary)
    prior = [t for t in times if t <= commit]
    steps = [b - a for a, b in pairwise(prior)]
    cadence = median(steps) if steps else STALL_S
    budget = 0.230 + min(0.50, 5 * cadence)
    earliest = max(ready, commit + max(0, budget - length))
    if earliest == ready and ready - commit <= STALL_S:
        return ready
    latest = commit
    for at in times:
        if at < commit:
            continue
        if at >= next_boundary:
            break
        if at - latest > STALL_S:
            break
        if at >= earliest:
            return at
        latest = at
    return max(ready, next_boundary)


def simulate(row, speed, ref, proxy, mode, profile=Profile(), bank=None):
    policy = "lead" if mode in ("immediate", "late", "bounded") else mode
    jobs = ref.jobs if mode in ("current", *BANKS) else requests(events(row, policy))
    parts = phrases(jobs)
    original = phrases(ref.jobs)
    declined = False
    if mode == "bounded" and not 0.24 <= profile.duration / speed <= 0.48:
        proposal = next(j for j in jobs if j.commit is not None)
        if len(parts[0].split()) == 1 and original[0].startswith(parts[0] + " "):
            fallback = requests(events(row, "guarded"))
            rejected = replace(proposal, commit=None, cancel=proposal.request + profile.service)
            jobs = (*jobs[: jobs.index(proposal)], rejected, *fallback)
            declined = True
            parts = phrases(jobs)
    if speakable(" ".join(parts)) != speakable(row["text"]):
        raise UnsafeSpeech("Speech is no longer the original ordered text")
    changed = parts != original
    detached = changed and len(parts[0].split()) == 1 and original[0].startswith(parts[0] + " ")
    if policy == "lead" and detached and not parts[0].endswith((",", "!")):
        raise ValueError("An unpunctuated fragment was released")
    paired = list(zip(ref.jobs, ref.costs, strict=True))
    base_cost = next(c for j, c in paired if j.commit is not None)
    first = next(j for j in jobs if j.commit is not None)
    cached = bank.get((first.text, speed)) if mode in BANKS and bank else None
    worker = busy = hold = 0.0
    cancellations = 0
    blocks = []
    for i, job in enumerate(jobs):
        original_job = next(((j, c) for j, c in paired if j == job), None)
        if not original_job and job.commit is not None:
            original_job = next(((j, c) for j, c in paired if j.text == job.text and j.commit == job.commit), None)
        if original_job:
            paired.remove(original_job)
            cost = original_job[1]
        elif job.request <= first.request and len(job.text.split()) == 1 and job.text.endswith((",", "!", "?", ".")):
            cost = Cost(profile.service, round(RATE * profile.duration / speed), base_cost.wait, 0, base_cost.publish)
        else:
            cost = proxy.estimate(job.text, speed)
            if len(blocks) == 1 and detached and original[0] == " ".join(parts[:2]):
                cost = replace(
                    cost,
                    service=base_cost.service * profile.rest_scale,
                    wait=base_cost.wait,
                    notify=base_cost.notify,
                    publish=base_cost.publish,
                )
        if job is first and cached:
            if cost.samples != cached.samples:
                raise ValueError("The archived first block does not match its cached length")
            cost = replace(cost, service=0.002)
        start = max(worker, job.commit if job is first and cached else job.request) + cost.wait
        finish = start + cost.service
        if job.cancel is not None:
            cancellations += 1
            if not original_job:
                if start >= job.cancel:
                    continue
                if profile.miss_drain is not None:
                    finish = min(finish, job.cancel + profile.miss_drain)
        busy += finish - start
        worker = finish
        if job.commit is None:
            continue
        ready = max(finish, job.commit + cost.notify) + cost.publish
        if job is first and cached and mode == "paced_bank":
            prior = [t for t in row["token_times"] if t <= job.commit]
            intervals = [b - a for a, b in pairwise(prior)]
            cadence = median(intervals) if intervals else STALL_S
            hold = min(0.112, max(0, 0.440 + 8 * cadence - cost.samples / RATE))
            ready += hold
        if detached and policy == "lead" and not blocks:
            opening = launch(
                ready, job.commit, jobs[i + 1].request, [*row["token_times"], row["total_s"]], cost.samples / RATE, mode
            )
            hold = opening - ready
            ready = opening
        release = publication(job, ready)
        if release is None or ready + 1e-7 < job.commit or cost.samples <= 0:
            raise ValueError("Invalid or unconfirmed release")
        blocks.append(Block(release, cost.samples))
    if mode == "current" and ref.baseline:
        for a, b in zip(ref.baseline, blocks, strict=True):
            if a.samples != b.samples or not isclose(a.time, b.time, abs_tol=1e-7):
                raise ValueError("Measured block replay drift")
    return Outcome(
        jobs,
        tuple(blocks),
        ref.onset + (profile.onset_extra if parts[0] != original[0] else 0),
        changed,
        detached,
        cancellations,
        busy,
        first.commit,
        first.request,
        hold,
        placement(parts, row["text"]),
        declined,
        cached is not None,
    )
