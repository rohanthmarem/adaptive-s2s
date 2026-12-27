from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .reasoning_floor_time_data import BINS, STEP

STEP_MS = STEP // 1000
HORIZON_MS = STEP_MS * BINS
PRICE = 0.02
PRICES = {"low_cost": 0.005, "bellman": PRICE, "high_cost": 0.05}
ROUTABLE = {"role": 3, "continuation": 2}
SCHEDULE = tuple(range(0, HORIZON_MS + 1, STEP_MS))


def route(p, n):
    eligible = p[..., :n]
    return np.where(eligible.max(-1) >= 0.75, eligible.argmax(-1), n)


def suffix(a):
    return np.cumsum(a[:, ::-1], axis=1)[:, ::-1]


def utility(p, n):
    return np.maximum(4 * p[..., :n].max(-1) - 3, 0)


@dataclass(frozen=True, slots=True)
class Plan:
    deadline_ticks: int
    quiet_action: int
    on_activity: tuple[int, ...]

    def __post_init__(self):
        if not 0 <= self.deadline_ticks <= BINS or self.deadline_ticks != len(
            self.on_activity
        ):
            raise ValueError("Inconsistent stopping plan")

    def start(self):
        return Listener(self)


@dataclass(slots=True)
class Listener:
    plan: Plan
    elapsed_ticks: int = 0
    action: int | None = None

    def __post_init__(self):
        if not self.plan.deadline_ticks:
            self.action = self.plan.quiet_action

    @property
    def elapsed_ms(self):
        return self.elapsed_ticks * STEP_MS

    def advance(self, started: bool):
        if self.action is not None:
            raise ValueError("Decision already issued")
        if type(started) is not bool:
            raise TypeError("Expected the current activity bit")
        if started:
            self.action = self.plan.on_activity[self.elapsed_ticks]
        self.elapsed_ticks += 1
        if self.action is None and self.elapsed_ticks == self.plan.deadline_ticks:
            self.action = self.plan.quiet_action
        return self.action


@dataclass(frozen=True, slots=True)
class Decisions:
    action: np.ndarray
    delay: np.ndarray
    top: np.ndarray
    confidence: np.ndarray


class Tree:
    def __init__(self, mass, leaf, task):
        self.n = ROUTABLE[task]
        self.rows = np.arange(len(mass))
        self.mass = np.asarray(mass, dtype=np.float64)
        self.leaf = np.asarray(leaf, dtype=np.float64)
        if self.mass.shape != (len(self.rows), BINS + 1) or self.leaf.shape != (
            *self.mass.shape,
            4 if task == "role" else 2,
        ):
            raise ValueError("Wrong support for observations or actions")
        for probabilities in (self.mass, self.leaf):
            if np.any(probabilities < 0) or not np.allclose(
                probabilities.sum(-1), 1, rtol=1e-5
            ):
                raise ValueError("Expected conditional distributions")
        if np.any(self.mass <= 0):
            raise ValueError("Every continuation needs positive support")
        self.surviving = suffix(self.mass)
        self.quiet = (
            suffix(self.leaf * self.mass[..., None]) / self.surviving[..., None]
        )
        self.quiet[:, -1] = self.leaf[:, -1]
        self.actions = route(self.leaf, self.n)
        self.stops = route(self.quiet, self.n)

    def deadline(self, mode):
        limit = np.full(len(self.rows), BINS, dtype=np.int8)
        if mode == "onset":
            return limit
        if mode == "confidence":
            return np.where(self.stops[:, 0] == self.n, limit, 0)
        if mode in ("exact", "preserve_top"):
            agrees = self.actions == self.actions[:, -1:]
            if mode == "preserve_top":
                agrees &= self.leaf.argmax(-1) == self.leaf[:, -1:].argmax(-1)
            suffix_agrees = np.logical_and.accumulate(agrees[:, ::-1], axis=1)[:, ::-1]
            return suffix_agrees.argmax(1)
        if mode not in PRICES:
            raise ValueError("Unknown policy")
        cost = PRICES[mode] / BINS
        remaining = self.surviving * utility(self.quiet, self.n)
        event = self.mass * utility(self.leaf, self.n)
        value = event[:, -1]
        for i in reversed(range(BINS)):
            wait = value + event[:, i] - cost * self.surviving[:, i]
            stop = remaining[:, i]
            limit = np.where(stop >= wait, i, limit)
            value = np.maximum(stop, wait)
        return limit

    def compile(self, mode):
        limits = self.deadline(mode)
        quiet = (
            self.actions[:, -1]
            if mode in ("exact", "preserve_top")
            else self.stops[self.rows, limits]
        )
        return [
            Plan(int(t), int(a), tuple(map(int, events[:t])))
            for t, a, events in zip(limits, quiet, self.actions, strict=True)
        ]

    def decide(self, first, mode):
        first = np.asarray(first)
        if (
            first.shape != self.rows.shape
            or first.dtype.kind not in "iu"
            or np.any(first < 0)
            or np.any(first > BINS)
        ):
            raise ValueError("First event outside supported bins")
        constant = isinstance(mode, int)
        if constant:
            if mode not in SCHEDULE:
                raise ValueError("Unsupported fixed waiting time")
            limit = np.full(len(first), mode // STEP_MS, dtype=np.int8)
        else:
            limit = self.deadline(mode)
        hit = first < limit
        elapsed = limit if constant else np.minimum(first + 1, limit)
        observed = self.leaf[self.rows, first]
        p = np.where(hit[:, None], observed, self.quiet[self.rows, limit])
        act = route(p, self.n)
        if mode in ("exact", "preserve_top"):
            act = np.where(hit, act, self.actions[:, -1])
        top = p.argmax(-1)
        if mode == "preserve_top":
            top = np.where(hit, top, self.leaf[:, -1].argmax(-1))
        return Decisions(
            act, elapsed.astype(np.int16) * STEP_MS, top, p[..., : self.n].max(-1)
        )
