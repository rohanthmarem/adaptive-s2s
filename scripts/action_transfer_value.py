import csv
import json
from dataclasses import dataclass

import numpy as np
from action_transfer_icsi import digest
from action_transfer_stage import PLAN
from action_transfer_stream import FRAME_MS, ON, SILENCE_MS

PROTOCOL = PLAN.with_name("action_transfer_value.json")
SPEC = json.loads(PROTOCOL.read_text())
TRAIN = SPEC["training"]
CLOCK = SPEC["clock"]
HORIZON = CLOCK["max_overlap_ms"]
STAGES = np.asarray(CLOCK["checks_after_gate_ms"], dtype=int)
TICKS = np.arange(FRAME_MS, HORIZON + 1, FRAME_MS)
K = len(STAGES)
DENIED = -np.inf
NEVER = K
MATCH = ("worker", "canceled", "false", "joint")
FIELDS = ("saved_ms", "worker_ms", "canceled", "false", "launched", "potential", "unknown", "acoustic_abort")
if SILENCE_MS != CLOCK["gate_quiet_ms"] or SILENCE_MS + HORIZON != CLOCK["confirm_quiet_ms"]:
    raise ValueError("Wrong confirmation clock")


def pinned(name):
    path = PLAN.with_name(name + ".json")
    if digest(path) != SPEC["pins"][name]:
        raise ValueError("Changed evidence input")
    return json.loads(path.read_text())


@dataclass(frozen=True)
class Service:
    token: np.ndarray
    phrase: np.ndarray
    work: np.ndarray

    @classmethod
    def of(cls, token, phrase):
        token = np.asarray(token, dtype=float)
        phrase = np.asarray(phrase, dtype=float)
        if (
            token.ndim != 1
            or not token.size
            or token.shape != phrase.shape
            or not np.isfinite(phrase).all()
            or not np.isfinite(token).all()
            or (token <= 0).any()
            or (phrase < token).any()
        ):
            raise ValueError("Incompatible decoder clocks")
        elapsed = np.arange(HORIZON + 1)
        return cls(token, phrase, np.minimum.outer(elapsed, phrase).mean(axis=1))

    @classmethod
    def load(cls):
        trace = PLAN.parents[2] / CLOCK["source"]
        protocol = trace.with_name("protocol.json")
        if (
            digest(trace) != SPEC["pins"]["decoder_rows"]
            or digest(protocol) != SPEC["pins"]["decoder_protocol"]
        ):
            raise ValueError("Changed decoder study")
        schema = json.loads(protocol.read_text())
        if (
            schema["first_phrase_s"] != "completion_request_to_PhraseSplitter_release_or_stream_end"
            or schema["audio_included"]
        ):
            raise ValueError("The reference is not a post-prefix phrase clock")
        token, phrase = [], []
        with trace.open() as f:
            for row in csv.DictReader(f):
                if any(row[k] != value for k, value in CLOCK["selection"].items()):
                    continue
                first = float(row["first_phrase_s"])
                prime = float(row["prime_s"])
                if not (
                    0 < first <= float(row["total_s"])
                    and prime > 0
                    and abs(first + prime - float(row["prime_to_phrase_s"])) <= 2.1e-6
                ):
                    raise ValueError("Bad post-prefix wall clock")
                phrase.append(first * 1000)
                token.append(float(row["first_token_wall_s"]) * 1000)
        if len(token) != CLOCK["rows"]:
            raise ValueError("Missing service measurements")
        return cls.of(token, phrase)

    def profile(self):
        def stats(x):
            return np.quantile(x, [0, 0.5, 0.95, 1]).tolist()

        return {
            "trace_count": len(self.token),
            "token_min_p50_p95_max_ms": stats(self.token),
            "phrase_min_p50_p95_max_ms": stats(self.phrase),
            "full_head_start_ms": float(self.work[HORIZON]),
            "eligible_fraction_token_ready_at_gate_launch": float((self.token <= HORIZON).mean()),
            "eligible_fraction_phrase_ready_at_gate_launch": float((self.phrase <= HORIZON).mean()),
        }


def observe(levels, cut):
    if cut < SILENCE_MS or cut % FRAME_MS or cut > len(levels) * FRAME_MS:
        raise ValueError("Invalid gate timestamp")
    start = cut // FRAME_MS
    tail = levels[start : start + len(TICKS)]
    voiced = np.flatnonzero(tail >= ON)
    delay = int(TICKS[voiced[0]]) if voiced.size else 0
    return delay, len(tail) * FRAME_MS


@dataclass(frozen=True)
class Tape:
    grade: np.ndarray
    resume: np.ndarray
    seen: np.ndarray
    source: np.ndarray
    turns: np.ndarray
    censored: np.ndarray | None = None

    def __post_init__(self):
        if self.censored is None:
            object.__setattr__(self, "censored", self.seen < HORIZON)
        if (
            self.grade.ndim != 1
            or self.turns.ndim != 1
            or not len(self.grade)
            or not np.isin(self.grade, [-1, 0, 1]).all()
            or any(x.shape != self.grade.shape for x in (self.resume, self.seen, self.source))
            or (self.seen % FRAME_MS).any()
            or (self.resume % FRAME_MS).any()
            or (self.resume < 0).any()
            or (self.seen < self.resume).any()
            or (self.seen > HORIZON).any()
            or (self.source < 0).any()
            or (self.source >= len(self.turns)).any()
            or (self.turns < 0).any()
            or self.censored.shape != self.grade.shape
            or self.censored.dtype != bool
            or np.any((self.grade >= 0) & self.censored)
            or np.any((self.seen < HORIZON) & ~self.censored)
        ):
            raise ValueError("Invalid eligibility ledger")
        if (self.grade == 1).sum() > self.turns.sum():
            raise ValueError("More credited anchors than actual complete turns")

    @property
    def possible(self):
        return (self.grade == 1) & (self.resume == 0)

    @property
    def canceled(self):
        return (self.grade == 0) | (self.resume > 0)

    @property
    def stop(self):
        return np.where(self.resume, self.resume, HORIZON)

    @property
    def alive(self):
        return (self.stop[:, None] > STAGES) & (self.seen[:, None] >= STAGES)

    def outcomes(self):
        hazard = np.searchsorted(STAGES[1:], self.resume, side="left")
        terminal = np.select([self.grade == 1, self.grade == 0], [K, K + 1], K + 2)
        return np.where(self.resume > 0, hazard, terminal)

    def totals(self):
        return np.column_stack(
            [
                self.turns,
                np.bincount(self.source, minlength=len(self.turns)),
                np.bincount(self.source[self.grade == 0], minlength=len(self.turns)),
            ]
        )

    def choose(self, priority, threshold):
        if priority.shape != self.alive.shape or np.isnan(priority).any():
            raise ValueError("Invalid action scores")
        if threshold is None:
            return np.full(len(self.grade), NEVER, dtype=int)
        accepted = (priority >= threshold) & self.alive
        return np.where(accepted.any(axis=1), accepted.argmax(axis=1), NEVER)

    def summary(self):
        return {
            "gates": len(self.grade),
            "human_complete": int(self.turns.sum()),
            "sources": len(self.turns),
            "aligned_safe": int((self.grade == 1).sum()),
            "aligned_unsafe": int((self.grade == 0).sum()),
            "unaligned": int((self.grade < 0).sum()),
            "possible": int(self.possible.sum()),
            "acoustic_abort": int((self.resume > 0).sum()),
            "censored_before_confirmation": int((self.seen < HORIZON).sum()),
            "censored_for_label": int(self.censored.sum()),
            "stage_survivors": self.alive.sum(axis=0).tolist(),
            "outcomes": np.bincount(self.outcomes(), minlength=K + 3).tolist(),
        }


def payoffs(tape, fitting, service):
    categories = tape.outcomes()
    freq = np.zeros((K + 3, len(TICKS) + 1))
    for j in range(K):
        eligible = fitting[categories[fitting] == j]
        if not eligible.size:
            raise ValueError("Missing onset interval")
        counts = np.bincount(tape.resume[eligible] // FRAME_MS - 1, minlength=len(TICKS))
        freq[j, :-1] = counts / counts.sum()
    freq[K:, -1] = 1
    ends = np.r_[TICKS, HORIZON]
    elapsed = np.maximum(0, ends[:, None] - STAGES)
    work = freq @ service.work[elapsed]
    cancel = freq @ (elapsed > 0).astype(float)
    cancel[[K, K + 2]] = 0
    gain = np.zeros_like(work)
    gain[K] = service.work[HORIZON - STAGES]
    return gain, work, cancel


def priorities(values, price, staged):
    gain, work, cancel = values
    if any(x.shape != gain.shape or not np.isfinite(x).all() for x in values) or price < 0:
        raise ValueError("Invalid expected utility")
    cost = work + price * cancel
    ranking = gain / np.maximum(cost, 1e-9)
    if not staged:
        ranking[:, 1:] = DENIED
        return ranking
    for j in range(K - 1):
        later = slice(j + 1, K)
        extra = gain[:, j, None] - gain[:, later]
        penalty = cost[:, j, None] - cost[:, later]
        relative = extra / np.maximum(penalty, 1e-9)
        ranking[:, j] = np.minimum(ranking[:, j], relative.min(axis=1))
    return ranking


def caps(totals):
    limits = TRAIN["resources"]
    return totals[..., [1, 1, 2]] * [
        limits["worker_ms_per_gate"],
        limits["cancel_per_gate"],
        limits["known_unsafe_fraction"],
    ]


def describe(metrics, turns):
    row = dict(zip(FIELDS, metrics.tolist(), strict=True))
    row["ms_per_complete"] = row["saved_ms"] / turns
    return row


@dataclass(frozen=True)
class Frontier:
    levels: np.ndarray
    edges: np.ndarray
    source: np.ndarray
    increments: np.ndarray

    @classmethod
    def build(cls, priority, tape, service):
        if priority.shape != tape.alive.shape or np.isnan(priority).any() or np.isposinf(priority).any():
            raise ValueError("Invalid scores")
        scores = np.where(tape.alive, priority, DENIED)
        maximum = np.maximum.accumulate(scores, axis=1)
        crossed = scores > np.column_stack([np.full(len(scores), DENIED), maximum[:, :-1]])
        idx, step = np.nonzero(crossed)
        if not idx.size:
            raise ValueError("Empty frontier")
        levels = scores[idx, step]
        first = np.r_[idx[:-1] != idx[1:], True]
        duration = service.work[tape.stop[idx] - STAGES[step]]
        increment = duration - np.where(first, 0.0, np.roll(duration, -1))
        if (increment < -1e-8).any():
            raise ValueError("Nonmonotone worker time")
        possible = tape.possible[idx]
        cancel = tape.canceled[idx]
        amounts = np.column_stack(
            [
                increment * possible,
                increment,
                first & cancel,
                first & (tape.grade[idx] == 0),
                first,
                first & possible,
                first & ~possible & ~cancel,
                first & (tape.resume[idx] > 0),
            ]
        )
        order = np.argsort(-levels, kind="stable")
        levels = levels[order]
        edges = np.flatnonzero(np.r_[levels[:-1] != levels[1:], True])
        return cls(levels[edges], edges, tape.source[idx[order]], amounts[order])

    def operating_point(self, totals):
        values = np.cumsum(self.increments, axis=0)[self.edges]
        valid = (values[:, 1:4] <= caps(totals) + 1e-7).all(axis=1)
        if not valid.any():
            return None, np.zeros(len(FIELDS))
        best = int(np.argmax(np.where(valid, values[:, 0], -1)))
        return float(self.levels[best]), values[best]

    def interpolate(self, weights, limits):
        n = len(weights)
        bins = np.zeros((n, len(self.levels) + 1, len(FIELDS)))
        impact = weights[:, self.source]
        for col, delta in enumerate(self.increments.T):
            bins[:, 1:, col] = np.cumsum(impact * delta, axis=1)[:, self.edges]
        which = np.arange(n)[:, None]
        constrained = np.arange(1, 4)[None, :]
        point = np.count_nonzero(bins[:, :, 1:4] <= limits[:, None, :] + 1e-8, axis=1) - 1
        low = bins[which, point, constrained]
        high = bins[which, np.minimum(point + 1, len(self.levels)), constrained]
        ratio = np.divide(limits - low, high - low, out=np.zeros_like(low), where=high > low)
        index = point + np.clip(ratio, 0, 1)
        index = np.column_stack([index, index.min(axis=1)])
        left = index.astype(int)
        fraction = index - left
        early = bins[which, left]
        late = bins[which, np.minimum(left + 1, len(self.levels))]
        return early + fraction[:, :, None] * (late - early)

    def match(self, weights, totals):
        blocks = []
        for j in range(0, len(weights), 16):
            batch = weights[j : j + 16]
            blocks.append(self.interpolate(batch, caps(batch @ totals)))
        return np.concatenate(blocks)


def equalize(matched, random, field="canceled"):
    if field not in ("canceled", "false"):
        raise ValueError("Expected observed aborts or aligned negatives")
    column = FIELDS.index(field)
    stack = np.stack([v[:, 0] for v in matched.values()])
    target = stack[:, :, column].max(axis=0)
    difference = random[None, :, column] - stack[:, :, column]
    wanted = target[None, :] - stack[:, :, column]
    dilution = np.divide(wanted, difference, out=np.zeros_like(wanted), where=np.abs(difference) > 1e-8)
    possible = np.all((wanted < 1e-8) | (difference >= wanted - 1e-8), axis=0)
    possible &= np.all(np.abs(stack[:, :, 1] - random[None, :, 1]) < 1e-5, axis=0)
    paired = stack + dilution[:, :, None] * (random[None, :, :] - stack)
    paired[:, ~possible, :] = np.nan
    return dict(zip(matched, paired, strict=True)), dict(zip(matched, dilution, strict=True)), possible


def outcomes(tape, stage, service, ready_ms=0):
    if (
        stage.shape != tape.grade.shape
        or not np.isin(stage, np.arange(NEVER + 1)).all()
        or not 0 <= ready_ms <= HORIZON
    ):
        raise ValueError("Invalid decision index or readiness")
    start = np.maximum(np.r_[STAGES, HORIZON][stage], ready_ms)
    launch = (start < tape.stop) & (start <= tape.seen)
    elapsed = np.where(launch, tape.stop - start, 0)
    effort = service.work[elapsed]
    credit = launch & tape.possible
    cancel = launch & tape.canceled
    unknown = launch & ~(credit | cancel)
    return np.column_stack(
        [
            effort * credit,
            effort,
            cancel,
            launch & (tape.grade == 0),
            launch,
            credit,
            unknown,
            launch & (tape.resume > 0),
        ]
    ), elapsed


def marks(tape, step, service):
    values, elapsed = outcomes(tape, step, service)
    result = describe(values.sum(axis=0), int(tape.turns.sum()))
    by_source = np.stack(
        [np.bincount(tape.source, weights=col, minlength=len(tape.turns)) for col in values.T], axis=1
    )
    counts = ("launched", "canceled", "false", "potential", "unknown", "acoustic_abort")
    for k in counts:
        result[k] = int(result[k])
    if result["launched"] != result["canceled"] + result["potential"] + result["unknown"]:
        raise ValueError("Draft disposition mismatch")
    result["within_limits"] = bool(
        (values[:, 1:4].sum(axis=0) <= caps(tape.totals().sum(axis=0)) + 1e-7).all()
    )
    result["launch_by_delay"] = np.bincount(step, minlength=NEVER + 1)[:NEVER].tolist()
    if sum(result["launch_by_delay"]) != result["launched"]:
        raise ValueError("New request after a cancellation")
    result["manual_reject_after_quiet"] = result["canceled"] - result["acoustic_abort"]
    result["unaligned_abort"] = int(np.sum((elapsed > 0) & (tape.resume > 0) & (tape.grade < 0)))
    result["truncated_charged"] = int(np.sum((elapsed > 0) & (tape.seen < HORIZON) & (tape.resume == 0)))
    result["spent_on_forced_cancels_ms"] = float(values[:, 1] @ values[:, 2])
    result["spent_on_unassessed_ms"] = float(values[:, 1] @ values[:, 6])
    result["fraction_unassessed"] = result["unknown"] / result["launched"] if result["launched"] else None
    return result, by_source


def service_stress(tape, step, service):
    sensitivity = []
    durations = np.arange(HORIZON + 1)
    token_ready = (durations[:, None] >= service.token).mean(axis=1)
    phrase_ready = (durations[:, None] >= service.phrase).mean(axis=1)
    finished = np.where(durations[:, None] >= service.phrase, service.phrase, 0.0).mean(axis=1)
    remaining = np.maximum(0, service.token - durations[:, None]).mean(axis=1)
    for ready in CLOCK["ready_after_gate_ms"]:
        amounts, elapsed = outcomes(tape, step, service, ready)
        saved, worker, canceled, _, launched, possible, unknown, _ = amounts.sum(axis=0)
        credit = amounts[:, 5]
        overhead = remaining[elapsed]
        forced = amounts[:, 2]
        uncertain = amounts[:, 6]
        acoustic = amounts[:, 7]
        rejection = forced - acoustic
        cases = []
        for retention in CLOCK["retained_fraction"]:
            invalid = (1 - retention) * credit
            delayed = float(overhead @ (rejection + uncertain + invalid))
            cases.append(
                {
                    "unchanged_prompt_fraction": retention,
                    "conditional_credit_ms_per_complete": float(retention * saved / tape.turns.sum()),
                    "net_if_rejected_candidate_blocks_until_first_token_ms_per_complete": float(
                        (retention * saved - overhead @ invalid) / tape.turns.sum()
                    ),
                    "unreused_private_ms": float(worker - retention * saved),
                    "worker_ms_if_wait_for_token_on_abort": float(
                        worker + overhead @ (forced + uncertain + invalid)
                    ),
                    "possible_block_at_confirmation_ms": delayed,
                }
            )
        sensitivity.append(
            {
                "prompt_ready_after_gate_ms": ready,
                "launched": int(launched),
                "forced": int(canceled),
                "possible": int(possible),
                "unknown": int(unknown),
                "expected_token_ready_possible": float(token_ready[elapsed] @ credit),
                "expected_phrase_ready_possible": float(phrase_ready[elapsed] @ credit),
                "completed_phrase_only_ms_per_complete": float(finished[elapsed] @ credit / tape.turns.sum()),
                "expected_inflight_possible": float((1 - phrase_ready[elapsed]) @ credit),
                "expected_worker_ms": float(worker),
                "retention": cases,
            }
        )
    return sensitivity


def shorter_waits(tape, step, service):
    launch = np.r_[STAGES, HORIZON][step]
    result = {}
    for wait in [*STAGES, HORIZON]:
        head_start = np.maximum(0, wait - launch)
        result[str(int(wait + SILENCE_MS))] = float(
            service.work[head_start] @ tape.possible / tape.turns.sum()
        )
    return result


@dataclass(frozen=True)
class Snapshot:
    prompt_tokens: tuple[int, ...]
    state: bytes

    def __post_init__(self):
        if (
            type(self.prompt_tokens) is not tuple
            or not self.prompt_tokens
            or any(type(v) is not int or v < 0 for v in self.prompt_tokens)
            or type(self.state) is not bytes
            or not self.state
        ):
            raise ValueError("Expected complete immutable prompt and generation state")


class PrivateDraft:
    def __init__(self, priority, threshold):
        if len(priority) != K or any(np.isnan(p) or p == np.inf for p in priority):
            raise ValueError("Invalid stage scores")
        if threshold is not None and not np.isfinite(threshold):
            raise ValueError("Invalid threshold")
        self.scores = tuple(priority)
        self.threshold = threshold
        self.age = 0
        self.job = None
        self.closed = False

    def poll(self, level, snapshot=None, *, authorized=False):
        if self.closed:
            raise ValueError("Expired private draft")
        if snapshot is not None and type(snapshot) is not Snapshot:
            raise ValueError("Expected an exact input snapshot")
        if (self.age == 0 and level is not None) or (
            self.age and (not isinstance(level, (int, np.integer)) or not 0 <= level <= 200)
        ):
            raise ValueError("One quantized level per completed frame after the initial gate")
        if level is not None and level >= ON:
            return self.cancel()
        if self.job is not None and snapshot is not None and self.job != snapshot:
            return self.cancel()
        if self.age == HORIZON:
            if self.job is not None and authorized is True and snapshot == self.job:
                self.job = None
                self.closed = True
                return "reuse"
            return self.cancel()
        start = False
        if self.job is None and self.age in STAGES and snapshot is not None and self.threshold is not None:
            start = self.scores[int(np.searchsorted(STAGES, self.age))] >= self.threshold
            if start:
                self.job = snapshot
        self.age += FRAME_MS
        return "start" if start else "wait"

    def cancel(self):
        if self.closed:
            raise ValueError("Expired private draft")
        status = "cancel" if self.job is not None else "skip"
        self.closed = True
        self.job = None
        return status
