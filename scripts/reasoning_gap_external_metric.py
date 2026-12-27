from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from itertools import pairwise
from math import fsum, sqrt
from statistics import fmean, stdev

from reasoning_gap_data import require
from reasoning_gap_external_data import CONTROL, SPEC

REPORT = SPEC["measurement"]
CAP = REPORT["capped_ms"] * 1000
BUCKETS = (224_000, 608_000, 992_000, 1_600_000)
POST = CONTROL["postroll_ms"] * 1000
MAIN = tuple(CONTROL["main"])
ARMS = (
    *[f"fixed_{v}" for v in CONTROL["fixed_ms"]],
    "gamma_18",
    "gamma_19",
    "smart",
    *CONTROL["matched"],
)
BUCKET_LABELS = ("lt224", "224_607", "608_991", "992_1599", "gte1600")


@dataclass(frozen=True, slots=True)
class Span:
    start: int
    stop: int

    def __post_init__(self):
        require(0 <= self.start < self.stop, "Nonpositive labeled silence")

    def first(self, times, eof):
        at = bisect_left(times, self.start)
        if at < len(times) and times[at] < self.stop + int(self.stop == eof):
            return at
        return None

    @property
    def length(self):
        return self.stop - self.start

    @property
    def bucket(self):
        return BUCKET_LABELS[bisect_right(BUCKETS, self.length)]


@dataclass(frozen=True, slots=True)
class Reference:
    source: str
    cohort: str
    duration: int
    holds: tuple[Span, ...]
    end: Span | None

    def __post_init__(self):
        spans = self.holds + ((self.end,) if self.end is not None else ())
        require(
            spans
            and spans[-1].stop <= self.duration
            and all(a.stop <= b.start for a, b in pairwise(spans)),
            "Overlapping or invalid silence labels",
        )

    @property
    def primary_postroll(self):
        return self.source == "fdb"

    def endpoint(self, padded):
        if self.end is None or not padded:
            return self.end
        return Span(self.end.start, self.duration + POST)


@dataclass(frozen=True, slots=True)
class Observation:
    holds: int
    false: int
    before: bool
    outside: int
    actual: int
    end: bool
    delay: int | None
    absent: bool
    extra_end: int
    clean: bool

    @property
    def cost(self):
        return min(CAP, self.delay) / 1000 if self.delay is not None else CAP / 1000


def observe(ref, releases, checks, padded, early=0):
    eof = ref.duration
    cut = ref.end.start - early if ref.end is not None else eof + 1
    prior = bisect_left(releases, cut)
    holds = tuple(span for span in ref.holds if span.first(releases, eof) is not None)
    inside = sum(
        bisect_left(releases, min(cut, span.stop + int(span.stop == eof)))
        - bisect_left(releases, span.start)
        for span in holds
        if span.start < cut
    )
    original = bisect_right(releases, eof)
    if ref.end is None:
        return Observation(
            len(ref.holds),
            len(holds),
            bool(prior),
            prior - inside,
            original,
            False,
            None,
            False,
            0,
            prior == 0,
        )
    end = ref.endpoint(padded)
    last = bisect_left(releases, end.stop + int(end.stop == eof or padded))
    delay = max(0, releases[prior] - end.start) if last > prior else None
    absent = end.first(checks, eof + POST if padded else eof) is None
    return Observation(
        len(ref.holds),
        len(holds),
        bool(prior),
        prior - inside,
        original,
        True,
        delay,
        absent,
        max(0, last - prior - 1),
        prior == 0 and delay is not None and delay <= CAP,
    )


def mean(values):
    return fmean(values) if values else None


def distribution(values):
    if not values:
        return {"n": 0}
    ordered = sorted(values)
    stats = {
        "n": len(values),
        "mean": mean(values),
        "min": ordered[0],
        "max": ordered[-1],
    }
    for p in (50, 90, 95):
        at = (len(ordered) - 1) * p / 100
        j = int(at)
        remainder = at - j
        stats[f"p{p}"] = (
            ordered[j] * (1 - remainder)
            + ordered[min(len(values) - 1, j + 1)] * remainder
        )
    return stats


def summarize(obs):
    ends = [x for x in obs if x.end]
    successful = [x.delay / 1000 for x in ends if x.delay is not None]
    return {
        "rows": len(obs),
        "n_holds": sum(x.holds for x in obs),
        "rows_with_hold": sum(x.holds > 0 for x in obs),
        "n_ends": len(ends),
        "n_truncated": len(obs) - len(ends),
        "failed_holds": sum(x.false for x in obs),
        "rows_with_failed_hold": sum(x.false > 0 for x in obs),
        "premature_rows": sum(x.before for x in obs),
        "premature_ending_rows": sum(x.before for x in ends),
        "premature_truncated_rows": sum(x.before for x in obs if not x.end),
        "off_span_premature_rows": sum(x.outside > 0 for x in obs),
        "off_span_premature_releases": sum(x.outside for x in obs),
        "any_original_release_rows": sum(x.actual > 0 for x in obs),
        "no_end_check": sum(x.absent for x in ends),
        "missed_ends": len(ends) - len(successful),
        "extra_after_end_releases": sum(x.extra_end for x in ends),
        "time_to_first_end_release_ms": distribution(successful),
        "mean_capped_ms": mean([x.cost for x in ends]),
        "end_hits_by_ms": {
            str(t): sum(d <= t for d in successful) for t in REPORT["thresholds_ms"]
        },
        "clean_by_1600": sum(x.clean for x in obs),
        "clean_ends_by_1600": sum(x.clean for x in ends),
    }


def difference(delta):
    if not delta:
        return {"n": 0}
    avg = fmean(delta)
    half = 1.96 * stdev(delta) / sqrt(len(delta)) if len(delta) > 1 else None
    return {
        "n": len(delta),
        "delta": avg,
        "ci95_rows": [avg - half, avg + half] if half is not None else None,
        "more": sum(a > 0 for a in delta),
        "less": sum(a < 0 for a in delta),
    }


def paired(left, right):
    pairs = list(zip(left, right, strict=True))
    require(
        all((a.holds, a.end) == (b.holds, b.end) for a, b in pairs),
        "Contrasts have different denominators",
    )
    return {
        "premature_pp": difference([100 * (a.before - b.before) for a, b in pairs]),
        "failed_hold_rows_pp": difference(
            [100 * ((a.false > 0) - (b.false > 0)) for a, b in pairs if a.holds]
        ),
        "capped_ms": difference([a.cost - b.cost for a, b in pairs if a.end]),
        "missed_end_pp": difference(
            [100 * ((a.delay is None) - (b.delay is None)) for a, b in pairs if a.end]
        ),
        "clean_by_1600_pp": difference([100 * (a.clean - b.clean) for a, b in pairs]),
    }


def auc(positives, negatives):
    if not positives or not negatives:
        return None
    sorted_neg = sorted(negatives)
    wins = fsum(
        (bisect_left(sorted_neg, p) + bisect_right(sorted_neg, p)) * 0.5
        for p in positives
    )
    return wins / (len(positives) * len(sorted_neg))
