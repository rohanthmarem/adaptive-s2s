from __future__ import annotations

import statistics
from math import ceil

from decode_kernels.analysis import valid

ARMS = ("stock", "dot")
CLOCKS = ("wall", "cpu", "thread")
PROMPTS = 8


def order(mirror):
    valid(mirror in (0, 1), "invalid_pass")
    indices = range(PROMPTS)
    for i in reversed(indices) if mirror else indices:
        yield i, ARMS[::-1] if (i + i // 2 + mirror) % 2 else ARMS


def check_ids(ids, stops, limit):
    valid(0 < len(ids) <= limit and all(type(i) is int and i >= 0 for i in ids),
          "invalid_token_count_or_value")
    valid(not set(stops).intersection(ids[:-1]) and (ids[-1] in stops or len(ids) == limit),
          "greedy_stop_or_limit")


def split_times(markers, count):
    valid(count > 0 and len(markers) == count + 1, "embedding_count")

    def elapsed(a, b):
        result = [y - x for x, y in zip(a, b, strict=True)]
        valid(len(result) == 3 and all(type(t) is int and t >= 0 for t in result), "invalid_clock")
        return result

    steps = [elapsed(a, b) for a, b in zip(markers[:-1], markers[1:], strict=True)]
    return {"full": elapsed(markers[0], markers[-1]), "first": steps[0], "later": steps[1:]}


def passes(sweeps):
    if len(sweeps) != 2:
        return False
    for sweep in sweeps:
        a, b = sweep["stock"], sweep["dot"]
        if 4 * b["full"]["cpu"]["total"] > 3 * a["full"]["cpu"]["total"]:
            return False
        if 5 * b["full"]["wall"]["p95"] > 4 * a["full"]["wall"]["p95"]:
            return False
        for key in ("p50", "p95"):
            if 20 * b["first"]["wall"][key] > 21 * a["first"]["wall"][key]:
                return False
    return True


def stats(rows):
    def summarize(values):
        xs = sorted(values)
        valid(xs and xs[0] >= 0, "empty_or_negative")
        return dict(n=len(xs), total=sum(xs), mean=statistics.mean(xs), p50=statistics.median(xs),
                    p95=xs[ceil(len(xs) * 0.95) - 1], max=xs[-1])

    return {name: summarize(row[i] for row in rows) for i, name in enumerate(CLOCKS)}


def aggregate(rows):
    total = stats([row["full"] for row in rows])
    if len(rows) == PROMPTS:
        valid(total["cpu"]["total"] <= total["thread"]["total"] * 1.02 + 1_000_000, "parallel_cpu")
    tails = [step for row in rows for step in row["later"]]
    return {
        "full": total, "first": stats([row["first"] for row in rows]),
        "later": stats(tails) if tails else None,
        "after_first": stats([[f - t for f, t in zip(row["full"], row["first"], strict=True)] for row in rows]),
    }


def analyze(rows, lengths):
    valid(len(lengths) == PROMPTS and all(1 <= n <= 40 for n in lengths), "prompt_coverage")
    expected = [(m, i, a) for m in (0, 1) for i, arms in order(m) for a in arms]
    valid([(r["mirror"], r["index"], r["arm"]) for r in rows] == expected, "timing_order")
    for row in rows:
        parts = [row["first"], *row["later"]]
        valid(len(parts) == lengths[row["index"]], "token_clocks")
        for clocks in [row["full"], *parts]:
            valid(len(clocks) == 3 and all(type(v) is int and v >= 0 for v in clocks), "invalid_clock")
        valid(row["full"] == [sum(group) for group in zip(*parts, strict=True)], "clock_split")

    def collect(mirror, adapter=None):
        return {arm: aggregate([r for r in rows if r["mirror"] == mirror and r["arm"] == arm
                                and (adapter is None or r["index"] % 2 == adapter)]) for arm in ARMS}

    sweeps = [collect(m) for m in (0, 1)]
    return {
        "sweeps": sweeps,
        "bare": [collect(m, 0) for m in (0, 1)],
        "ordered": [collect(m, 1) for m in (0, 1)],
        "eligible": passes(sweeps),
    }
