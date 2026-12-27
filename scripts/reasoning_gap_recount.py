from bisect import bisect_right
from collections import Counter, defaultdict
from zipfile import ZipFile

import numpy as np
from reasoning_gap_audit import (
    endpoints,
    independent_gaps,
    independent_path,
    independent_words,
    recount,
)
from reasoning_gap_data import (
    EXPERIMENT,
    SPLITS,
    annotation_archive,
    checked,
    digest,
    require,
    script_hashes,
    sessions,
    write_json,
)
from reasoning_gap_diagnostics import RATES, TRANSFER, indices
from reasoning_gap_features import read_vad
from reasoning_gap_match import COSTS
from reasoning_gap_model import ARMS
from reasoning_gap_secondary import SCORES, frozen_rows, read_outputs
from reasoning_gap_study import committed


def handover_opportunities(gaps, windows):
    starts = sorted(gaps)
    events = Counter()
    supported, possible = set(), set()
    for stop, limit in windows:
        for wait in (7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 63, 94):
            if stop + wait > limit:
                break
            t = (stop + wait) * 32000
            pos = bisect_right(starts, t) - 1
            if pos < 0:
                continue
            offset = starts[pos]
            end, _, _, handover, _ = gaps[offset]
            if t >= end or not handover:
                continue
            if wait == 7:
                events[offset] += 1
            if abs(offset - stop * 32000) <= 320000:
                possible.add(offset)
                if wait == 7:
                    supported.add(offset)
    total = sum(g[3] for g in gaps.values())
    return Counter(
        gaps=total,
        trigger=len(events),
        no_trigger=total - len(events),
        reachable=len(possible),
        not_reachable=total - len(possible),
        supported=len(supported),
        multiple_triggers=sum(n > 1 for n in events.values()),
    )


def diagnostic_counts(gaps, last, windows, waits, frames):
    totals = Counter()
    starts = sorted(gaps)
    for (origin, limit), delay in zip(windows, waits, strict=True):
        tick = origin + int(delay)
        if tick > limit:
            continue
        if limit - tick < 10:
            totals["renewal" if limit < frames else "renewal_censored"] += 1
        when = tick * 32000
        pos = bisect_right(starts, when) - 1
        if pos < 0:
            continue
        previous = starts[pos]
        end, _, _, clear, _ = gaps[previous]
        if not clear:
            continue
        if end - 160000 <= when < end:
            totals["handover_near"] += 1
        if (
            end <= when < min(end + 160000, last)
            and abs(origin * 32000 - previous) <= 320000
        ):
            totals["incoming"] += 1
    return totals


def alternative():
    evidence = committed(SCORES)
    report = evidence["test"]
    diagnostics = evidence["diagnostics"]
    rows, primary, _ = frozen_rows()
    columns = indices(primary)
    checksums = read_vad(sessions(*SPLITS))
    coverage = Counter()
    groups = defaultdict(lambda: defaultdict(Counter))
    duration, shifts, long_gaps = Counter(), Counter(), Counter()
    packed = defaultdict(Counter)
    with ZipFile(annotation_archive()) as source:
        for row, key in rows:
            values = row.file("vad", ".npy")
            checked(values, checksums[row.meeting])
            path = independent_path(np.load(values, allow_pickle=False).tolist())
            gaps, first, last = independent_gaps(independent_words(source, row))
            counts = handover_opportunities(gaps, path)
            coverage.update(counts)
            shifts[row.team] += counts["gaps"]
            long_gaps[row.team] += sum(
                end[0] - start >= 1600000 for start, end in gaps.items()
            )
            duration[row.team] += row.length
            base, extra = read_outputs(row, key)
            for arm in ARMS:
                for j, waits in enumerate(extra[arm].T):
                    totals = groups[row.team][arm, j]
                    totals.update(recount(gaps, first, last, endpoints(path, waits)))
                    totals.update(diagnostic_counts(gaps, last, path, waits, row.count))
            for arm in TRANSFER:
                for i, cost in enumerate(COSTS):
                    for label, waits in (
                        (arm, base[arm][:, columns[i]]),
                        ("packed_" + arm, extra["packed_" + arm][:, i]),
                    ):
                        packed[label, cost].update(
                            recount(gaps, first, last, endpoints(path, waits))
                        )
    require(
        dict(coverage) == report["coverage"]["handover"],
        "Independent opportunity mismatch",
    )
    curves = 0
    for arm in ARMS:
        for j, exact in enumerate(diagnostics["secondary"]["team_mean"][arm]):
            per_team = []
            pooled = Counter()
            for team, record in zip(sorted(groups), report["teams"], strict=True):
                counts = groups[team][arm, j]
                factor = 3_600_000_000 / duration[team]
                observed = [
                    factor * counts["harm"],
                    1600 - counts["gain_us"] / shifts[team] / 1000,
                    1600 - counts["idle_gain_us"] / long_gaps[team] / 1000,
                    *(factor * counts[name] for name in RATES),
                ]
                require(
                    max(
                        abs(a - b)
                        for a, b in zip(
                            observed[:2], record["curves"][arm][j], strict=True
                        )
                    )
                    < 1e-7,
                    "Secondary team mismatch",
                )
                pooled.update(counts)
                per_team.append(observed)
                curves += 1
            np.testing.assert_allclose(np.mean(per_team, 0), exact, atol=1e-7, rtol=0)
            require(
                [pooled[k] for k in RATES]
                == diagnostics["secondary"]["pooled_counts"][arm][j],
                "Diagnostic count mismatch",
            )
    for (name, cost), hits in packed.items():
        expected = diagnostics["quantization"][name][cost]["counts"]
        for k in (
            "sent",
            "harm",
            "gain_us",
            "idle_gain_us",
            "hold",
            "hold_same_act",
            "backchannel",
            "unsupported",
            "handover_hits",
        ):
            require(
                hits[k] == expected.get(k, 0),
                f"Quantized path mismatch for {name} {cost} {k}",
            )
    summary = {
        "scripts": script_hashes("audit", "recount"),
        "results": digest(SCORES),
        "handover": dict(coverage),
        "secondary_team_points": curves,
        "verified_macro_columns": diagnostics["secondary"]["units"],
        "verified_pooled_columns": RATES,
        "quantization_points": len(packed),
    }
    write_json(EXPERIMENT / "gap_secondary_audit.json", summary)
    print(summary, flush=True)
