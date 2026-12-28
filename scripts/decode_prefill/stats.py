from __future__ import annotations

from statistics import median

from decode_kernels.analysis import valid
from decode_qwen_pair_stats import analyze, order


def synthetic(rows, spec, setup):
    shapes = spec["micro"]["shapes"]
    lengths = spec["micro"]["rows"]
    repeats = spec["micro"]["repeats"]
    passes = []
    for mirror in (0, 1):
        for length in lengths:
            total = {"stock": [0, 0, 0], "sme": setup[mirror].copy()}
            for i, (depth, width, count) in enumerate(shapes):
                subset = [row for row in rows if row["key"] == [mirror, length, depth, width]]
                valid(len(subset) == repeats and {r["repeat"] for r in subset} == set(range(repeats)),
                      "micro_inventory")
                for row in subset:
                    first = (i + mirror + row["repeat"]) % 2 == 0
                    valid(row["order"] == (["stock", "sme"] if first else ["sme", "stock"]), "micro_order")
                for arm in total:
                    for clock in range(3):
                        samples = [r[arm][clock] for r in subset]
                        valid(all(type(t) is int and t > 0 for t in samples), "invalid_micro_clock")
                        total[arm][clock] += count * median(samples)
            valid(all(clocks[1] <= clocks[2] * 1.02 + 1_000_000 for clocks in total.values()), "parallel_micro")
            passes.append(dict(mirror=mirror, length=length, weighted_ns=total,
                               passed=all(10 * total["sme"][c] <= 7 * total["stock"][c] for c in (0, 1))))
    valid(len(rows) == 2 * len(lengths) * len(shapes) * repeats, "extra_micro_case")
    return dict(micro=passes, eligible=all(p["passed"] for p in passes))


def qualifies(sweep):
    d15, sme = sweep["d15"], sweep["sme"]
    return (
        all(5 * sme["first"]["wall"][p] <= 4 * d15["first"]["wall"][p] for p in ("p50", "p95"))
        and 10 * sme["full"]["cpu"]["total"] <= 9 * d15["full"]["cpu"]["total"]
        and 20 * sme["full"]["wall"]["p95"] <= 21 * d15["full"]["wall"]["p95"]
        and 20 * sme["later"]["wall"]["p50"] <= 21 * d15["later"]["wall"]["p50"]
    )


def paired(rows, audits):
    names = {"d15": "stock", "sme": "dot"}
    valid(len(audits) == 8 and [r["index"] for r in audits] == list(range(8)), "audit_inventory")
    for r in rows:
        audit = audits[r["index"]]
        valid(r["ids_sha256"] == audit["ids_sha256"] and r["updates"] == 18 * (audit["steps"] - 1)
              and r["projections"] == (150 if r["arm"] == "sme" else 0), "greedy_or_dispatch")
    converted = [r | {"arm": names[r["arm"]]} for r in rows]
    totals = analyze(converted, [a["steps"] for a in audits])["sweeps"]
    sweeps = [{k: s[v] for k, v in names.items()} for s in totals]
    return dict(sweeps=sweeps, eligible=all(qualifies(s) for s in sweeps))


def schedule(mirror):
    for index, arms in order(mirror):
        yield index, ["d15" if arm == "stock" else "sme" for arm in arms]
