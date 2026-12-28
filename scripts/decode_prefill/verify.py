from __future__ import annotations

from decode_kernels.analysis import valid
from decode_prefill.stats import paired, synthetic


def rows(events, kind):
    return [e for k, e in events if k == kind]


def one(events, kind):
    matches = rows(events, kind)
    valid(len(matches) == 1, "expected_one_" + kind)
    return matches[0]


def runtime(events, spec):
    valid(events[0][0] == "startup" and events[-1][0] == "finished"
          and one(events, "startup")["packages"] == spec["packages"], "incomplete_execution")
    for stage in ("startup", "finished"):
        info = one(events, stage)
        valid(info["threads"] == info["interop"] == 1, "thread_count")
    if spec["phase"] == "pilot":
        inputs = one(events, "inputs")
        valid(all(inputs[k] == v for k, v in spec["validation_order"].items()), "wrong_cohort")
        loaded = one(events, "loaded")
        valid(loaded["missing"] == loaded["mismatches"] == loaded["unexpected"] == 0
              and min(loaded["reads"]) > 0 and loaded["adapter_layers"] == 96, "weight_coverage")
        valid(one(events, "restored") == dict(parameters=True, inputs=True, stock=True, pread_removed=True,
                                             hooks=True, modes=True), "restoration")


def checks(events, spec):
    tests = one(events, "tests")
    valid(tests["tests"] == len(set(tests["names"])) == spec["unit_tests"] and
          tests["errors"] == tests["failures"] == tests["skipped"] == 0, "test_coverage")
    valid(one(events, "backend")["cpu"], "aten_cpu")
    expected = [pair[:2] for pair in spec["micro"]["shapes"]]
    for name in ("dispatch", "contract"):
        valid([[e["depth"], e["width"]] for e in rows(events, name)] == expected, "shape_" + name)
    valid(all(e["ops"].count("aten.mm.default") == 1 and len(e["mm"]) == 1
              for e in rows(events, "dispatch")), "stock_dispatch")
    for row in rows(events, "contract"):
        valid(row["lanes"] == 32 and row["horizontal"] == "01_23" and len(row["rejected_bits"]) == 3
              and row["counterexample_bits"] not in row["rejected_bits"], "counterexamples")
    correct = [dict(shape=[m, k, n], elements=m * n) for k, n in expected for m in spec["parity_rows"]]
    valid(rows(events, "exact") == correct and one(events, "parity_complete") == {"all": True},
          "missing_exact_shape")
    kinds = [k for k, e in events]
    valid(max(i for i, k in enumerate(kinds) if k == "exact") < kinds.index("parity_complete")
          < kinds.index("setup") < kinds.index("sample"), "timing_before_parity")
    setup = rows(events, "setup")
    valid([e["mirror"] for e in setup] == [0, 1], "setup")
    return synthetic(rows(events, "sample"), spec, [e["ns"] for e in setup])


def audit(events, spec):
    one(events, "reuse")
    records = rows(events, "audit")
    valid(len(records) == 8, "incomplete_parity")
    for e, ref in zip(records, spec["reference"], strict=True):
        valid(all(e[k] == ref[k] for k in ("index", "ids_sha256", "limited", "steps"))
              and e["projections"] == 150 and set(e["arms"]) == {"d15", "standalone", "sme"}, "audit_case")
        length = spec["validation_order"]["shapes"][e["index"]][0]
        raw_bytes = 2 * length * sum(n * count for _, n, count in spec["micro"]["shapes"])
        for arm, data in e["arms"].items():
            valid(all(ref[k] == data[k] for k in (
                "ids_sha256", "prefix_sha256", "checkpoints", "embedding_bytes", "position_bytes",
                "prefix_bytes", "logit_cache_bytes", "positions_per_axis",
            )) and data["raw_bytes"] == raw_bytes
                and data["updates"] == (0 if arm == "standalone" else ref["audited_updates"])
                and data["projections"] == (0 if arm == "d15" else 150), "audit_geometry")
    return records


def cold(events, spec, role):
    e = one(events, "cold")
    i, arm = spec["cold"][role]
    reference = spec["reference"][i]
    valid((i, arm) == (e["index"], e["arm"]) and e["ids_sha256"] == reference["ids_sha256"]
          and e["updates"] == reference["audited_updates"] and e["projections"] == (150 if arm == "sme" else 0)
          and len(e["later"]) + 1 == reference["steps"]
          and e["launch_to_first_ns"] >= e["first"][0]
          and e["launch_to_end_ns"] - e["launch_to_first_ns"] == e["full"][0] - e["first"][0],
          "cold_controls")
    return e


def warm(events, audits):
    valid(one(events, "warm")["tokens"] == 4 and [e["index"] for e in rows(events, "profile")] == [0, 7],
          "warm_and_profile")
    return paired(rows(events, "row"), audits)
