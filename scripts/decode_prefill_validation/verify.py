from __future__ import annotations

from decode_kernels.analysis import valid
from decode_prefill import verify
from decode_prefill_dispatch.verify import LINEAR, MM


def dispatch(row, spec, index, steps):
    count = spec["audit"]["raw_projections"]
    shapes = sorted(spec["micro"]["shapes"])
    valid(row["rows"] == spec["validation_order"]["shapes"][index][0]
          and row["steps"] == row["heads"] == steps
          and row["dense_operator"] == spec["dispatch_operator"] == LINEAR
          and row["head_operator"] in (LINEAR, MM)
          and row["shapes"] == shapes and sum(c for _, _, c in shapes) == row["unique"] == row["prefill"] == count
          and row["cached"] == (steps - 1) * count, "dispatch_evidence")


def audit(events, spec):
    records = verify.audit(events, spec)
    expected = [[i, a] for i in range(8) for a in ("plain", "stock", "d15", "standalone", "sme")]
    valid(verify.rows(events, "audit_arm") == expected, "audit_order")
    valid(verify.rows(events, "stock_dispatch") ==
          [dict(index=r["index"], dispatch=r["dispatch"]) for r in records], "stock_dispatch")
    for record in records:
        dispatch(record["dispatch"], spec, record["index"], record["steps"])
    valid(len({e["dispatch"]["head_operator"] for e in records}) == 1, "mixed_head_dispatch")
    return records


def components(record):
    values, ops = record["components"], record["ops"]
    clocks = record["elapsed"]
    valid(values.keys() == ops.keys() and len(clocks) == 3, "profile_inventory")
    for group, sample in values.items():
        valid(len(sample) == 4 and all(type(t) is int and t >= 0 for t in sample)
              and sample[-1] == sum(ops[group].values()) > 0, "profile_count")
    valid(ops["dense_prefill"] == {LINEAR: record["dispatch"]["prefill"]}
          and ops["last_position_head"] == {record["dispatch"]["head_operator"]: 1}
          and "cached_dense" not in values, "profile_coverage")
    valid(all(sum(sample[i] for sample in values.values()) <= clocks[i] for i in range(3)),
          "overlapping_profile")


def warm(events, spec, audits):
    kinds = [k for k, _ in events]
    valid(kinds.index("profile") > max(i for i, k in enumerate(kinds) if k == "row"), "profile_before_timing")
    for record in verify.rows(events, "profile"):
        index = record["index"]
        dispatch(record["dispatch"], spec, index, 1)
        valid(record["dispatch"]["head_operator"] == audits[index]["dispatch"]["head_operator"],
              "changed_profile_operator")
        components(record)
    return verify.warm(events, audits)


def tests(events, spec):
    verify.runtime(events, spec)
    details = verify.one(events, "tests")
    valid([k for k, _ in events] == ["startup", "tests", "finished"] and details["names"] == spec["test_names"]
          and details["tests"] == len(set(details["names"])) == spec["unit_tests"]
          and details["errors"] == details["failures"] == details["skipped"] == 0, "test_coverage")
    return dict(verified_tests=details["tests"])
