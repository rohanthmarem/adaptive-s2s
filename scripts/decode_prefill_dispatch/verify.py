from __future__ import annotations

from decode_kernels.analysis import valid
from decode_prefill.stats import synthetic
from decode_prefill.verify import one, rows

LINEAR = "aten.linear.default"
MM = "aten.mm.default"
TRANSPOSE = "aten.t.default"
VIEWS = {"aten.view.default", "aten._unsafe_view.default", "aten.reshape.default", "aten._reshape_alias.default"}


def operator(record, m, k, n, kind):
    valid([record[key] for key in ("rows", "depth", "width", "weight")] == [m, k, n, kind], "trace_geometry")
    valid(record["inference"] and record["stock_exact"] and len(record["calls"]) == 1, "stock_dispatch")
    call = record["calls"][0]
    op = call["op"]
    ops = record["ops"]
    if op == LINEAR:
        valid(ops == [LINEAR], "unsupported_linear_trace")
        left = [[1, m, k], [m * k, k, 1]]
        right = [[n, k], [k, 1]]
    else:
        valid(op == MM and [name for name in ops if name not in VIEWS] == [TRANSPOSE, MM], "unsupported_mm_trace")
        left = [[m, k], [k, 1]]
        right = [[k, n], [1, k]]
    valid(call["left"] == left and call["right"] == right and call["fp16_cpu"]
          and call["input_alias"] and call["owner"] and call["no_bias"], "stock_operand_contract")
    return op


def checks(events, spec):
    valid([kind for kind, _ in events[:4]] == ["startup", "plain", "plain", "tests"], "plain_first")
    plain = rows(events, "plain")
    valid(len(plain) == 2, "plain_inventory")
    op = operator(plain[0], 3, 1024, 512, "Tensor")
    valid(operator(plain[1], 3, 1024, 512, "Parameter") == op, "parameter_dispatch")
    tests = one(events, "tests")
    valid(tests["names"] == spec["test_names"] and tests["tests"] == len(set(tests["names"])) == spec["unit_tests"]
          and tests["errors"] == tests["failures"] == tests["skipped"] == 0, "test_coverage")
    valid(one(events, "backend")["cpu"], "aten_cpu")
    expected = [pair[:2] for pair in spec["micro"]["shapes"]]
    for name in ("dispatch", "contract"):
        valid([[e["depth"], e["width"]] for e in rows(events, name)] == expected, "shape_" + name)
    for e, (k, n) in zip(rows(events, "dispatch"), expected, strict=True):
        valid(operator(e, 111, k, n, "Tensor") == op, "changed_dispatch")
    for row in rows(events, "contract"):
        valid(row["lanes"] == 32 and row["horizontal"] == "01_23" and len(row["rejected_bits"]) == 3
              and row["counterexample_bits"] not in row["rejected_bits"], "counterexamples")
    correct = [dict(shape=[m, k, n], elements=m * n) for k, n in expected for m in spec["parity_rows"]]
    valid(rows(events, "exact") == correct and one(events, "parity_complete") == {"all": True},
          "missing_exact_shape")
    kinds = [k for k, _ in events]
    valid(max(i for i, k in enumerate(kinds) if k in {"exact", "contract", "dispatch"}) < kinds.index("parity_complete")
          < kinds.index("setup") < kinds.index("sample"), "timing_before_parity")
    setup = rows(events, "setup")
    valid([e["mirror"] for e in setup] == [0, 1], "setup")
    return synthetic(rows(events, "sample"), spec, [e["ns"] for e in setup]) | {"dispatch_operator": op}
