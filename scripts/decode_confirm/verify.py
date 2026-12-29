from __future__ import annotations

from decode_confirm.design import ARMS, COLD, IDS, check_routes, geometry, ordering, require_fallback, verify_signatures
from decode_confirm.score import analyze, clock, cold_summary, row_evidence
from decode_kernels.analysis import valid
from decode_prefill.verify import one, rows, runtime
from decode_prefill_dispatch.verify import LINEAR, operator
from decode_prefill_validation.verify import components, dispatch


def checks(events, spec):
    valid([kind for kind, _ in events[:4]] == ["startup", "plain", "plain", "tests"], "plain_first")
    plain = rows(events, "plain")
    valid(len(plain) == 2, "plain_inventory")
    op = operator(plain[0], 3, 1024, 512, "Tensor")
    valid(operator(plain[1], 3, 1024, 512, "Parameter") == op, "parameter_dispatch")
    valid(op == spec["dispatch_operator"] == LINEAR, "unregistered_operator")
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
    valid(len(correct) == 56 and spec["parity_rows"] == list(range(111, 119)), "incomplete_matrix_grid")
    valid([k for k, _ in events][-2:] == ["parity_complete", "finished"], "check_order")
    return dict(passed=True, verified_tests=tests["tests"], shapes=len(correct),
                elements=sum(case["elements"] for case in correct), dispatch_operator=op)


def audit_row(record, spec):
    length, slots = record["shape"]
    steps = record["steps"]
    dispatch(record["dispatch"], spec, record["index"], steps)
    valid(record["dispatch"]["rows"] == length and record["projections"] == 150
          and set(record["arms"]) == set(ARMS), "audit_case")
    raw_bytes = 2 * length * sum(n * count for _, n, count in spec["micro"]["shapes"])
    expected = dict(ids_sha256=record["ids_sha256"], updates=(steps - 1) * 18, raw_bytes=raw_bytes,
                    positions_per_axis=steps, checkpoints=sorted({0, steps // 2, steps - 1}),
                    embedding_bytes=(length + steps - 1) * 1024 * 2, position_bytes=(length + steps - 1) * 4 * 8,
                    prefix_bytes=slots * 1024 * 4)
    baseline = record["arms"]["d15"]
    for arm in ARMS:
        sample = record["arms"][arm]
        valid(all(sample[k] == v for k, v in expected.items())
              and sample["projections"] == (150 if arm == "sme" else 0)
              and sample["prefix_sha256"] == baseline["prefix_sha256"]
              and sample["logit_cache_bytes"] == baseline["logit_cache_bytes"] > 0, "parity_inventory")


def audit(events, spec, manifest):
    audited = rows(events, "audit")
    check_routes(audited, manifest, spec["stopping"], spec["limit"])
    valid(rows(events, "activity") == [["audit", i] for i in IDS], "audit_coverage")
    valid(rows(events, "audit_arm") == [[i, a] for i in IDS for a in ("plain", "stock", *ARMS)],
          "audit_order")
    valid(rows(events, "stock_dispatch") == [dict(index=r["index"], dispatch=r["dispatch"]) for r in audited]
          and len({r["dispatch"]["head_operator"] for r in audited}) == 1, "changed_dispatch")
    reference = rows(events, "reference")
    for row, plain in zip(audited, reference, strict=True):
        audit_row(row, spec)
        valid(all(plain[k] == row[k] for k in ("index", "ids_sha256", "steps", "stop", "limited")),
              "stock_changed")
    kinds = [k for k, _ in events]
    valid(kinds.index("declined") > max(i for i, k in enumerate(kinds) if k == "audit"), "decline_before_audit")
    require_fallback(one(events, "declined"), audited[0])
    one(events, "reuse")
    fields = ("raw_bytes", "logit_cache_bytes", "prefix_bytes", "embedding_bytes", "position_bytes")
    compared = {k: sum(r["arms"]["sme"][k] for r in audited) for k in fields}
    references = [{k: r[k] for k in ("index", "ids_sha256", "steps", "stop", "limited", "shape")}
                  | {"head_operator": r["dispatch"]["head_operator"]} for r in audited]
    return dict(passed=True, manifest=manifest, references=references, compared_per_arm=compared,
                distinct=verify_signatures(manifest), checkpoints=sum(len(r["arms"]["sme"]["checkpoints"])
                                                                     for r in audited),
                coverage=sum(r["projections"] for r in audited), tokens=sum(r["steps"] for r in audited),
                limited=sum(r["limited"] for r in audited), fallback=one(events, "declined"))


def profile(record):
    components(record)
    parts = record["components"]
    ratios = {}
    for i, key in enumerate(("wall", "cpu", "thread")):
        elapsed = record["elapsed"][i]
        covered = sum(v[i] for v in parts.values())
        valid(elapsed > 0 and 0 < covered <= elapsed, "component_denominator")
        ratios[key] = {k: v[i] / elapsed for k, v in parts.items()} | {"unattributed": (elapsed - covered) / elapsed}
    return dict(index=record["index"], shares=ratios)


def warm(events, spec, evidence):
    refs = evidence["references"]
    lookup = {r["index"]: r for r in refs}
    valid(one(events, "warm")["tokens"] == min(4, refs[0]["steps"]), "warmup")
    valid(rows(events, "activity") == [["measure", *case] for mirror in (0, 1) for case in ordering(mirror)],
          "timed_schedule")
    kinds = [k for k, _ in events]
    valid(kinds.index("warm") < kinds.index("row") and
          kinds.index("profile") > max(i for i, k in enumerate(kinds) if k == "row"), "profile_before_timing")
    profiles = rows(events, "profile")
    valid([r["index"] for r in profiles] == [1, 49], "profile_order")
    for r in profiles:
        dispatch(r["dispatch"], spec, r["index"], 1)
        valid(r["dispatch"]["head_operator"] == lookup[r["index"]]["head_operator"], "profile_head")
    report = analyze(rows(events, "row"), refs, evidence["distinct"])
    return dict(passed=report["warm_passed"], profiles=[profile(r) for r in profiles], **report)


def process(events, spec, evidence, role):
    runtime(events, spec)
    valid(not rows(events, "failure") and not rows(events, "route_failure"), "failed_worker")
    if role == "checks":
        return checks(events, spec)
    inputs = one(events, "inputs")
    manifest = inputs["manifest"]
    valid(verify_signatures(manifest) == inputs["distinct"], "changed_inventory")
    valid(all(row["shape"] == spec["expected_shapes"][row["index"]]
              for group in ("prior", "current") for row in manifest[group]), "row_geometry")
    loaded = one(events, "loaded")
    valid(loaded["missing"] == loaded["mismatches"] == loaded["unexpected"] == 0
          and min(loaded["reads"]) > 0 and loaded["adapter_layers"] == 96, "weight_coverage")
    clock(one(events, "connection"))
    valid(one(events, "restored") == dict(parameters=True, inputs=True, stock=True, pread_removed=True,
                                         hooks=True, modes=True), "restoration")
    measured = geometry(spec, manifest)
    if role == "audit":
        return audit(events, measured, manifest)
    valid(manifest == evidence["manifest"], "unmatched_inputs")
    if role == "warm":
        return warm(events, measured, evidence)
    record = one(events, "cold")
    valid((record["index"], record["arm"]) == COLD[role], "unexpected_cold_arm")
    row_evidence(record, next(r for r in evidence["references"] if r["index"] == record["index"]))
    return record


def stage(events, spec, evidence):
    valid(list(events) == spec["roles"], "role_inventory")
    reports = [process(entries, spec, evidence, role) for role, entries in events.items()]
    if spec["phase"] == "cold":
        return dict(passed=True, descriptive=True, cold=cold_summary(reports, evidence["references"]))
    report, = reports
    return report
