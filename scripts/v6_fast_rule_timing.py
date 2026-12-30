import math
import platform
import time

import numpy as np
import torch

from scripts import v6_grounded_inputs as parser
from scripts.v6_fast_rule import BATCH, SEED, FastRule


ROWS = 1152
WIDTH = 192
WARMUP = (0, 1, 63, 64, 575, 576, 1150, 1151)


class _Failure(Exception):
    pass


def _pack(prompts, tokenizer):
    def encode(text):
        tokens = tokenizer.encode(text, add_special_tokens=False)
        if tokenizer.decode(tokens.ids, skip_special_tokens=False) != text:
            raise _Failure("tokenizer_round_trip")
        return tokens

    return parser.pack(prompts, encode, WIDTH)


def _match(observed, expected):
    if set(observed) != set(expected) or any(
        observed[k].dtype != expected[k].dtype or not np.array_equal(observed[k], expected[k])
        for k in expected
    ):
        raise _Failure("parser_mismatch")


def _guards(policy, row, checks):
    unknown = int((policy._lookup[:-1] == -2).argmax())
    for name in ("unknown", "padding", "span", "cue", "extra"):
        bad = {k: v.copy() for k, v in row.items()}
        if name == "unknown":
            bad["ids"][0, bad["prior"][0].argmax()] = unknown
        elif name == "padding":
            bad["ids"][0, 0] = -1
        elif name == "span":
            bad["prior"][:] = False
        elif name == "cue":
            bad["cue"][0] = 3
        else:
            bad["extra"] = np.zeros(1, bool)
        checks[name] = {}
        for key, call in (("A", policy.eager), ("B", policy)):
            try:
                call(bad)
            except ValueError:
                checks[name][key] = True
            else:
                checks[name][key] = False
                raise _Failure("invalid_input_accepted")


def _call(policy, tokenizer, prompt, expected, arm, record):
    marks = {}
    start = time.perf_counter_ns()
    row = _pack((prompt,), tokenizer)
    packed = time.perf_counter_ns()
    result = policy._run(row, arm == "A", marks)
    logit = result.item()
    ask = logit > 0
    end = time.perf_counter_ns()
    record[arm + "_ns"] = end - start
    record[arm + "_tokenize_ns"] = packed - start
    record[arm + "_post_tokenize_ns"] = end - packed
    record[arm + "_validate_remap_ns"] = marks["mapped"] - packed
    record["A_inputs_ns" if arm == "A" else "B_gather_ns"] = marks["ready"] - marks["mapped"]
    record[arm + "_reader_ns"] = end - marks["ready"]
    if not start < packed <= marks["mapped"] <= marks["ready"] < end:
        raise _Failure("invalid_clock")
    if result.dtype != torch.float32 or result.shape != (1,) or not math.isfinite(logit):
        raise _Failure("invalid_margin")
    record[arm + "_logit"] = logit
    record[arm + "_ask"] = ask
    _match(row, expected)


def _pair(policy, table, prompts, tokenizer, i, records, cursor):
    row = {k: v[i:i + 1] for k, v in table.items()}
    record = {
        "index": i,
        "order": "AB" if i % 2 == 0 else "BA",
        "prompt_tokens": int((row["ids"] >= 0).sum()),
        "turn_width": int(max(row["prior"].sum(), row["current"].sum())),
    }
    records.append(record)
    for name in record["order"]:
        cursor.update(index=i, arm=name)
        _call(policy, tokenizer, prompts[i], row, name, record)
    cursor.update(arm="AB")
    record["abs_logit_delta"] = abs(record["A_logit"] - record["B_logit"])
    record["action_match"] = record["A_ask"] == record["B_ask"]
    if not record["action_match"]:
        raise _Failure("action_changed")
    if record["abs_logit_delta"] != 0:
        raise _Failure("margin_changed")


def _stats(values):
    if not values:
        return None
    p50, p95, p99 = np.quantile(values, (0.5, 0.95, 0.99), method="linear").tolist()
    return {"p50": p50, "p95": p95, "p99": p99, "max": max(values), "sum": math.fsum(values)}


def _summary(records):
    pairs = [row for row in records if "action_match" in row]
    summary = {
        "completed_pairs": len(pairs),
        "timed_calls": sum(k + "_ns" in row for row in records for k in "AB"),
        "action_mismatches": sum(not r["action_match"] for r in pairs),
        "exact_logits": sum(r["abs_logit_delta"] == 0 for r in pairs),
        "max_abs_logit_delta": max((r["abs_logit_delta"] for r in pairs), default=None),
    }
    if not pairs:
        return summary
    for key in pairs[0]:
        if key.endswith("_ns"):
            summary[key[:-3] + "_ms"] = _stats([r[key] / 1e6 for r in pairs])
    for label, suffix in (("wall", "_ns"), ("post_tokenize", "_post_tokenize_ns")):
        a, b = "A" + suffix, "B" + suffix
        ratios = [r[a] / r[b] for r in pairs]
        deltas = [(r[b] - r[a]) / 1e6 for r in pairs]
        by_order = {}
        for order in ("AB", "BA"):
            subset = [r for r in pairs if r["order"] == order]
            by_order[order] = {
                "pairs": len(subset),
                "median_A_over_B": float(np.median([r[a] / r[b] for r in subset])) if subset else None,
                "A_ms": _stats([r[a] / 1e6 for r in subset]),
                "B_ms": _stats([r[b] / 1e6 for r in subset]),
            }
        summary[label] = {
            "median_A_over_B": float(np.median(ratios)),
            "by_order": by_order,
            "paired_B_minus_A_ms": _stats(deltas),
            "slower": sum(d > 0 for d in deltas),
            "worst_regression_ms": max(0.0, max(deltas)),
        }
    return summary


def _failure(receipt, cursor, exc):
    failure = dict(cursor)
    if isinstance(exc, _Failure):
        failure.update(code=str(exc), status="parity_failed")
    else:
        failure.update(code=type(exc).__name__, status="error")
    if receipt["first_failure"] is None:
        receipt["first_failure"] = failure
    receipt["failures"].append(failure)


def measure(policy, table, prompts, tokenizer, *, retrieval_ns, tokenizer_load_ns):
    receipt = {
        "study": "D33", "reader_seed": SEED, "rows": [], "warmup": [], "guards": {},
        "identity": {}, "first_failure": None, "failures": [], "startup": {}, "timing": {},
        "environment": {
            "host": platform.system(), "machine": platform.machine(), "torch": str(torch.__version__),
            "numpy": str(np.__version__), "threads": torch.get_num_threads(),
            "interop_threads": torch.get_num_interop_threads(),
            "embedding": "float16", "activation": "float32", "sequence_width": WIDTH,
            "batch_limit": BATCH, "timed_batch": 1,
        },
    }
    cursor = {"stage": "preflight"}
    bound = False
    try:
        start = time.perf_counter_ns()
        if (
            type(policy) is not FastRule or policy.device.type != "cpu"
            or torch.get_num_threads() != 1
            or any(type(ns) is not int or ns <= 0 for ns in (retrieval_ns, tokenizer_load_ns))
            or len(prompts) != ROWS
            or not policy.covers_exactly(table)
            or table["ids"].shape != (ROWS, WIDTH)
        ):
            raise ValueError("Expected one CPU thread and the registered P44 population")
        receipt["identity"]["before"] = policy.verify()
        bound = True
        receipt["storage_bytes"] = policy.storage_bytes
        setup = receipt["startup"]
        setup.update(
            retrieval_ns=retrieval_ns, tokenizer_load_ns=tokenizer_load_ns,
            bind_ns=policy.bind_ns, preflight_ns=time.perf_counter_ns() - start,
        )
        cursor.update(stage="parser")
        start = time.perf_counter_ns()
        first = _pack((prompts[0],), tokenizer)
        setup["first_tokenize_ns"] = time.perf_counter_ns() - start
        _match(first, {k: v[:1] for k, v in table.items()})
        start = time.perf_counter_ns()
        _match(_pack(prompts, tokenizer), table)
        setup["full_parser_check_ns"] = time.perf_counter_ns() - start
        receipt["parser_rows"] = ROWS
        cursor.update(stage="guards")
        start = time.perf_counter_ns()
        _guards(policy, first, receipt["guards"])
        setup["guard_ns"] = time.perf_counter_ns() - start
        cursor.update(stage="warmup")
        for i in WARMUP:
            _pair(policy, table, prompts, tokenizer, i, receipt["warmup"], cursor)
        setup["first_call_ns"] = {k: receipt["warmup"][0][k + "_ns"] for k in "AB"}
        cursor.update(stage="timing")
        wall = time.perf_counter_ns()
        cpu = time.process_time_ns()
        try:
            for i in range(ROWS):
                _pair(policy, table, prompts, tokenizer, i, receipt["rows"], cursor)
        finally:
            receipt["timing"] = {
                "process_cpu_ns": time.process_time_ns() - cpu,
                "loop_wall_ns": time.perf_counter_ns() - wall,
            }
    except Exception as exc:
        _failure(receipt, cursor, exc)
    if bound:
        try:
            start = time.perf_counter_ns()
            receipt["identity"]["after"] = policy.verify()
            receipt["timing"]["exit_verify_ns"] = time.perf_counter_ns() - start
            if receipt["identity"]["before"] != receipt["identity"]["after"]:
                raise _Failure("binding_changed")
        except Exception as exc:
            _failure(receipt, {"stage": "identity_after"}, exc)
    summary = receipt["summary"] = _summary(receipt["rows"])
    failure = receipt["first_failure"]
    receipt["status"] = failure["status"] if failure else "passed"
    receipt["parity_pass"] = failure is None and summary["completed_pairs"] == ROWS
    receipt["speedup"] = (
        receipt["parity_pass"]
        and summary["wall"]["median_A_over_B"] > 1
        and summary["B_ms"]["p95"] <= summary["A_ms"]["p95"]
        and summary["B_ms"]["sum"] < summary["A_ms"]["sum"]
    )
    return receipt
