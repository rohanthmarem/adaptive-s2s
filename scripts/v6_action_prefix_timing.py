import math
import time
from itertools import chain

import numpy as np
import torch

try:
    from inkling_duplex.action_prefix import ActionPrefix, ActionReference, extract
except ModuleNotFoundError as missing:
    if missing.name not in ("inkling_duplex", "inkling_duplex.action_prefix"):
        raise
    from action_prefix import ActionPrefix, ActionReference, extract


BASE = "e65b8cf77b76236bbe3b9e3c3e7c8826e849798ea4c46fff9d82e3a5d3cfdf6d"
ACTION = (10533, 27083)
AUDIT = (0, 1, 127, 128, 255, 256, 510, 511)
ROWS = 512
ATOL = 0.001


class _Failure(Exception):
    def __init__(self, code, status="error"):
        super().__init__(code)
        self.code = code
        self.status = status


def _parity(matches, code):
    if not matches:
        raise _Failure(code, "parity_failed")


def _environment(lm):
    if not torch.cuda.is_available():
        raise _Failure("cuda_unavailable")
    import transformers

    device = torch.cuda.current_device()
    name = torch.cuda.get_device_name(device)
    if (
        "T4" not in name
        or lm.get_input_embeddings().weight.device != torch.device("cuda", device)
        or transformers.__version__ != "5.27.1"
        or torch.is_autocast_enabled()
    ):
        raise _Failure("unsupported_runtime")
    return {
        "torch": str(torch.__version__),
        "transformers": str(transformers.__version__),
        "cuda": torch.version.cuda,
        "device": name,
        "cpu_threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "tf32": {
            "matmul": torch.backends.cuda.matmul.allow_tf32,
            "cudnn": torch.backends.cudnn.allow_tf32,
        },
        "sdpa_backends": {
            key: getattr(torch.backends.cuda, key + "_sdp_enabled")()
            for key in ("math", "flash", "mem_efficient", "cudnn")
            if hasattr(torch.backends.cuda, key + "_sdp_enabled")
        },
    }


def _memory():
    return {
        "allocated_bytes": torch.cuda.memory_allocated(),
        "reserved_bytes": torch.cuda.memory_reserved(),
        "process_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "process_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }


def _model_hash(lm):
    if __package__:
        from .v6_reply_reduction import model_hash
    else:
        from v6_reply_reduction import model_hash

    return model_hash(lm)


def _snapshot(lm, reader):
    params = tuple(chain(lm.parameters(), reader.parameters()))
    modules = tuple(chain(lm.modules(), reader.modules()))
    return {
        "parameter_ids": tuple(id(p) for p in params),
        "parameter_versions": tuple(p._version for p in params),
        "requires_grad_false": all(not p.requires_grad for p in params),
        "grad_none": all(p.grad is None for p in params),
        "eval": all(not m.training for m in modules),
        "hooks": tuple(
            (id(m), tuple((k, id(h)) for k, h in hooks.items()))
            for m in modules for hooks in (m._forward_pre_hooks, m._forward_hooks)
        ),
        "reader": reader.export(),
        "model": _model_hash(lm),
    }


def _verify_identity(receipt, before, after):
    original, current = before["reader"], after["reader"]
    checks = {
        "model_hash": before["model"] == after["model"] == BASE,
        "reader_export_exact": original.keys() == current.keys() and all(
            original[k].dtype == current[k].dtype and torch.equal(original[k], current[k])
            for k in original
        ),
        **{k: before[k] == after[k] for k in ("parameter_ids", "parameter_versions", "hooks")},
        **{k: before[k] and after[k] for k in ("requires_grad_false", "grad_none", "eval")},
    }
    receipt["identity"] = checks
    _parity(all(checks.values()), "identity_changed")


def _validate(lm, reader, table, action):
    if (
        not isinstance(action, (tuple, list))
        or any(type(token) is not int for token in action)
        or tuple(action) != ACTION
        or reader.pooling != "attention"
        or sum(p.numel() for p in reader.parameters()) != 20495
        or any(p.dtype != torch.float32 for p in reader.parameters())
    ):
        raise _Failure("wrong_policy_or_action_tokens")
    if not isinstance(table, dict) or set(table) != {"ids", "prior", "current", "cue"}:
        raise _Failure("expected_blind_table")
    lengths = extract.validate(table, lm.get_input_embeddings().weight.shape[0])
    if table["ids"].shape != (ROWS, 192):
        raise _Failure("wrong_population")
    return lengths, 192 - table["current"][:, ::-1].argmax(1)


def _bind(lm, reader, action, setup, cursor):
    arms = {}
    for name in "AB":
        cursor.update(stage="bind", arm=name)
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        arms[name] = (
            ActionReference(lm, reader, action) if name == "A"
            else ActionPrefix(lm, reader, trim_suffix=False)
        )
        torch.cuda.synchronize()
        setup["bind_ms"][name] = (time.perf_counter_ns() - start) / 1e6
        setup["memory"]["bind_" + name] = _memory()
    return arms


def _call(arm, row, name, record):
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    result = arm(row)
    value = result.item()
    ask = value > 0
    torch.cuda.synchronize()
    elapsed = time.perf_counter_ns() - start
    record[name + "_ns"] = elapsed
    if elapsed <= 0:
        raise _Failure("invalid_clock")
    if result.shape != (1,) or result.dtype != torch.float32:
        raise _Failure("invalid_logit_tensor")
    record[name + "_logit"] = value if math.isfinite(value) else None
    record[name + "_ask"] = ask if math.isfinite(value) else None
    _parity(math.isfinite(value), "nonfinite_logit")


def _pair(arms, table, lengths, ends, i, records, cursor, *, audit):
    row = {key: array[i:i + 1] for key, array in table.items()}
    order = "AB" if audit or i % 2 == 0 else "BA"
    record = {
        "index": i, "order": order, "full_length": int(lengths[i]), "exclusive_end": int(ends[i])
    }
    records.append(record)
    for name in order:
        cursor.update(stage="warmup" if audit else "timing", index=i, arm=name)
        _call(arms[name], row, name, record)
    cursor.update(arm="AB")
    record["abs_logit_delta"] = abs(record["A_logit"] - record["B_logit"])
    record["action_match"] = record["A_ask"] == record["B_ask"]
    _parity(record["action_match"], "action_changed")
    _parity(record["abs_logit_delta"] <= ATOL, "logit_drift")
    return row, record


def _audit(arms, lm, reader, action, row, record, cursor):
    cursor.update(stage="oracle", arm="P43")
    expected, _ = extract.collect(lm, row, action)
    _parity(bool(expected["hidden"].isfinite().all()), "nonfinite_oracle_tap")
    target = reader(**expected).item()
    record["oracle_logit"] = target if math.isfinite(target) else None
    _parity(math.isfinite(target), "nonfinite_oracle")
    selected = expected["prior"] | expected["current"]
    reference = expected["hidden"][selected].float()
    last = record["exclusive_end"] - 1
    for name in "AB":
        cursor.update(stage="audit", arm=name)
        actual = arms[name].features(row)
        details = record[name + "_control"] = {
            "metadata_exact": set(actual) == set(expected) and all(
                torch.equal(actual[k], expected[k]) and actual[k].dtype == expected[k].dtype
                for k in ("prior", "current", "lengths", "cue")
            ),
            "logit_exact": record[name + "_logit"] == target,
        }
        _parity(details["metadata_exact"], "metadata_changed")
        hidden = actual["hidden"]
        _parity(hidden.shape == expected["hidden"].shape and hidden.dtype == torch.float16, "tap_layout")
        _parity(bool(hidden.isfinite().all()), "nonfinite_tap")
        difference = hidden[selected].float() - reference
        norm = torch.linalg.vector_norm(reference).item()
        details.update(
            full_tap_exact=torch.equal(hidden, expected["hidden"]),
            selected_max_abs=difference.abs().max().item(),
            selected_relative_l2=torch.linalg.vector_norm(difference).item() / norm if norm else None,
            last_current_max_abs=(
                hidden[:, last].float() - expected["hidden"][:, last].float()
            ).abs().max().item(),
        )
        _parity(details["full_tap_exact"], "full_tap_changed")
        _parity(details["logit_exact"], "control_logit_changed")


def _quantile(values, q):
    return float(np.quantile(values, q, method="linear")) if values else None


def _summary(records):
    pairs = [r for r in records if "action_match" in r]
    summary = {
        "attempted_rows": len(records),
        "timed_calls": sum(name + "_ns" in r for r in records for name in "AB"),
        "completed_pairs": len(pairs),
        "action_mismatches": sum(not r["action_match"] for r in pairs),
        "exact_logits": sum(r["abs_logit_delta"] == 0 for r in pairs),
        "max_abs_logit_delta": max((r["abs_logit_delta"] for r in pairs), default=None),
        "full_tokens_per_arm": sum(r["full_length"] for r in pairs),
        "skipped_suffix_tokens": 0,
    }
    if not pairs:
        return summary
    for name in "AB":
        values = [r[name + "_ns"] / 1e6 for r in pairs]
        summary[name + "_ms"] = {
            "sum": sum(values), "p50": _quantile(values, 0.5),
            "p95": _quantile(values, 0.95), "max": max(values),
        }
    deltas = [(r["B_ns"] - r["A_ns"]) / 1e6 for r in pairs]
    ratios = [r["A_ns"] / r["B_ns"] for r in pairs]
    summary.update(
        paired_delta_ms_p50=_quantile(deltas, 0.5),
        paired_delta_ms_p95=_quantile(deltas, 0.95),
        paired_ratio_A_over_B_p50=_quantile(ratios, 0.5),
        paired_ratio_by_order_p50={
            order: _quantile([r["A_ns"] / r["B_ns"] for r in pairs if r["order"] == order], 0.5)
            for order in ("AB", "BA")
        },
        paired_slower_count=sum(d > 0 for d in deltas),
        worst_regression_ms=max(0.0, max(deltas)),
    )
    return summary


def _failure(receipt, cursor, exc):
    failure = dict(cursor)
    known = {
        "Nonfinite user states or action reader": "nonfinite_reader",
        "Nonfinite layer-20 decoder states": "nonfinite_tap",
        "Nonfinite baseline action margin": "nonfinite_margin",
        "First batch replay diverged": "oracle_replay",
        "Invalid action score": "nonfinite_oracle_margin",
        "Frozen policy weights changed after binding": "identity_changed",
    }
    if isinstance(exc, _Failure):
        failure.update(code=exc.code, status=exc.status)
    elif isinstance(exc, ValueError) and str(exc) in known:
        failure.update(code=known[str(exc)], status="parity_failed")
    else:
        failure.update(code="exception", status="error", exception_type=type(exc).__name__)
        trace = exc.__traceback__
        while trace.tb_next is not None:
            trace = trace.tb_next
        failure["line"] = trace.tb_lineno
    if receipt["first_failure"] is None:
        receipt["first_failure"] = failure
    receipt["failures"].append(failure)


@torch.no_grad()
def measure(lm, reader, table, action):
    setup = {"memory": {}, "bind_ms": {}, "first_call_ms": {}}
    receipt = {
        "study": "D32b", "candidate": "full_length_layer_20",
        "prior_failure": {
            "study": "D32", "source": "68477f24", "length": 129, "exclusive_end": 127,
            "abs_logit_delta": 0.0014772415161132812, "relative_delta_reported": 0.00518748,
            "atol": ATOL, "rtol": 0,
        },
        "environment": {}, "identity": {}, "setup": setup, "audits": [], "rows": [],
        "first_failure": None, "failures": [], "timing": {},
    }
    cursor = {"stage": "inputs"}
    before = None
    try:
        lengths, ends = _validate(lm, reader, table, action)
        cursor.update(stage="environment")
        receipt["environment"] = _environment(lm)
        cursor.update(stage="identity_before")
        snapshot = _snapshot(lm, reader)
        if snapshot["model"] != BASE or not all(
            snapshot[key] for key in ("requires_grad_false", "grad_none", "eval")
        ):
            raise _Failure("wrong_frozen_model")
        before = snapshot
        setup["memory"]["before_bind"] = _memory()
        arms = _bind(lm, reader, action, setup, cursor)
        for i in AUDIT:
            row, record = _pair(arms, table, lengths, ends, i, receipt["audits"], cursor, audit=True)
            if i == AUDIT[0]:
                setup["first_call_ms"] = {k: record[k + "_ns"] / 1e6 for k in "AB"}
            _audit(arms, lm, reader, action, row, record, cursor)
        setup["memory"]["after_audits"] = _memory()
        wall = time.perf_counter_ns()
        cpu = time.process_time_ns()
        try:
            for i in range(ROWS):
                _pair(arms, table, lengths, ends, i, receipt["rows"], cursor, audit=False)
        finally:
            receipt["timing"] = {
                "process_cpu_seconds": (time.process_time_ns() - cpu) / 1e9,
                "loop_wall_seconds": (time.perf_counter_ns() - wall) / 1e9,
            }
    except Exception as exc:
        _failure(receipt, cursor, exc)
    if before is not None:
        try:
            setup["memory"]["after_measurement"] = _memory()
            _verify_identity(receipt, before, _snapshot(lm, reader))
        except Exception as exc:
            _failure(receipt, {"stage": "identity_after"}, exc)
    summary = receipt["summary"] = _summary(receipt["rows"])
    failure = receipt["first_failure"]
    receipt["status"] = failure["status"] if failure else "passed"
    receipt["parity_pass"] = failure is None and summary["completed_pairs"] == ROWS
    receipt["speedup"] = (
        receipt["parity_pass"]
        and summary["paired_ratio_A_over_B_p50"] > 1
        and summary["B_ms"]["p95"] <= summary["A_ms"]["p95"]
        and summary["B_ms"]["sum"] < summary["A_ms"]["sum"]
    )
    return receipt
