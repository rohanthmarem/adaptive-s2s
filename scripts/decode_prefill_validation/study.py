from __future__ import annotations

from contextlib import ExitStack
from time import perf_counter, process_time

import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode

import decode_qwen_speech as speech
from decode_kernels.analysis import valid
from decode_prefill.stats import schedule
from decode_prefill.study import Projections, call, common_prefix
from decode_prefill_validation import verify
from decode_prefill_validation.dispatch import Dispatch
from decode_qwen_pair import now


class ProjectionAudit(Projections):
    def observe(self, module, inputs, result):
        ordinal = len(self.seen)
        try:
            super().observe(module, inputs, result)
        except ValueError as error:
            raise ValueError(f"projection_{ordinal}_{tuple(module.weight.shape)}_{error}") from None


def audit(model, bridge, row, stops, spec, index, emit):
    expected = spec["reference"][index]
    emit("audit_arm", [index, "plain"])
    ids, sample = call(model, bridge, row, stops, spec, "stock", spec["limit"])
    valid(sample["ids_sha256"] == expected["ids_sha256"] and len(ids) == expected["steps"], "prior_ids")
    baseline = None
    raw = None
    arms = {}
    for arm in ("stock", "d15", "standalone", "sme"):
        emit("audit_arm", [index, arm])
        trace = speech.Observation(model, *row, bridge, len(ids))
        layers = ProjectionAudit(raw)
        with ExitStack() as stack:
            layers.attach(model, stack)
            trace.register(stack, model)
            if arm == "stock":
                mode = stack.enter_context(Dispatch.for_model(model, row[0].size(1)))
            observed, samples = call(model, bridge, row, stops, spec, arm, spec["limit"])
        valid(observed == ids and len(layers.seen) == 150, "ids_or_projections")
        trace.finish(len(ids))
        if baseline is None:
            dispatch = mode.finish(len(ids))
            verify.dispatch(dispatch, spec, index, len(ids))
            emit("stock_dispatch", dict(index=index, dispatch=dispatch))
            baseline, raw = trace, layers
        else:
            summary = speech.compare(baseline, trace)
            valid(all(expected[k] == v for k, v in summary.items()) and layers.compared > 0,
                  "prior_parity_inventory")
            arms[arm] = samples | summary | {"raw_bytes": layers.compared, "positions_per_axis": len(ids)}
        del trace, layers
    return dict(index=index, ids_sha256=sample["ids_sha256"], steps=len(ids), limited=ids[-1] not in stops,
                arms=arms, projections=len(raw.seen), dispatch=dispatch)


def profile(model, bridge, rows, stops, spec, emit):
    for i in (0, 7):
        with Dispatch.for_model(model, rows[i][0].size(1), profile=True) as mode:
            start = now()
            ids, _ = call(model, bridge, rows[i], stops, spec, "stock", 1)
            elapsed = [b - a for a, b in zip(start, now(), strict=True)]
        valid(len(ids) == 1, "profile_token_count")
        dispatch = mode.finish(1)
        verify.dispatch(dispatch, spec, i, 1)
        record = dict(index=i, elapsed=elapsed, components=mode.samples, ops=mode.ops, dispatch=dispatch)
        verify.components(record)
        emit("profile", record)


def run(spec, ticket, emit):
    from transformers import modeling_utils

    original = modeling_utils.safe_open
    prior_mode = torch.overrides._get_current_function_mode(), _get_current_dispatch_mode()
    wall, cpu = perf_counter(), process_time()
    rows, stops, selected, shapes = speech.inputs(spec)

    def data():
        return [[speech.key(p), speech.key(s)] for p, s in rows]

    metadata = dict(selected=selected, shapes=[list(shapes[i]) for i in selected], sha256=data())
    valid(metadata == spec["validation_order"], "prior_data")
    emit("inputs", dict(**metadata, wall_s=perf_counter() - wall, cpu_s=process_time() - cpu))
    model, adapter, loaded = speech.prior.load(spec)
    wall, cpu = perf_counter(), process_time()
    valid(speech.prior.digest(spec["lora"]) == spec["lora_sha256"], "bridge_pin")
    payload = torch.load(spec["lora"], map_location="cpu", weights_only=True)
    bridge = speech.TimedBridge.restore(payload["bridge"]).eval().requires_grad_(False)
    del payload
    valid(bridge.cfg.width == 772 and bridge.cfg.pad == spec["audio_start_pad_end"][1], "timed_bridge")
    loaded.update(bridge_s=perf_counter() - wall, bridge_cpu_s=process_time() - cpu)
    valid(modeling_utils.safe_open is original and not loaded["unexpected"], "model_coverage")
    emit("loaded", loaded)

    def identity():
        return speech.prior.coverage(model, adapter) | {"bridge": {
            k: speech.key(v) for k, v in bridge.state_dict().items()
        }}

    def hooks():
        return [(tuple(layer._forward_hooks), tuple(layer._forward_pre_hooks))
                for root in (model, bridge) for layer in root.modules()]

    original_hooks = hooks()
    role = ticket["role"]
    if role == "audit":
        valid(identity() == spec["parameters"], "initial_parameters")
    with torch.inference_mode(), adapter.connected(model):
        if role == "audit":
            for i in range(8):
                emit("activity", [role, i])
                emit("audit", audit(model, bridge, rows[i], stops, spec, i, emit))
            emit("reuse", common_prefix(rows, bridge.cfg.pad))
        elif role in spec["cold"]:
            i, arm = spec["cold"][role]
            _, s = call(model, bridge, rows[i], stops, spec, arm, spec["limit"], timed=True)
            valid(s["ids_sha256"] == spec["reference"][i]["ids_sha256"], "cold_ids")
            emit("cold", s | dict(index=i, arm=arm,
                                  launch_to_first_ns=s["first_wall_ns"] - ticket["launch_ns"],
                                  launch_to_end_ns=s["end_wall_ns"] - ticket["launch_ns"]))
        else:
            valid(role == "warm", "unexpected_role")
            warm = [call(model, bridge, rows[0], stops, spec, a, 4)[0] for a in ("d15", "sme")]
            valid(warm[0] == warm[1], "warmup")
            emit("warm", dict(tokens=len(warm[0])))
            for mirror in (0, 1):
                for i, arms in schedule(mirror):
                    for arm in arms:
                        emit("activity", ["measure", mirror, i, arm])
                        _, record = call(model, bridge, rows[i], stops, spec, arm, spec["limit"], timed=True)
                        valid(record["ids_sha256"] == spec["reference"][i]["ids_sha256"], "timed_ids")
                        emit("row", record | dict(mirror=mirror, index=i, arm=arm))
            profile(model, bridge, rows, stops, spec, emit)
    valid(identity() == spec["parameters"] and data() == metadata["sha256"], "mutated_parameters_or_inputs")
    valid(modeling_utils.safe_open is original and not hasattr(model, "_reply_adapters_connected")
          and speech.paired.conv.qwen.causal_conv1d_update is speech.paired.conv.STOCK and original_hooks == hooks()
          and (torch.overrides._get_current_function_mode(), _get_current_dispatch_mode()) == prior_mode,
          "restoration")
    emit("restored", dict(parameters=True, inputs=True, stock=True, pread_removed=True, hooks=True, modes=True))
