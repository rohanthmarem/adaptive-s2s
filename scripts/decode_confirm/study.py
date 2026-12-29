from __future__ import annotations

from contextlib import ExitStack
from time import perf_counter, process_time

import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode

import decode_qwen_speech as speech
from decode_confirm.design import ARMS, COLD, IDS, check_routes, ordering
from decode_confirm.inputs import inputs
from decode_confirm.timing import decline, elapsed, measure, signature
from decode_confirm.verify import audit_row
from decode_kernels.analysis import valid
from decode_prefill.study import call, common_prefix
from decode_prefill_validation import verify
from decode_prefill_validation.dispatch import Dispatch
from decode_prefill_validation.study import ProjectionAudit
from decode_qwen_pair import now


def audit(model, bridge, row, stops, spec, index, emit):
    emit("audit_arm", [index, "plain"])
    ids, sample = call(model, bridge, row, stops, spec, "stock", spec["limit"])
    reference = signature(ids, stops, spec)
    valid(sample["ids_sha256"] == reference["ids_sha256"], "stock_hash")
    emit("reference", reference | {"index": index})
    baseline = None
    raw = None
    arms = {}
    for arm in ("stock", *ARMS):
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
            valid(layers.compared > 0 and samples["ids_sha256"] == reference["ids_sha256"], "coverage")
            arms[arm] = samples | summary | {"raw_bytes": layers.compared, "positions_per_axis": len(ids)}
        del trace, layers
    return reference | dict(index=index, shape=[row[0].size(1), row[1].size(1)], arms=arms,
                            projections=len(raw.seen), dispatch=dispatch)


def profile(model, bridge, rows, stops, spec, emit):
    for i in (1, 49):
        row = rows[i]
        with Dispatch.for_model(model, row[0].size(1), profile=True) as mode:
            start = now()
            ids, _ = call(model, bridge, row, stops, spec, "stock", 1)
            duration = elapsed(start, now())
        valid(len(ids) == 1, "profile_token_count")
        dispatch = mode.finish(1)
        verify.dispatch(dispatch, spec, i, 1)
        record = dict(index=i, elapsed=duration, components=mode.samples, ops=mode.ops, dispatch=dispatch)
        verify.components(record)
        emit("profile", record)


def run(spec, ticket, emit):
    from transformers import modeling_utils

    original = modeling_utils.safe_open
    prior_mode = torch.overrides._get_current_function_mode(), _get_current_dispatch_mode()
    wall, cpu = perf_counter(), process_time()
    panel, stops = inputs(spec)
    emit("inputs", dict(manifest=panel.manifest, distinct=panel.distinct,
                        wall_s=perf_counter() - wall, cpu_s=process_time() - cpu))
    role = ticket["role"]
    if role != "audit":
        valid(panel.manifest == ticket["manifest"], "changed_inputs")
        check_routes(ticket["references"], panel.manifest, spec["stopping"], spec["limit"])
        references = {r["index"]: r for r in ticket["references"]}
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
    if role == "audit":
        valid(identity() == spec["parameters"], "initial_parameters")
    connection = now()
    with torch.inference_mode(), adapter.connected(model):
        connected = elapsed(connection, now())
        valid(getattr(model, "_reply_adapters_connected", False), "missing_adapter")
        if role == "audit":
            references = {}
            for i in IDS:
                emit("activity", [role, i])
                record = audit(model, bridge, panel[i], stops, panel.geometry, i, emit)
                emit("audit", record)
                audit_row(record, panel.geometry)
                references[i] = record
            check_routes(list(references.values()), panel.manifest, spec["stopping"], spec["limit"])
            emit("reuse", common_prefix([panel[i] for i in IDS], bridge.cfg.pad))
            decline(model, bridge, panel, stops, spec, references[1], emit)
        elif role in COLD:
            i, arm = COLD[role]
            measure(model, bridge, panel, stops, spec, arm, i, references[i], emit, launch_ns=ticket["launch_ns"])
        else:
            valid(role == "warm", "unexpected_role")
            warm = [call(model, bridge, panel[1], stops, spec, a, 4)[0] for a in ARMS]
            valid(warm[0] == warm[1] and len(warm[0]) == min(4, references[1]["steps"]), "warmup")
            emit("warm", dict(tokens=len(warm[0]), ids_sha256=speech.prior.stamp(warm[0])))
            for sweep in (0, 1):
                for mirror, i, arm in ordering(sweep):
                    emit("activity", ["measure", mirror, i, arm])
                    measure(model, bridge, panel, stops, spec, arm, i, references[i], emit, mirror=mirror)
            profile(model, bridge, panel, stops, panel.geometry, emit)
    emit("connection", connected)
    valid(identity() == spec["parameters"] and panel.fingerprint() == panel.manifest, "mutated_parameters_or_inputs")
    valid(modeling_utils.safe_open is original and not hasattr(model, "_reply_adapters_connected")
          and speech.paired.conv.qwen.causal_conv1d_update is speech.paired.conv.STOCK and original_hooks == hooks()
          and (torch.overrides._get_current_function_mode(), _get_current_dispatch_mode()) == prior_mode,
          "restoration")
    emit("restored", dict(parameters=True, inputs=True, stock=True, pread_removed=True, hooks=True, modes=True))
