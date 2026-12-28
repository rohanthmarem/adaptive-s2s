from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack, nullcontext
from time import perf_counter, process_time

import torch
from torch.utils._python_dispatch import TorchDispatchMode, _get_current_dispatch_mode

import decode_qwen_speech as speech
from decode_kernels.analysis import valid
from decode_prefill.stats import schedule
from decode_qwen_pair import now
from decode_qwen_pair_stats import check_ids, split_times
from inkling_duplex.acoustic_generation import greedy_tokens
from inkling_duplex.qwen_cpu_decode import cached_cpu
from inkling_duplex.qwen_cpu_prefill import _projections, prefill_cpu


def implementation(model, arm, spec):
    if arm == "stock":
        return nullcontext(model)
    if arm == "d15":
        return cached_cpu(model)
    valid(arm in ("standalone", "sme"), "arm")
    return prefill_cpu(model, spec["checks_result"], spec["checks_sha256"], cached=arm == "sme")


def call(model, bridge, row, stops, spec, arm, limit, timed=False):
    prompt, slots = row
    marks = []
    seen = 0

    def boundary(module, args):
        nonlocal seen
        if seen:
            marks.append(now())
        seen += 1

    with ExitStack() as stack:
        if timed:
            stack.callback(model.get_input_embeddings().register_forward_pre_hook(boundary).remove)
            marks.append(now())
        with implementation(model, arm, spec) as api:
            output, lengths = greedy_tokens(api, prompt, spec["pad"], stops, limit, bridge, slots, False)
        if timed:
            marks.append(now())
    count = lengths.item()
    ids = output[0, :count].tolist()
    check_ids(ids, stops, limit)
    record = dict(updates=getattr(api, "updates", 0), projections=getattr(api, "projections", 0),
                  ids_sha256=speech.prior.stamp(ids))
    valid(record["projections"] == (150 if arm in ("standalone", "sme") else 0)
          and record["updates"] == (18 * (count - 1) if arm in ("d15", "sme") else 0),
          f"route_{arm}_{record['projections']}_{record['updates']}")
    if timed:
        capped = int(ids[-1] not in stops)
        valid(seen == count + capped, "embedding_count")
        if capped:
            del marks[-2]
        record.update(split_times(marks, count))
        record.update(first_wall_ns=marks[1][0], end_wall_ns=marks[-1][0],
                      first_cpu_ns=marks[1][1], end_cpu_ns=marks[-1][1],
                      native_threads=speech.paired.conv.threads())
    return ids, record


class Projections:
    def __init__(self, original=None):
        self.original = original
        self.values = {}
        self.seen = set()
        self.compared = 0

    def observe(self, module, inputs, result):
        if result.shape[1] == 1:
            return
        valid(module not in self.seen and result.ndim == 3 and result.dtype == torch.float16, "layer_output")
        self.seen.add(module)
        if self.original is None:
            self.values[module] = result.clone()
        else:
            self.compared += speech.bits(self.original.values[module], result, "prefill_linear")

    def attach(self, model, stack):
        weights = _projections(model)
        valid(len(weights) == 150, "layer_inventory")
        for layer in model.model.modules():
            if type(layer) is torch.nn.Linear and layer.weight.data_ptr() in weights:
                stack.callback(layer.register_forward_hook(self.observe, prepend=True).remove)


def audit(model, bridge, row, stops, spec, index):
    expected = spec["reference"][index]
    ids, sample = call(model, bridge, row, stops, spec, "stock", spec["limit"])
    valid(sample["ids_sha256"] == expected["ids_sha256"] and len(ids) == expected["steps"], "prior_ids")
    baseline = None
    raw = None
    arms = {}
    for arm in ("stock", "d15", "standalone", "sme"):
        trace = speech.Observation(model, *row, bridge, len(ids))
        layers = Projections(raw)
        with ExitStack() as stack:
            layers.attach(model, stack)
            trace.register(stack, model)
            observed, samples = call(model, bridge, row, stops, spec, arm, spec["limit"])
        valid(observed == ids and len(layers.seen) == 150, "ids_or_projections")
        trace.finish(len(ids))
        if baseline is None:
            baseline, raw = trace, layers
        else:
            summary = speech.compare(baseline, trace)
            valid(all(expected[k] == v for k, v in summary.items()) and layers.compared > 0,
                  "prior_parity_inventory")
            arms[arm] = samples | summary | {"raw_bytes": layers.compared, "positions_per_axis": len(ids)}
        del trace, layers
    return dict(index=index, ids_sha256=sample["ids_sha256"], steps=len(ids), limited=ids[-1] not in stops,
                arms=arms, projections=len(raw.seen))


class Profile(TorchDispatchMode):
    def __init__(self, model):
        super().__init__()
        self.weights = _projections(model)
        self.head = model.get_output_embeddings().weight.data_ptr()
        self.samples = defaultdict(lambda: [0, 0, 0, 0])

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func)
        if func is torch.ops.aten.mm.default:
            address = args[1].data_ptr()
            if address == self.head:
                name = "last_position_head"
            elif address in self.weights:
                name = "dense_prefill"
            else:
                name = "remaining_mm"
        elif func is torch.ops.aten.convolution.default and args[-1] == 6144:
            name = "depthwise"
        elif "linalg_solve_triangular" in name:
            name = "triangular"
        elif "scaled_dot_product" in name:
            name = "sdpa"
        elif func is torch.ops.aten.bmm.default:
            name = "batched_mm"
        else:
            name = "other"
        start = now()
        result = func(*args, **(kwargs or {}))
        rec = self.samples[name]
        for i, (a, b) in enumerate(zip(start, now(), strict=True)):
            rec[i] += b - a
        rec[3] += 1
        return result


def profile(model, bridge, rows, stops, spec, emit):
    for i in (0, 7):
        with Profile(model) as mode:
            start = now()
            ids, _ = call(model, bridge, rows[i], stops, spec, "stock", 1)
            elapsed = [b - a for a, b in zip(start, now(), strict=True)]
        valid(len(ids) == 1 and mode.samples["dense_prefill"][3] == 150
              and mode.samples["last_position_head"][3] == 1, "profile_coverage")
        emit("profile", dict(index=i, elapsed=elapsed, components=mode.samples))


def common_prefix(rows, pad):
    prompts = [p[0].tolist() for p, _ in rows]

    def common(sequences):
        total = 0
        for column in zip(*sequences):
            if len(set(column)) != 1 or pad in column:
                break
            total += 1
        return total

    return {"all": common(prompts),
            "consecutive": [common([a, b]) for a, b in zip(prompts[:-1], prompts[1:], strict=True)]}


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
                emit("audit", audit(model, bridge, rows[i], stops, spec, i))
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
