from __future__ import annotations

from contextlib import contextmanager, nullcontext
from time import perf_counter_ns, process_time_ns, thread_time_ns
from unittest.mock import patch

import torch
from transformers import GenerationConfig

import decode_qwen_conv as conv
from decode_kernels.analysis import valid
from decode_qwen_pair_stats import ARMS, check_ids, split_times
from inkling_duplex.acoustic_generation import greedy_tokens


def same(a, b, field):
    valid(a.shape == b.shape and a.dtype == b.dtype and a.device.type == b.device.type == "cpu"
          and a.numel() and a.data_ptr() != b.data_ptr(), field + "_geometry_or_alias")
    left, right = (x.contiguous().reshape(-1).view(torch.uint8) for x in (a, b))
    if not torch.equal(left, right):
        wrong = torch.count_nonzero(left != right).item()
        raise ValueError(f"{field}_bits_{wrong}_of_{a.nbytes}_bytes")
    return a.nbytes


def check_step(left, right, length, kinds):
    (a, stock), (b, dot) = left, right
    valid(a.ndim == 2 and a.shape[0] == 1 and a.dtype == torch.float16 and torch.isfinite(a).all(),
          "nonfinite_or_invalid_logits")
    compared = same(a, b, "logits")
    valid(stock is not dot and len(stock.layers) == len(dot.layers) == len(kinds), "cache_layers")
    for i, (kind, x, y) in enumerate(zip(kinds, stock.layers, dot.layers, strict=True)):
        valid(type(x) is type(y) and x is not y, f"cache_layer_{i}")
        if kind == "linear_attention":
            compared += same(x.cumulative_length_linear, y.cumulative_length_linear, f"linear_count_{i}")
            for layer in (x, y):
                valid(layer.cumulative_length_linear.item() == length and not layer.record_past
                      and layer.conv_kernel_size == {0: 4} and layer.has_previous_state == {0: True}
                      and layer.is_conv_states_initialized == layer.is_recurrent_states_initialized == {0: True},
                      f"linear_metadata_{i}")
            for name in ("conv_states", "recurrent_states"):
                xv, yv = getattr(x, name), getattr(y, name)
                valid(xv.keys() == yv.keys() == {0}, f"state_count_{i}")
                compared += same(xv[0], yv[0], f"{name}_{i}")
        else:
            valid(kind == "full_attention" and x.is_initialized and y.is_initialized, f"kv_metadata_{i}")
            for name in ("keys", "values"):
                xv, yv = getattr(x, name), getattr(y, name)
                valid(xv.shape[-2] == length, f"kv_length_{i}")
                compared += same(xv, yv, f"{name}_{i}")
    return compared


@contextmanager
def implementation(arm):
    valid(arm in ARMS and conv.qwen.causal_conv1d_update is conv.STOCK, "preexisting_patch")
    with conv.implementation(arm) if arm == "dot" else nullcontext():
        yield
    valid(conv.qwen.causal_conv1d_update is conv.STOCK, "leaked_patch")


def now():
    return (perf_counter_ns(), process_time_ns(), thread_time_ns())


def measured(model, prompt, pad, stops, limit):
    markers = []
    seen = 0

    def boundary(module, args):
        nonlocal seen
        if seen:
            markers.append(now())
        seen += 1

    hook = model.get_input_embeddings().register_forward_pre_hook(boundary)
    try:
        markers.append(now())
        sequence, lengths = greedy_tokens(model, prompt, pad, stops, limit)
        markers.append(now())
    finally:
        hook.remove()
    count = lengths.item()
    ids = sequence[0, :count].tolist()
    check_ids(ids, stops, limit)
    capped = int(ids[-1] not in stops)
    valid(seen == count + capped and (sequence[0, count:] == pad).all(), "unexpected_embedding_or_padding")
    if capped:
        del markers[-2]
    return ids, split_times(markers, count)


def ordinary(model, prompt, pad, stops, limit):
    config = GenerationConfig(
        do_sample=False, num_beams=1, max_new_tokens=limit, use_cache=True,
        pad_token_id=pad, eos_token_id=list(stops),
    )
    result = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                            generation_config=config)
    n = prompt.size(1)
    valid(torch.equal(result[:, :n], prompt), "hf_prompt")
    ids = result[0, n:].tolist()
    check_ids(ids, stops, limit)
    return ids


def diagnostic(model, tokens, cache, arm):
    cpu = []

    def record(hidden_states, conv_state, weight, bias=None, activation=None):
        valid(hidden_states.shape == (1, 6144, 1) and conv_state.shape == (1, 6144, 4)
              and weight.shape == (6144, 4) and activation == "silu" and bias is None
              and all(x.device.type == "cpu" and x.dtype == torch.float16
                      for x in (hidden_states, conv_state, weight)), "unexpected_update")
        start = process_time_ns()
        output = conv.ARMS[arm](hidden_states, conv_state, weight, bias, activation=activation)
        cpu.append(process_time_ns() - start)
        return output

    with patch.object(conv.qwen, "causal_conv1d_update", record):
        result = model.model(inputs_embeds=model.get_input_embeddings()(tokens), cache=cache, use_cache=True)
        scores = model.get_output_embeddings()(result.last_hidden_state[:, -1])
    valid(len(cpu) == (18 if cache is not None else 0), "cached_update_count")
    valid(result.cache is not None and (cache is None or result.cache is cache), "cache_not_reused")
    return (scores, result.cache), cpu


def audit(model, prompt, stops, limit):
    cache = {arm: None for arm in ARMS}
    calls = {arm: [] for arm in ARMS}
    compared = 0
    ids = []
    inputs = prompt
    for step in range(limit):
        frames = {}
        for arm in ARMS:
            frames[arm], samples = diagnostic(model, inputs, cache[arm], arm)
            calls[arm].extend(samples)
            cache[arm] = frames[arm][1]
        try:
            compared += check_step(frames["stock"], frames["dot"], prompt.size(1) + step,
                                   model.config.layer_types)
        except ValueError as exc:
            raise ValueError(f"step_{step}_{exc}") from None
        inputs = frames["stock"][0].argmax(-1, keepdim=True)
        ids.append(inputs.item())
        if ids[-1] in stops:
            break
    check_ids(ids, stops, limit)
    valid(conv.qwen.causal_conv1d_update is conv.STOCK, "audit_restore")
    return ids, {
        "steps": len(ids), "compared_bytes": compared, "limited": ids[-1] not in stops,
        "calls_per_arm": len(calls["stock"]),
        "helper_cpu_ns": {k: sum(v) for k, v in calls.items()},
    }
