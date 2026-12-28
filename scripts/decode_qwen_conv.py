from __future__ import annotations

import statistics
from contextlib import contextmanager
from itertools import permutations
from math import ceil
from time import perf_counter_ns, process_time_ns, thread_time_ns
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers.cache_utils import Cache, LinearAttentionLayer
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

from decode_live_asr_gamma.efficient.thread_count import threads

CHANNELS = 6144
STOCK = qwen.causal_conv1d_update
BREAK_EVEN_NS = 3_680_000
CLOCKS = ("wall", "cpu", "thread")


def update(hidden_states, conv_state, weight, bias=None, activation=None, *, grouped):
    c = weight.shape[0]
    if (
        hidden_states.shape != (1, c, 1) or weight.shape != (c, 4) or conv_state.shape != (1, c, 4)
        or bias is not None or activation not in (None, "silu")
        or any(t.dtype != torch.float16 or t.device.type != "cpu" for t in (hidden_states, conv_state, weight))
    ):
        return STOCK(hidden_states, conv_state, weight, bias, activation)
    conv_state.copy_(torch.cat((conv_state[:, :, 1:], hidden_states), -1))
    if grouped:
        out = torch.nn.functional.conv1d(conv_state, weight.unsqueeze(1), None, padding=0, groups=c)
    else:
        out = torch.bmm(conv_state[0].unsqueeze(1), weight.unsqueeze(-1)).view(1, c, 1)
    return qwen.ACT2FN[activation](out) if activation is not None else out


def dot(*args, **kwargs):
    return update(*args, **kwargs, grouped=False)


def crop(*args, **kwargs):
    return update(*args, **kwargs, grouped=True)


ARMS = {"stock": STOCK, "dot": dot, "crop": crop}


@contextmanager
def implementation(name):
    if qwen.causal_conv1d_update is not STOCK:
        raise RuntimeError("update already replaced")
    with patch.object(qwen, "causal_conv1d_update", ARMS[name]):
        yield


def identical(a, b):
    return a.shape == b.shape and a.dtype == b.dtype == torch.float16 and not differences(a, b)


def differences(a, b):
    if a.shape != b.shape or a.dtype != torch.float16 or b.dtype != torch.float16:
        raise ValueError("unexpected output shape or dtype")
    return (a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16)).count_nonzero().item()


def context(weights, initial):
    conv = SimpleNamespace(weight=weights.unsqueeze(1), bias=None, kernel_size=(4,))
    cache = Cache(layers=[LinearAttentionLayer()])
    cache.update_conv_state(initial, layer_idx=0, conv_kernel_size=4)
    return conv, cache


def step(conv, cache, x, activation):
    return qwen.causal_conv1d_forward(conv, x, cache, 0, activation=activation)


def fixture(seed, channels, steps, case="random"):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(steps + 4, channels, generator=gen)
    w = torch.randn(channels, 4, generator=gen) * 0.4
    if case == "small":
        x *= 2.0**-14
        w *= 2.0**-6
    elif case == "cancel":
        x[0::2] *= 1024
        x[1::2] *= 2.0**-14
        x[2:] = x[0:2].repeat((steps + 1) // 2, 1)[:steps]
        w[:] = torch.tensor([1.0, 1.0, -1.0, -1.0])
    elif case == "edge":
        levels = torch.tensor([0.0, -0.0, 2.0**-24, 2.0**-14, 0.5, 1.0 + 2.0**-10, 65504.0])
        levels = torch.cat((levels, -levels))
        x = levels[torch.randint(len(levels), x.shape, generator=gen)]
        w = torch.randint(-8, 9, w.shape, generator=gen).float() / 64
    elif case != "random":
        raise ValueError("unknown fixture")
    initial = x[:4].T.contiguous().half().unsqueeze(0)
    tokens = x[4:].half().reshape(steps, 1, 1, channels).transpose(2, 3)
    return w.half(), initial, tokens


def schedule():
    orders = list(permutations(ARMS))
    for mirror in (0, 1):
        for block in (range(48) if not mirror else reversed(range(48))):
            order = orders[block % len(orders)]
            yield mirror, block, order[::-1] if mirror else order


def passes(savings):
    return len(savings) == 2 and min(savings) >= BREAK_EVEN_NS


def summary(values):
    data = sorted(values)
    if not data or data[0] < 0:
        raise ValueError("invalid time sample")
    return dict(n=len(data), total=sum(data), mean=statistics.mean(data),
                p50=statistics.median(data), p95=data[ceil(0.95 * len(data)) - 1], max=data[-1])


def timed(call, args):
    thread = thread_time_ns()
    cpu = process_time_ns()
    wall = perf_counter_ns()
    value = call(*args)
    wall = perf_counter_ns() - wall
    cpu = process_time_ns() - cpu
    thread = thread_time_ns() - thread
    return value, (wall, cpu, thread)


def sample(name, weights, initial, inputs):
    conv, cache = context(weights, initial.clone())
    state = cache.get_conv_state(0)
    values, clocks = [], []
    with implementation(name):
        for x in inputs:
            y, elapsed = timed(step, (conv, cache, x, "silu"))
            values.extend((y, state.clone()))
            clocks.append(elapsed)
    if cache.get_conv_state(0) is not state or cache.layers[0].cumulative_length_linear.item() != len(inputs) + 4:
        raise ValueError("timed state identity or count")
    return torch.cat(values, -1), clocks


def stats(rows):
    return {key: summary([v[i] for v in rows]) for i, key in enumerate(CLOCKS)}


def compare(arms, progress):
    if "stock" not in arms or not set(arms) <= ARMS.keys():
        raise ValueError("missing reference or unknown arm")
    empty = stats([timed(lambda: None, ())[1] for _ in range(128)])
    warm = fixture(1237, CHANNELS, 12)
    first = {name: sample(name, *warm) for name in arms}
    if not all(identical(row[0], first["stock"][0]) for row in first.values()):
        raise ValueError("warm output or state mismatch")
    report = dict(clock_ns=empty, warm_ns={k: stats(v[1]) for k, v in first.items()}, sweeps=[])
    rows = {arm: [] for arm in arms}
    native = [threads()]
    for mirror, block, order in schedule():
        data = fixture(372119 + block, CHANNELS, 8)
        outputs = {}
        for arm in order:
            if arm in rows:
                outputs[arm], clocks = sample(arm, *data)
                rows[arm].extend(clocks)
        if not all(identical(out, outputs["stock"]) for out in outputs.values()):
            raise ValueError(f"timed output or state mismatch {mirror} {block}")
        native.append(threads())
        if len(rows["stock"]) % 64 == 0:
            progress(mirror, block, len(rows["stock"]))
        if len(rows["stock"]) != 384:
            continue
        totals = {name: stats(times) for name, times in rows.items()}
        for fields in totals.values():
            if fields["cpu"]["total"] > fields["thread"]["total"] * 1.02 + 1_000_000:
                raise ValueError("parallel CPU activity")
        deltas = {}
        for arm in arms:
            if arm == "stock":
                continue
            paired = [a[1] - b[1] for a, b in zip(rows["stock"], rows[arm], strict=True)]
            deltas[arm] = {
                "cpu_mean_ns": statistics.mean(paired),
                "cpu_median_ns": statistics.median(paired),
                "cpu_wins": sum(d > 0 for d in paired),
                "wall_mean_ns": totals["stock"]["wall"]["mean"] - totals[arm]["wall"]["mean"],
            }
        sweep = dict(mirror=mirror, updates_ns=totals, saved=deltas)
        if "dot" in rows and "crop" in rows:
            sweep["crop_minus_dot_ns"] = {
                clock: totals["crop"][clock]["mean"] - totals["dot"][clock]["mean"] for clock in CLOCKS
            }
        report["sweeps"].append(sweep)
        rows = {arm: [] for arm in arms}
    if len(report["sweeps"]) != 2 or any(rows.values()) or qwen.causal_conv1d_update is not STOCK:
        raise RuntimeError("incomplete measurement or unremoved patch")
    report["native_threads"] = [min(native), max(native)]
    report["eligible"] = {
        name: name in arms and passes([s["saved"][name]["cpu_mean_ns"] for s in report["sweeps"]])
        for name in ("dot", "crop")
    }
    return report
