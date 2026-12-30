from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch
from torch.nn import functional as F

from adaptive_s2s import polyglot as poly
from adaptive_s2s import polyglot_mel as mel
from adaptive_s2s.chunk_teacher import UpdateLinear
from adaptive_s2s.listener_reference import pool

BRANCHES = ("raw", "poly")
ROWS = 64
BATCH = 6
FRAMES = 1024
PER_TICK = 4


def batches(ticks):
    if (
        not isinstance(ticks, np.ndarray)
        or ticks.ndim != 1
        or not 0 < len(ticks) <= ROWS
        or ticks.dtype != np.int64
        or ticks.min() < 1
        or ticks.max() > FRAMES // PER_TICK
    ):
        raise ValueError("Expected one bounded block of positive int64 tick counts")
    order = ticks.argsort(kind="stable")
    start = 0
    while start < len(order):
        end = start + 1
        while (
            end < len(order)
            and end - start < BATCH
            and ticks[order[end]] * PER_TICK * (end + 1 - start) <= FRAMES
        ):
            end += 1
        yield order[start:end]
        start = end


def arrange(packet, limit):
    if len(packet) != 2 or set(packet) != {"ticks", "mel"}:
        raise ValueError("Expected only mel and ticks")
    ticks = packet["ticks"]
    groups = list(batches(ticks))
    counts = ticks * PER_TICK
    if counts.max() > limit:
        raise ValueError("Exceeded positional embeddings")
    parts = mel.unpack(packet, ticks)
    sizes = [int(counts[ix[-1]]) * len(ix) for ix in groups]
    padded = np.zeros((2 * sum(sizes), mel.MELS), np.float16)
    start = 0
    for ix, size in zip(groups, sizes, strict=True):
        end = start + size * 2
        x = padded[start:end].reshape(len(ix), -1, mel.MELS)
        for row, i in zip(x, ix, strict=True):
            row[: len(parts[i])] = parts[i]
        start = end
    return counts, groups, sizes, padded


def masks(lengths, steps):
    pos = torch.arange(steps, device=lengths.device)
    good = pos[None] < lengths[:, None]
    allowed = good[:, None, None, :]
    if steps > PER_TICK:
        ticks = pos // PER_TICK
        allowed = allowed & (ticks[None, :] <= ticks[:, None])
    mask = torch.zeros_like(allowed, dtype=torch.double).masked_fill_(~allowed, -torch.inf)
    return good, mask


def taps(model, x, good, mask):
    hidden = F.gelu(model.conv1(F.pad(x, (0, 0, 2, 0)).transpose(1, 2))).transpose(1, 2)
    hidden.masked_fill_(~good.repeat_interleave(2, dim=1).unsqueeze(-1), 0)
    y = F.gelu(model.conv2(F.pad(hidden, (0, 0, 1, 0)).transpose(1, 2))).transpose(1, 2)
    y = y + model.embed_positions.weight[: y.shape[1]]
    for index, layer in enumerate(model.layers, 1):
        y, _ = layer(y, mask, None)
        if index in model.shape.taps:
            state = model.layer_norm(y) if index == model.shape.depth else y
            if state.dtype != torch.double or state.shape != (*good.shape, model.shape.width):
                raise ValueError("Unexpected speech tap geometry or precision")
            yield state.masked_fill(~good[..., None], 0)


def collect(output, keys, counts, starts, ix, host, frames):
    lengths = counts[ix]
    pos = np.arange(host.shape[2])[None, :]
    good = pos < lengths[:, None]
    if frames:
        indices = (starts[ix, None] + pos)[good]
    for key, batch in zip(keys, host.numpy(), strict=True):
        if np.count_nonzero(batch[~good]):
            raise ValueError("Nonzero padded activation")
        valid = batch[good]
        if frames:
            if not np.isfinite(valid).all():
                raise ValueError("Nonfinite encoder state")
            output[key][indices] = valid
        else:
            output[key][ix] = pool(valid, lengths)


class Engine:
    def __init__(self, models, device="cuda"):
        target = torch.device(device)
        if target.type not in ("cpu", "cuda") or set(models) != set(BRANCHES):
            raise ValueError("Need both causal models on CPU or CUDA")
        self.models = tuple(getattr(models[k], "core", models[k]) for k in BRANCHES)
        if any(not isinstance(m, poly.Encoder) for m in self.models):
            raise ValueError("Expected polyglot encoders")
        self.shape = self.models[0].shape
        self.device = self.models[0].conv1.weight.device
        if (
            target.type != self.device.type
            or (target.index is not None and target.index != self.device.index)
            or any(m.training for m in models.values())
        ):
            raise ValueError("Supply eval models already placed on the requested device")
        self.keys = tuple(f"{branch}{k}" for branch in BRANCHES for k in self.shape.taps)
        self._check()

    def _check(self):
        if torch.is_autocast_enabled(self.device.type):
            raise ValueError("Disable autocast for the double precision encoder")
        for model in self.models:
            if (
                model.shape != self.shape
                or not model.causal
                or any(m.training or isinstance(m, UpdateLinear) for m in model.modules())
                or any(
                    p.requires_grad or p.dtype != torch.double or p.device != self.device
                    for p in model.parameters()
                )
            ):
                raise ValueError("Expected matching frozen merged causal FP64 encoders")

    def _forward(self, x, lengths, dtype):
        good, mask = masks(lengths, x.shape[1] // 2)
        out = torch.empty(
            (len(self.keys), *good.shape, self.shape.width), device=self.device, dtype=dtype
        )
        activations = (s for model in self.models for s in taps(model, x, good, mask))
        for dst, src in zip(out, activations, strict=True):
            dst.copy_(src)
        return out

    @torch.inference_mode()
    def _run(self, packet, frames):
        self._check()
        counts, groups, sizes, padded = arrange(packet, self.shape.limit)
        order = np.concatenate(groups)
        starts = counts.cumsum() - counts
        rows = int(counts.sum()) if frames else len(counts)
        width = self.shape.width if frames else 2 * self.shape.width
        dtype = torch.double if frames else torch.float32
        output = {
            key: np.empty((rows, width), np.float64 if frames else np.float32) for key in self.keys
        }
        lengths = torch.from_numpy(counts[order]).to(self.device)
        values = torch.from_numpy(padded).to(self.device).double()
        cuda = self.device.type == "cuda"
        if cuda:
            stream = torch.cuda.current_stream(self.device)
            buffers = torch.empty(
                (2, len(self.keys) * max(sizes) * self.shape.width),
                dtype=dtype,
                device="cpu",
                pin_memory=True,
            )
        pending = None
        row = start = 0
        for i, (ix, size) in enumerate(zip(groups, sizes, strict=True)):
            end = start + 2 * size
            x = values[start:end].view(len(ix), -1, mel.MELS)
            states = self._forward(x, lengths[row : row + len(ix)], dtype)
            if cuda:
                host = buffers[i % 2, : states.numel()].view(states.shape)
                host.copy_(states, non_blocking=True)
                event = stream.record_event()
            else:
                host = states
                event = None
            if pending is not None:
                previous, data, done = pending
                done.synchronize()
                collect(output, self.keys, counts, starts, previous, data, frames)
            if cuda and i + 1 < len(groups):
                pending = ix, host, event
            else:
                if event is not None:
                    event.synchronize()
                collect(output, self.keys, counts, starts, ix, host, frames)
            start = end
            row += len(ix)
        if any(not np.isfinite(x).all() for x in output.values()):
            raise ValueError("Nonfinite speech features")
        return output

    def encode(self, packet):
        return self._run(packet, False)

    def probe(self, packet):
        return self._run(packet, True)


@torch.inference_mode()
def self_test(device="cpu"):
    shape = poly.Geometry(width=16, heads=2, depth=3, taps=(1, 2, 3), limit=32, rank=2)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(296109)
        raw = poly.Encoder(shape, causal=True).cpu().double().eval().requires_grad_(False)
    adapted = deepcopy(raw)
    adapted.layers[0].fc2.bias.add_(torch.linspace(-0.05, 0.05, shape.width, dtype=torch.double))
    models = {"raw": raw, "poly": adapted}
    ticks = np.array([8, 1, 5, 2, 3, 2, 4, 8, 3, 7, 2, 8, 5], dtype=np.int64)
    rng = np.random.default_rng(296110)
    samples = rng.normal(size=(int(ticks.sum()) * 8, 80)).astype(np.float16)
    packet = {"ticks": ticks, "mel": samples}
    parts = torch.from_numpy(samples).double().split((ticks * 8).tolist())
    x = torch.nn.utils.rnn.pad_sequence(parts, batch_first=True)
    counts = torch.from_numpy(ticks)
    valid = torch.arange(x.shape[1] // 2)[None, :] < counts[:, None] * 4
    oracle = {
        f"{arm}{k}": state[valid].numpy()
        for arm, m in models.items()
        for k, state in zip(shape.taps, m(x, counts), strict=True)
    }
    engine = Engine({name: model.to(device) for name, model in models.items()}, device)
    probes = engine.probe(packet)
    vectors = engine.encode(packet)
    changed = samples.copy()
    changed[32:64] = 3
    future = engine.probe({"mel": changed, "ticks": ticks})
    reset = engine.probe(packet)
    report = {}
    for key, ref in oracle.items():
        actual = probes[key]
        target = ref.astype(np.float32)
        cast = actual.astype(np.float32)
        result = vectors[key]
        if (
            actual.dtype != np.float64
            or actual.shape != ref.shape
            or result.dtype != np.float32
            or result.tobytes() != pool(cast, ticks * 4).tobytes()
            or not np.array_equal(reset[key], actual)
            or not np.array_equal(future[key][:16], actual[:16])
            or not np.array_equal(future[key][32:], actual[32:])
        ):
            raise ValueError(f"Invalid geometry, pooling, reset or causal prefix at {key}")
        errors = {
            "internal": float(np.max(np.abs(actual - ref))),
            "interface": float(np.max(np.abs(cast - target))),
            "pooled": float(np.max(np.abs(result - pool(target, ticks * 4)))),
        }
        if not (
            errors["internal"] <= 1e-7
            and errors["interface"] <= 0.003
            and errors["pooled"] <= 0.003
        ):
            raise ValueError(f"Failed synthetic speech parity at {key} {errors}")
        report[key] = errors
    return {"device": str(engine.device), "taps": report, "future": 0, "reset": 0}
