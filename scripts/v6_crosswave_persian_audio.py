from __future__ import annotations

import hashlib
import mmap
from time import monotonic

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from adaptive_s2s import crosswave as wave
from adaptive_s2s import crosswave_weights as weights
from adaptive_s2s.listener_reference import pool as moments
from scripts import v6_crosswave_apple as apple
from scripts import v6_crosswave_export as export
from scripts import v6_crosswave_pool as pool
from scripts.v6_cache import digest

KEYS = ("x8", "x15", "x18")
INDICES = tuple(pool.TAPS.index(k) for k in wave.Geometry().primary)
MAX_TICKS = 425
SHARD_TICKS = 512


class Paused(TimeoutError):
    pass


def budget(deadline):
    if monotonic() >= deadline:
        raise Paused("Persian extraction paused before the next operation")


@torch.no_grad()
def _fold(student):
    if torch.serialization.get_default_mmap_options() != mmap.MAP_PRIVATE:
        raise ValueError("Private checkpoint mapping required")
    for block in student.blocks:
        for name in block.projections:
            update = getattr(block, name)
            merged = update.merged()
            update.weight.copy_(merged.weight)
            merged.weight = update.weight
            setattr(block, name, merged)
    return student.requires_grad_(False).eval()


def load(directory, adapter, expected):
    if adapter.is_symlink() or digest(adapter) != expected:
        raise ValueError("Changed final XLS-R adaptation")
    updates = torch.load(adapter, map_location="cpu", weights_only=True)
    if (
        not isinstance(updates, dict)
        or len(updates) != 292
        or list(updates) != sorted(updates)
        or any(
            not isinstance(t, torch.Tensor) or not t.is_contiguous() or t.dtype != torch.float32
            for t in updates.values()
        )
        or sum(t.numel() for t in updates.values()) != 13385984
        or any(k.endswith(".up.weight") and not t.count_nonzero() for k, t in updates.items())
    ):
        raise ValueError("Different adapter layout or missing update")
    with torch.serialization.set_default_mmap_options(mmap.MAP_PRIVATE):
        state = weights.read_checkpoint(directory)
        stem = wave.Stem.from_ssl(state)
        registered = apple.load().state_dict()
        if any(not torch.equal(t, registered[k]) for k, t in stem.state_dict().items()):
            raise ValueError("Official checkpoint differs from verified Apple stem")
        student = wave.convert(wave.Context.from_ssl(state))
        wave.load_adaptation(student, updates)
        context = _fold(student)
    weights.verify_file(directory / weights.CHECKPOINT, *weights.FILES[weights.CHECKPOINT])
    if (
        sum(p.numel() for p in context.parameters()) != 361508864
        or any(
            p.dtype != torch.float32 or p.device.type != "cpu" or p.requires_grad
            for model in (stem, context)
            for p in model.parameters()
        )
        or context.shape.primary != (8, 15, 18)
        or context.shape.taps != pool.TAPS
        or not context.causal
    ):
        raise ValueError("Unexpected merged model")
    return stem, context


def spans(ticks):
    if (
        ticks.ndim != 1 or not len(ticks) or ticks.dtype.kind not in "iu"
        or ticks.min() < 1 or ticks.max() > MAX_TICKS
    ):
        raise ValueError("Expected complete ShEMO clips up to 34 seconds")
    lo = total = 0
    for i, n in enumerate(ticks):
        if total + int(n) > SHARD_TICKS:
            yield lo, i
            lo, total = i, 0
        total += int(n)
    yield lo, len(ticks)


def _stream(context, frames, deadline):
    state = None
    parts = []
    for tick in torch.from_numpy(frames).float().split(4):
        budget(deadline)
        taps, state = context.step(tick[None], state)
        parts.append(torch.stack(taps))
    return torch.cat(parts, dim=2).numpy()


def _independent(models, pcm, frames, states, deadline):
    stem, context = models
    replay = apple.stream(stem, torch.from_numpy(pcm)[None])[0]
    if replay.dtype != torch.float32 or not np.array_equal(
        replay.half().numpy().view("u2"), frames.view("u2")
    ):
        raise ValueError("Stem replay changed at the FP16 boundary")
    budget(deadline)
    target = context(replay.half().float()[None])
    length = np.array([len(frames)], np.int64)
    unit = np.ones(1, np.int64)
    width = context.shape.width
    errors = {}
    for key, i in zip(KEYS, INDICES, strict=True):
        actual, expected = states[i], target[i][0].numpy()
        left = moments(actual, length)
        right = moments(expected, length)
        errors[key] = {
            "state": export._distance(actual, expected, length, key),
            "mean": export._distance(left[:, :width], right[:, :width], unit, key),
            "std": export._distance(left[:, width:], right[:, width:], unit, key),
        }
    return errors


@torch.inference_mode()
def encode(models, waves, ticks, deadline, witnesses=()):
    stem, context = models
    if (
        list(spans(ticks)) != [(0, len(ticks))]
        or context.training or not context.causal or context.shape.taps != pool.TAPS
        or torch.is_autocast_enabled("cpu")
        or torch.get_float32_matmul_precision() != "highest"
    ):
        raise ValueError("Expected one native FP32 causal shard")
    budget(deadline)
    frames = apple.inputs.convolve(waves, ticks, stem)
    lengths = ticks.astype(np.int64) * 4
    offsets = np.concatenate(([0], lengths.cumsum()))
    pool._array(frames, np.float16, (int(offsets[-1]), context.shape.stem))
    width = context.shape.width
    result = {key: np.empty((len(ticks), 2 * width), np.float32) for key in KEYS}
    hidden = hashlib.sha256()
    errors = {}
    with sdpa_kernel(SDPBackend.MATH):
        for ids in pool.batches(lengths):
            budget(deadline)
            counts = lengths[ids]
            if counts[-1] > pool.MAX_FRAMES:
                (row,) = ids
                states = _stream(context, frames[offsets[row] : offsets[row + 1]], deadline)
                valid = np.ones((1, int(counts[0])), bool)
            else:
                batch = pool._Batch.build(frames, lengths, offsets, ids, "cpu")
                states = pool._run(context, batch.padded, batch.counts, batch.allowed)
                valid = batch.valid
            pool._array(states, np.float32, (4, *valid.shape, width))
            if np.any(states[:, ~valid]):
                raise ValueError("Nonzero padded frames")
            for key, i in zip(KEYS, INDICES, strict=True):
                values = states[i][valid]
                pool._update(hidden, key, values)
                result[key][ids] = moments(values, counts)
            for i, row in enumerate(ids):
                if row in witnesses:
                    section = frames[offsets[row] : offsets[row + 1]]
                    errors[row] = _independent(
                        models, waves[row], section, states[:, i, :lengths[row]], deadline
                    )
    if set(errors) != set(witnesses):
        raise ValueError("Missing independent replay")
    evidence = pool.fingerprint({"frames": frames, "lengths": lengths}) + hidden.hexdigest()
    result["trace"] = np.frombuffer(bytes.fromhex(evidence), dtype=np.uint8)
    return result, errors
