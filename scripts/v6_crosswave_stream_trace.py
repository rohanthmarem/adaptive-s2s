from __future__ import annotations

from time import perf_counter_ns

import numpy as np
import torch

from adaptive_s2s import listener_reference as features
from adaptive_s2s.affect_runtime import SAMPLES
from adaptive_s2s.causal_prosody import extract_causal_frames
from adaptive_s2s.innovation import check_cache
from adaptive_s2s.speaker_stream import TAPS
from adaptive_s2s.speaker_views import project
from scripts import v6_crosswave_stream_export as ref
from scripts.v6_chunk_runtime import bytes_retained

CACHE = (
    "waveform", "position", "key_value", "anchor", "moments",
    "enrollment", "turn_outputs", "prosody_arrays",
)


def cache_bytes(turn, ticks):
    model, wave, state = turn.model, turn.wave_cache, turn.cache
    shape = model.wave.context.shape
    context = wave.context
    if (
        context.offset != ticks * 4 or state.offset != ticks or not state.centered
        or context.owner is not model.wave.context.trunk._owner
        or tuple(wave.waveform.shape) != (1, model.wave.stem.context)
        or tuple(context.tail.shape) != (1, shape.width, shape.kernel // 2)
        or len(context.layers) != shape.depth
        or any(
            len(pair) != 2 or any(
                v.shape != (1, shape.heads, ticks * 4, shape.width // shape.heads)
                or v.dtype != torch.float32 for v in pair
            )
            for pair in context.layers
        )
        or any(m.n != ticks * (4 if k in TAPS else 1) for k, m in turn.moments.items())
    ):
        raise ValueError("Invalid retained speech cache or moment coverage")
    check_cache(state.anchor, 1, ticks, model.anchor.anchor.cfg)
    check_cache(state.parent, 1, ticks, model.anchor.parent.cfg)
    check_cache(state.change.layers, 1, ticks, model.anchor.change.cfg)
    sizes = (
        bytes_retained(wave.waveform),
        bytes_retained(context.tail),
        bytes_retained(context.layers),
        bytes_retained((state.anchor, state.parent, state.change)),
        sum(m.total.nbytes + m.squares.nbytes for m in turn.moments.values()),
        sum(v.nbytes for v in turn.session.history.history),
        bytes_retained((turn._anchor, turn.logits, tuple(turn.cues)))
        + turn.current.nbytes + turn.previous.nbytes,
        sum(x.nbytes for x in vars(turn.acoustic).values() if isinstance(x, np.ndarray)),
    )
    if sizes[2] != 2 * shape.depth * shape.width * ticks * 4 * 4:
        raise ValueError("Unexpected retained XLS-R key/value storage")
    return np.asarray(sizes, np.int64)


def measure(session, pcm, now=perf_counter_ns):
    if (
        pcm.ndim != 1 or not len(pcm) or len(pcm) % SAMPLES or pcm.dtype != np.float32
        or not np.isfinite(pcm).all()
    ):
        raise ValueError("Expected complete float32 audio ticks")
    blocks = pcm.reshape(-1, SAMPLES)
    n = len(blocks)
    times = np.empty(n, np.int64)
    scores = np.empty((n, 3, 8), np.float32)
    vectors = np.empty((n, session.model.reader.width), np.float32)
    for i, tick in enumerate(blocks):
        start = now()
        if not i:
            turn = session.stream()
        turn.push(tick)
        logits = session.commit(turn) if i + 1 == n else turn.scores()
        times[i] = now() - start
        scores[i] = logits.numpy()
        vectors[i] = turn.vector()
    if (times <= 0).any():
        raise ValueError("Nonpositive PCM tick clock")
    return {
        "timing_ns": times, "scores": scores, "vectors": vectors,
        "previous": turn.previous, "cache": cache_bytes(turn, n),
    }


def enrollment(finals):
    history = np.full((len(finals), 8), -1, np.int32)
    for i, row in enumerate(history):
        previous = np.arange(max(0, i - 8), i)
        row[:len(previous)] = previous
    return features.reference(finals, history)


@torch.inference_mode()
def native_prefixes(model, pcm):
    frames = extract_causal_frames(pcm)[0]
    encoded, _ = model.anchor.encode(torch.from_numpy(frames)[None])
    small, change = encoded[0].split(model.widths["small"], dim=-1)
    speech = model.wave(torch.from_numpy(pcm)[None])
    states = (small, change, *(h[0] for h in speech))
    columns = []
    ticks = len(pcm) // SAMPLES
    for name, values in zip(model.reader.names, states, strict=True):
        step = 4 if name in TAPS else 1
        if values.shape != (step * ticks, model.widths[name]):
            raise ValueError("Wrong native prefix extent")
        array = values.numpy()
        rows = np.concatenate([
            features.pool(array[:stop], np.array([stop])) for stop in range(step, len(array) + 1, step)
        ])
        columns.append(project(model.reader.bases[name], rows, model.reader.power))
    return np.concatenate(columns, axis=1)


@torch.inference_mode()
def calibrated(head, vectors, history):
    x = torch.from_numpy(vectors)
    h = torch.from_numpy(history)
    return torch.stack([net(x, h)[0] * alpha for net, alpha in head.heads], dim=1).numpy()


def controls(head, current, histories):
    zero = np.zeros_like(current)
    repeat = current * (8 / 10)
    references = (*histories, [zero] * 4, [repeat] * 4)
    return np.stack([
        np.stack([calibrated(head, current, prior) for prior in draws]) for draws in references
    ])


def audit(model, recordings, finals, batch):
    pieces = [native_prefixes(model, pcm) for pcm in recordings]
    lengths = [len(x) for x in pieces]
    if lengths != batch["ticks"].tolist():
        raise ValueError("Missing causal batch prefix")
    vectors = np.concatenate(pieces)
    prior = enrollment(np.stack([x[-1] for x in pieces]))
    return {
        "vectors": vectors,
        "scores": calibrated(model.reader, vectors, np.repeat(prior, lengths, axis=0)),
        "held_live": controls(model.reader, finals, batch["history"]),
    }


def validate_turns(turns, lengths, width, shape):
    for i, (row, n) in enumerate(zip(turns, lengths, strict=True)):
        ref.validate(row, {
            "timing_ns": (np.int64, (n,)),
            "scores": (np.float32, (n, 3, 8)),
            "vectors": (np.float32, (n, width)),
            "previous": (np.float32, (width,)),
            "cache": (np.int64, (len(CACHE),)),
        })
        counts = dict(zip(CACHE, row["cache"], strict=True))
        if (
            (row["timing_ns"] <= 0).any() or (row["cache"] <= 0).any()
            or counts["waveform"] != 80 * 4
            or counts["position"] != shape.kernel // 2 * shape.width * 4
            or counts["key_value"] != 2 * shape.depth * shape.width * n * 4 * 4
            or counts["enrollment"] != min(i + 1, 8) * width * 4
        ):
            raise ValueError("Invalid clocks or retained cache")
    previous = np.stack([x["previous"] for x in turns])
    finals = np.stack([x["vectors"][-1] for x in turns])
    if not np.array_equal(previous, enrollment(finals)):
        raise ValueError("Stream used the wrong enrollment history")
    return finals


def validate_audit(batch, lengths, width):
    n = sum(lengths)
    ref.validate(batch, {
        "vectors": (np.float32, (n, width)),
        "scores": (np.float32, (n, 3, 8)),
        "held_live": (np.float32, (4, 4, len(lengths), 3, 8)),
    })


def views(expected, actual):
    gaps = np.abs(expected - actual)
    return {
        k: {"mean": float(v.mean()), "max": float(v.max())}
        for k, v in zip(ref.VIEWS, np.split(gaps, len(ref.VIEWS), axis=1), strict=True)
    }


def matched(expected, actual, limits):
    gap = np.abs(expected - actual)
    hits = expected.argmax(-1) == actual.argmax(-1)
    return {
        "comparisons": hits.size,
        "top1": int(hits.sum()),
        "top1_by_head": hits.reshape(-1, 3).sum(0).tolist(),
        "score_max_error": float(gap.max()),
        "score_mean_error": float(gap.mean()),
        "pass": bool(hits.mean() >= limits["top_label_agreement"] and gap.max() <= limits["score_max_error"]),
    }


def summarize(groups, limits):
    turns = [t for _, stream, _ in groups for t in stream]
    times = [(x["timing_ns"] / 1e6).tolist() for x in turns]
    finals = np.stack([x["vectors"][-1] for x in turns])
    scores = np.stack([x["scores"][-1] for x in turns])
    vectors = np.concatenate([row["vectors"] for row, _, _ in groups])
    expected = np.concatenate([row["scores"] for row, _, _ in groups])
    result = ref.wf.old.summarize(expected, scores, vectors, finals, times)
    result["views"] = views(vectors, finals)
    native = np.concatenate([batch["vectors"] for _, _, batch in groups])
    online = np.concatenate([x["vectors"] for x in turns])
    prefix = ref.wf.old.compare(
        np.concatenate([batch["scores"] for _, _, batch in groups]),
        np.concatenate([x["scores"] for x in turns]),
        native, online, [ms for t in times for ms in t],
    )
    prefix["views"] = views(native, online)
    held = np.concatenate([row["held"] for row, _, _ in groups], axis=2)
    actual = np.concatenate([batch["held_live"] for _, _, batch in groups], axis=2)
    comparisons = {
        k: matched(a, b, limits)
        for k, a, b in zip(ref.fit.NAMES, held, actual, strict=True)
    }
    cache = np.stack([x["cache"] for x in turns])
    result["retained_bytes"] = {
        "fields": list(CACHE),
        "by_turn": cache.tolist(),
        "peak_final_tick": int(cache.sum(1).max()),
        "kv_per_tick": int(cache[0, CACHE.index("key_value")] // len(times[0])),
    }
    result["native_prefix"] = prefix
    result["matched_held"] = comparisons
    result["primary_pass"] = result["pass"]
    result["pass"] = result["primary_pass"] and prefix["pass"] and all(
        v["pass"] for v in comparisons.values()
    )
    return result
