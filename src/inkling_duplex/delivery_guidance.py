import math
from dataclasses import dataclass
from time import perf_counter

import torch

from .apple_generation import greedy_ids


@dataclass(frozen=True)
class Guidance:
    floor: float = 0.05
    clip_nats: float = 1.75
    gain: float = 1.0

    def __post_init__(self):
        if (
            any(
                type(x) not in (float, int) or not math.isfinite(x)
                for x in (self.floor, self.clip_nats, self.gain)
            )
            or not 0 < self.floor <= 1
            or not 0 < self.clip_nats <= 100
            or not 0 <= self.gain <= 10
        ):
            raise ValueError("Invalid guidance settings")


def distribution(base, pair, settings, xp):
    if (
        len(base.shape) != 2
        or base.shape[0] != 1
        or base.shape[1] < 2
        or pair.shape != (2, base.shape[1])
    ):
        raise ValueError("Expected text and two acoustic branches with a shared vocabulary")
    text = base.astype(xp.float32)
    acoustic = pair.astype(xp.float32)
    valid = xp.all(xp.isfinite(text)) & xp.all(xp.isfinite(acoustic))
    centered = acoustic - xp.max(acoustic, axis=1, keepdims=True)
    logp = centered - xp.log(xp.sum(xp.exp(centered), axis=1, keepdims=True))
    shift = xp.clip(logp[0] - logp[1], -settings.clip_nats, settings.clip_nats)
    valid = valid & xp.all(xp.isfinite(shift))
    offset = text[0] - xp.max(text)
    scores = xp.where(offset >= math.log(settings.floor), offset + settings.gain * shift, -math.inf)
    return scores, valid


def branches(decoder, prompt, pad, bridge, weights, reference, xp):
    if (
        not isinstance(weights, torch.Tensor)
        or not isinstance(reference, torch.Tensor)
        or weights.ndim != 2
        or reference.shape != weights.shape
        or weights.shape[0] != 1
    ):
        raise ValueError("Expected one input and one reference distribution")
    inputs = []
    features = []
    for slots in (weights, reference):
        ids, embeddings = decoder.prefix(prompt, pad, bridge=bridge, slots=slots)
        if embeddings is None:
            raise ValueError("Missing acoustic embeddings")
        inputs.append(ids)
        features.append(embeddings)
    return xp.concatenate(inputs, axis=0), xp.concatenate(features, axis=0)


@torch.inference_mode()
def shifted(
    decoder,
    text,
    audio,
    pad,
    stops,
    limit,
    bridge,
    weights,
    reference,
    settings=Guidance(),
    *,
    backend=None,
):
    if backend is None:
        import mlx.core as backend
    xp = backend
    started = perf_counter()
    text_ids, embedding = decoder.prefix(text, pad)
    if embedding is not None:
        raise ValueError("Expected a words-only prior")
    heard_ids, paired = branches(decoder, audio, pad, bridge, weights, reference, xp)
    if torch.equal(weights, reference) or settings.gain == 0:
        delay = perf_counter() - started
        tokens, first, elapsed = decoder.generate(text, pad, stops, limit)
        return tokens, first + delay, elapsed + delay
    words = decoder.text.make_cache()
    styles = decoder.text.make_cache()
    setup = perf_counter() - started

    def step(last):
        if last is None:
            base = decoder.advance(text_ids, words)
            pair = decoder.advance(heard_ids, styles, paired)
        else:
            base = decoder.advance(xp.array([[last]], dtype=xp.int32), words)
            pair = decoder.advance(xp.array([[last], [last]], dtype=xp.int32), styles)
        scores, ok = distribution(base, pair, settings, xp)
        choice = xp.argmax(scores)
        xp.eval(choice, ok)
        if not ok.item():
            raise FloatingPointError("Non-finite guidance logits")
        return int(choice.item())

    tokens, first, elapsed = greedy_ids(step, stops, limit)
    return tokens, first + setup, elapsed + setup
