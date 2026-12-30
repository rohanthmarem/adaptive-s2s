from __future__ import annotations

import math
from time import perf_counter
from typing import NamedTuple

import numpy as np
import torch

from . import reasoning_softprefix as p97
from .prefix_reply import LIMIT, STOPS, AuditMismatch
from .tone_reply import _digest


VOCAB = 248320
WIDTH = 1024


class Generation(NamedTuple):
    token_ids: tuple[int, ...]
    metrics: dict


def _span(prompt, slots):
    if (not 1 <= len(prompt) <= 224
            or any(type(t) is not int or not 0 <= t < VOCAB or t == p97.PAD for t in prompt)):
        raise ValueError("Invalid unpadded Qwen prompt")
    markers = (p97.START, p97.AUDIO, p97.END)
    if slots is None:
        if set(markers).intersection(prompt):
            raise ValueError("Audio marker on text bypass")
        return None
    count = slots.counts()
    if count.numel() != 1 or count.item() != slots.size(1):
        raise ValueError("Expected one complete unpadded turn")
    size = slots.size(1) + 1
    if tuple(prompt.count(t) for t in markers) != (1, size, 1):
        raise ValueError("Wrong number of native audio placeholders")
    start = prompt.index(p97.START) + 1
    if (start + size >= len(prompt) - 1 or prompt[start + size] != p97.END
            or any(t != p97.AUDIO for t in prompt[start:start + size])):
        raise ValueError("Noncontiguous native audio block")
    return start


def project(mx, weights, values):
    def mlp(name, x):
        def parameter(key):
            return weights[name + "." + key]

        x = x @ parameter("0.weight").T + parameter("0.bias")
        x = 0.5 * x * (1 + mx.erf(x * math.sqrt(0.5)))
        x = x - mx.mean(x, axis=-1, keepdims=True)
        x = x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-5)
        x = x * parameter("2.weight") + parameter("2.bias")
        return x @ parameter("3.weight").T + parameter("3.bias")

    x = mx.clip((values - weights["center"]) / weights["scale"], -6, 6)
    summary = mx.concatenate((mx.mean(x, axis=1), x[:, -1]), axis=-1)
    return mx.concatenate((mlp("chunk", x), mlp("summary", summary)[:, None]), axis=1)


def _inject(mx, base, projected, start):
    stop = start + projected.shape[1]
    if (base.dtype != mx.float16 or projected.dtype != mx.float32
            or base.shape != (1, base.shape[1], WIDTH)
            or projected.shape != (1, projected.shape[1], WIDTH)
            or not 0 < start < stop < base.shape[1]):
        raise ValueError("Expected FP32 speech and native FP16 words")
    active = projected.astype(base.dtype)
    result = mx.concatenate((base[:, :start], active, base[:, stop:]), axis=1)
    mx.eval(result)
    original, actual, tokens = map(np.asarray, (base, result, active))
    if (
        actual.shape != original.shape or not np.isfinite(actual).all()
        or not tokens.any(axis=-1).all()
        or not (tokens != original[:, start:stop]).any(axis=-1).all()
        or actual[:, :start].tobytes() != original[:, :start].tobytes()
        or actual[:, stop:].tobytes() != original[:, stop:].tobytes()
        or actual[:, start:stop].tobytes() != tokens.tobytes()
    ):
        raise ValueError("Injection lost speech or changed unrelated embeddings")
    return result


@torch.inference_mode()
def audit_projection(prefix, slots, prompt, base, projected, merged):
    expected, mask = prefix(slots)
    original = torch.from_numpy(np.array(base, copy=True))
    reference = prefix.inject(torch.tensor([prompt]), original, slots).numpy()
    active = np.asarray(prompt) == p97.AUDIO
    actual = np.asarray(merged)
    fp32 = np.abs(np.asarray(projected) - expected.numpy())
    fp16 = np.abs(actual.astype(np.float32) - reference.astype(np.float32))
    if not np.isfinite(fp32).all() or not np.isfinite(fp16).all():
        raise AuditMismatch("Nonfinite projection comparison")
    metrics = {"projector_fp32_max_abs": float(fp32.max()), "injected_fp16_max_abs": float(fp16.max()),
               "untouched_rows": int((~active).sum())}
    if (not mask.all() or fp32.max() > 5e-5
            or actual[:, ~active].tobytes() != reference[:, ~active].tobytes()
            or not np.all(fp16 <= 5e-5 + 2 ** -10 * np.abs(reference.astype(np.float32)))):
        raise AuditMismatch("MLX and Torch P97 projection or embedding mismatch", **metrics)
    return metrics


def _decision(mx, logits):
    if logits.shape != (1, VOCAB) or logits.dtype != mx.float16:
        raise ValueError("Expected full native Qwen logits")
    valid, token = mx.all(mx.isfinite(logits)), mx.argmax(logits, axis=-1)
    mx.eval(valid, token)
    if not valid.item():
        raise FloatingPointError("Nonfinite greedy decision")
    return int(token.item())


def _full_step(mx, decoder, prompt, merged, previous, cached, token):
    ids = mx.array([list(prompt) + previous], dtype=mx.int32)
    if merged is not None and previous:
        suffix = decoder.backbone.embed_tokens(ids[:, len(prompt):])
        merged = mx.concatenate((merged, suffix), axis=1)
    full = decoder.advance(ids, decoder.text.make_cache(), merged)
    choice = _decision(mx, full)
    error = float(np.max(np.abs(np.asarray(full, dtype=np.float32) - np.asarray(cached, dtype=np.float32))))
    if choice != token:
        raise AuditMismatch("Cached and fresh full-prefix decisions disagree",
                            step=len(previous) + 1, logit_max_abs=error)
    return error


def greedy(mx, decoder, prompt, ids, merged, special, audit):
    start = perf_counter()
    cache = decoder.text.make_cache()
    if not cache:
        raise ValueError("Missing Qwen cache")
    errors, tokens = [], []
    try:
        for i in range(LIMIT):
            if i:
                ids = mx.array([[tokens[-1]]], dtype=mx.int32)
            logits = decoder.advance(ids, cache, None if i else merged)
            token = _decision(mx, logits)
            if not i:
                first = perf_counter() - start
            if audit:
                errors.append(_full_step(mx, decoder, prompt, merged, tokens, logits, token))
            tokens.append(token)
            if token in STOPS or token in special or token >= p97.PAD:
                break
    finally:
        cache.clear()
    stats = {"prefill_s": first, "generation_s": perf_counter() - start}
    if audit:
        stats.update(cache_steps=len(errors), cache_logit_max_abs=max(errors), cache_tokens_equal=True)
    return Generation(tuple(tokens), stats)


class PrefixDecoder:
    def __init__(self, decoder, prefix):
        from . import tone_attention_apple as apple

        apple.require_precision()
        self.mx, linear = apple._runtime()
        apple._check_decoder(decoder, apple.Layout(), self.mx, linear)
        self.decoder, self.prefix = decoder, prefix
        if prefix is not None:
            if prefix.arm != "g960" or prefix.training or prefix.center.device.type != "cpu":
                raise ValueError("Expected the evaluation G960 projector on CPU")
            self.weights = {
                key: self.mx.array(value.numpy()) for key, value in prefix.state_dict().items()
                if key != "noisy_token"
            }
            self.mx.eval(*self.weights.values())

    def generate(self, prompt, slots, special, *, audit=False):
        start = perf_counter()
        pos = _span(prompt, slots)
        mx = self.mx
        ids = mx.array([list(prompt)], dtype=mx.int32)
        merged = None
        stats = {"projection_s": 0.0}
        if pos is not None:
            if self.prefix is None:
                raise ValueError("No authorized audio projector")
            begun = perf_counter()
            base = self.decoder.backbone.embed_tokens(ids)
            vectors = project(mx, self.weights, mx.array(slots.values.numpy()))
            merged = _inject(mx, base, vectors, pos)
            stats.update(projection_s=perf_counter() - begun,
                         projection_sha256=_digest(vectors, "<f4"),
                         injection_sha256=_digest(merged, "<f2"))
            if audit:
                stats.update(audit_projection(self.prefix, slots, prompt, base, vectors, merged))
        setup = perf_counter() - start
        generated = greedy(mx, self.decoder, prompt, ids, merged, special, audit)
        stats.update(generated.metrics, decoder_first_s=setup + generated.metrics["prefill_s"],
                     decoder_total_s=perf_counter() - start)
        return Generation(generated.token_ids, stats)
