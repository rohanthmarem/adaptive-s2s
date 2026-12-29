from __future__ import annotations

import hashlib

from scripts import decode_d19 as trial


def bits(array):
    import numpy as np

    values = np.asarray(array)
    if values.dtype not in (np.float16, np.float32) or not np.isfinite(values).all():
        raise ValueError("Invalid replay tensor")
    return values.dtype.str, tuple(values.shape), hashlib.sha256(np.ascontiguousarray(values)).hexdigest()


def active(cache, offset):
    if len(cache) != trial.LAYERS:
        raise ValueError("Incomplete replay cache")
    for i, layer in enumerate(cache):
        if trial.linear(i):
            if (
                layer.left_padding is not None or layer.lengths is not None
                or layer[0].shape != (1, 3, 6144) or layer[1].shape != (1, 16, 128, 128)
            ):
                raise ValueError("Unexpected recurrent layout")
            yield layer[0]
            yield layer[1]
        else:
            if layer.offset != offset:
                raise ValueError("Changed logical token position")
            for array in (layer.keys, layer.values):
                if array.shape != (1, 2, trial.PAGE, 256):
                    raise ValueError("Unexpected attention allocation")
                yield array[:, :, :offset, :]


class Checkpoint:
    def __init__(self, fingerprint=bits):
        self.fingerprint = fingerprint
        self.snapshot = None
        self.checks = 0

    def __call__(self, saved):
        if len(saved) != trial.LAYERS or any(len(pair) != 2 for pair in saved):
            raise ValueError("Incomplete prefix")
        observed = tuple(self.fingerprint(a) for pair in saved for a in pair)
        if self.snapshot is None:
            self.snapshot = observed
        elif observed != self.snapshot:
            raise ValueError("The shared prefix changed")
        self.checks += 1


class Trace:
    def __init__(self, tokens, fingerprint=bits):
        self.tokens = tokens
        self.fingerprint = fingerprint
        self.frames = []
        self.inputs = []

    def __call__(self, previous, logits, cache):
        if (previous is None) != (not self.frames) or logits.shape != (1, 248320):
            raise ValueError("Changed decode step")
        offset = self.tokens + len(self.frames)
        scores = self.fingerprint(logits)
        states = tuple(self.fingerprint(a) for a in active(cache, offset))
        self.frames.append((scores, states))
        self.inputs.append(previous)

    def verify(self, ids, stops, limit):
        if (
            not ids or not stops or len(ids) != len(self.frames) or len(ids) > limit
            or self.inputs != [None, *ids[:-1]] or set(stops).intersection(ids[:-1])
            or len(ids) < limit and ids[-1] not in stops
        ):
            raise ValueError("Different stop or feedback")
        return tuple(self.frames)


class Reference:
    def __init__(self, decoder, observe):
        self.decoder = decoder
        self.observe = observe
        self.prefix = decoder.prefix
        self.text = decoder.text
        self.initial = True

    def advance(self, ids, cache, embeddings=None):
        logits = self.decoder.advance(ids, cache, embeddings)
        self.observe(None if self.initial else ids.item(), logits, cache)
        self.initial = False
        return logits

    def generate(self, *args, **kwargs):
        self.initial = True
        return type(self.decoder).generate(self, *args, **kwargs)


def compare(reference, candidate, ids, actual, stops, limit):
    if list(ids) != list(actual):
        raise ValueError("Changed greedy IDs")
    baseline = reference.verify(ids, stops, limit)
    replay = candidate.verify(actual, stops, limit)
    for index, ((scores, states), (other_scores, other_states)) in enumerate(zip(baseline, replay, strict=True)):
        if scores != other_scores:
            raise ValueError(f"Different logits at step {index}")
        for j, pair in enumerate(zip(states, other_states, strict=True)):
            if pair[0] != pair[1]:
                raise ValueError(f"Different state at step {index} layer {j // 2} member {j % 2}")
    return {"steps": len(ids), "logit_checks": len(baseline),
            "cache_checks": sum(len(states) for _, states in baseline)}
