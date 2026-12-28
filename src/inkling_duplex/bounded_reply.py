from math import log
from time import perf_counter

import torch

from .timed_bridge import validate_mask

LIMIT = log(2)
PATHS = {
    "text": ("T",),
    "audio": ("A",),
    "audio_text": ("T", "A"),
    "residual": ("T", "A", "C"),
    "shuffled": ("T", "S", "C"),
    "timing": ("T", "C"),
}


def replace_content(slots, center, donor=None):
    valid = validate_mask(slots)
    if (
        len(slots) != 1
        or center.shape != (slots.size(-1),)
        or not center.isfinite().all()
        or not center.is_floating_point()
    ):
        raise ValueError("Expected one timed span and its fitted center")
    result = slots.clone()
    n = int(valid.sum())
    if donor is None:
        values = center[:-4]
    else:
        size = validate_mask(donor)
        if len(donor) != 1 or donor.size(-1) != slots.size(-1):
            raise ValueError("Incompatible donor slots")
        m = int(size.sum())
        indices = (2 * torch.arange(n, device=donor.device) + 1) * m // (2 * n)
        values = donor[0, indices, :-4]
    result[0, :n, :-4] = values
    if not torch.equal(valid, validate_mask(result)) or not torch.equal(
        result[:, :, -4:], slots[:, :, -4:]
    ):
        raise ValueError("Intervention changed clock, energy or quality")
    return result


def decision(xp, logits):
    if (
        not 1 <= len(logits) <= 3
        or logits[0].ndim != 2
        or logits[0].shape[0] != 1
        or not logits[0].shape[1]
        or any(v.shape != logits[0].shape for v in logits)
    ):
        raise ValueError("One vocabulary and one example per step required")
    text = logits[0].astype(xp.float32)
    top = xp.argmax(text, axis=-1, keepdims=True)
    valid = xp.all(xp.isfinite(text))
    if len(logits) == 1:
        ok, winner = bool(valid.item()), int(top.item())
        if not ok:
            raise FloatingPointError("Nonfinite generation scores")
        return winner, winner, 0.0
    other = logits[1].astype(xp.float32)
    negative = text if len(logits) == 2 else logits[2].astype(xp.float32)
    delta = other - negative
    valid = valid & xp.all(xp.isfinite(delta))
    relative = text - xp.take_along_axis(text, top, axis=-1)
    diff = delta - xp.take_along_axis(delta, top, axis=-1)
    valid = valid & xp.all(xp.isfinite(relative)) & xp.all(xp.isfinite(diff))
    scores = relative + xp.clip(diff, -LIMIT, LIMIT)
    choice = xp.argmax(scores, axis=-1, keepdims=True)
    gap = -xp.take_along_axis(relative, choice, axis=-1)
    if hasattr(xp, "eval"):
        xp.eval(valid, choice, top, gap)
    if not valid.item() or not 0 <= gap.item() <= LIMIT + 2.0e-6:
        raise FloatingPointError("Nonfinite or unbounded acoustic residual")
    return int(choice.item()), int(top.item()), float(gap.item())


def generate(model, mode, inputs, pad, stops, limit, *, xp=None):
    if xp is None:
        import mlx.core as xp
    if mode not in PATHS or not set(PATHS[mode]) <= inputs.keys() or not stops or limit < 1:
        raise ValueError("Missing bounded decoding branch or stopping condition")
    start = perf_counter()
    paths = []
    for key in PATHS[mode]:
        prompt, features = inputs[key]
        ids, embeddings = model.prefix(prompt, pad, **features)
        paths.append((ids, embeddings, model.text.make_cache()))
    if len({id(cache) for _, _, cache in paths}) != len(paths):
        raise ValueError("Each path must own its history cache")
    tokens = []
    top, gaps = [], []
    changed = 0
    worst = 0.0
    for index in range(limit):
        if tokens:
            next_id = xp.array([[tokens[-1]]], dtype=xp.int32)
            scores = [model.advance(next_id, cache) for _, _, cache in paths]
        else:
            scores = [model.advance(ids, cache, embeddings) for ids, embeddings, cache in paths]
        choice, text, gap = decision(xp, scores)
        if not index:
            first = perf_counter() - start
        changed += int(choice != text)
        worst = max(worst, gap)
        tokens.append(choice)
        top.append(text)
        gaps.append(gap)
        if choice in stops:
            break
    return {
        "tokens": tokens,
        "top": top,
        "gaps": gaps,
        "changed": changed,
        "max_gap": worst,
        "first_s": first,
        "seconds": perf_counter() - start,
    }
