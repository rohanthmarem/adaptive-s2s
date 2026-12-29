from __future__ import annotations

from collections.abc import Mapping, Set
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from inkling_duplex.tone_mlx import Layout
from scripts.v6_tone_generate import MAX_TOKENS, ToneGenerator, _prepare, _tokens

if TYPE_CHECKING:
    import numpy as np


PROJECTION_ROWS = 16


@dataclass(frozen=True, slots=True, eq=False)
class TeacherTrace:
    fresh_logp: np.ndarray
    incremental_logp: np.ndarray
    fresh_ids: np.ndarray
    incremental_ids: np.ndarray
    hidden_rel_l2: np.ndarray


def _inputs(generator, prompt_ids, answers, tones, stops):
    prompt = _tokens(prompt_ids, generator.vocab, prompt=True)
    if isinstance(stops, Set):
        raise ValueError("Teacher scoring requires an ordered stop list")
    stop_ids = _tokens(stops, generator.vocab, prompt=False)
    if len(stop_ids) != len(set(stop_ids)):
        raise ValueError("Expected distinct stop IDs")
    if isinstance(answers, (Mapping, Set, str, bytes)):
        raise ValueError("Expected an ordered collection of references")
    try:
        references, cues = iter(answers), iter(tones)
    except TypeError as exc:
        raise ValueError("Expected iterable references and tones") from exc
    ordinary = Layout().reserved_start
    targets = []
    for answer in references:
        if isinstance(answer, Set):
            raise ValueError("Expected an ordered reference")
        ids = _tokens(answer, generator.vocab, prompt=False)
        if (
            not 2 <= len(ids) <= MAX_TOKENS
            or ids[-1] != stop_ids[0]
            or any(token >= ordinary or token in stop_ids for token in ids[:-1])
        ):
            raise ValueError("Expected ordinary reference tokens followed by exactly one primary stop")
        targets.append(ids)
    prepared = tuple(_prepare(generator._head, cue) for cue in cues)
    if not targets or not prepared:
        raise ValueError("Expected at least one tone and one reference")
    return prompt, targets, prepared


def _fresh(generator, prompt, reference):
    mx = generator._mx
    ids = mx.array([prompt + reference[:-1]], dtype=mx.int32)
    hidden = generator._text.model(ids, cache=None)
    return hidden[0, len(prompt) - 1:]


def _likelihood(generator, hidden, base, gold, tone, greedy):
    import numpy as np

    mx = generator._mx
    count = hidden.shape[0]
    if tone is None:
        logits = base.astype(mx.float32)
    else:
        if count > 1:
            gate = mx.broadcast_to(tone._gate, (count, tone._gate.shape[1]))
            tone = replace(tone, _gate=gate)
        logits = generator._head(hidden, base, tone)
    selected = mx.take_along_axis(logits, gold, axis=1)[:, 0]
    logp = selected - mx.logsumexp(logits, axis=1)
    valid = mx.all(mx.isfinite(logits))
    if greedy:
        choice = mx.argmax(logits, axis=1)
        mx.eval(valid, logp, choice)
    else:
        mx.eval(valid, logp)
    values = np.asarray(logp).astype(np.float64, copy=False)
    if not valid.item() or not np.isfinite(values).all() or np.any(values > 0):
        raise FloatingPointError("Invalid teacher logits or token log probabilities")
    return values, np.asarray(choice).astype(np.int64, copy=False) if greedy else None


def _positions(generator, hidden, reference, tones, *, greedy=False):
    import numpy as np

    mx = generator._mx
    count = len(reference)
    if hidden.shape != (count, generator._text.args.hidden_size):
        raise ValueError("Misaligned teacher hidden states")
    logp = np.empty((len(tones), count), np.float64)
    choices = np.empty(logp.shape, np.int64) if greedy else None
    for start in range(0, count, PROJECTION_ROWS):
        block = slice(start, start + PROJECTION_ROWS)
        rows = hidden[block]
        gold = mx.array(reference[block], dtype=mx.int32)[:, None]
        base = generator._text.model.embed_tokens.as_linear(rows)
        if base.shape != (rows.shape[0], generator.vocab):
            raise ValueError("Misaligned tied vocabulary projection")
        for k, tone in enumerate(tones):
            values, tokens = _likelihood(generator, rows, base, gold, tone, greedy)
            logp[k, block] = values
            if greedy:
                choices[k, block] = tokens
    return logp, choices


def score(generator: ToneGenerator, prompt_ids, answers, tones, stops) -> np.ndarray:
    import numpy as np

    prompt, targets, prepared = _inputs(generator, prompt_ids, answers, tones, stops)
    scores = np.empty((len(prepared), len(targets)), np.float64)
    for column, reference in enumerate(targets):
        hidden = _fresh(generator, prompt, reference)
        logp, _ = _positions(generator, hidden, reference, prepared)
        scores[:, column] = logp.mean(axis=1, dtype=np.float64)
    return scores


def trace(generator: ToneGenerator, prompt_ids, answer, tones, stops) -> TeacherTrace:
    import numpy as np

    prompt, (reference,), prepared = _inputs(generator, prompt_ids, [answer], tones, stops)
    mx = generator._mx
    hidden = _fresh(generator, prompt, reference)
    fresh_logp, fresh_ids = _positions(generator, hidden, reference, prepared, greedy=True)
    baseline = np.asarray(hidden).astype(np.float64)
    incremental_logp = np.empty_like(fresh_logp)
    incremental_ids = np.empty_like(fresh_ids)
    errors = np.empty(len(reference), np.float64)
    cache = generator._text.make_cache()
    if not cache:
        raise ValueError("Expected a fresh diagnostic cache")
    try:
        for step in range(len(reference)):
            prefix = prompt if step == 0 else [reference[step - 1]]
            ids = mx.array([prefix], dtype=mx.int32)
            row = generator._text.model(ids, cache=cache)[:, -1, :]
            logp, tokens = _positions(generator, row, [reference[step]], prepared, greedy=True)
            incremental_logp[:, step] = logp[:, 0]
            incremental_ids[:, step] = tokens[:, 0]
            delta = np.asarray(row[0]) - baseline[step]
            errors[step] = np.linalg.norm(delta) / max(np.linalg.norm(baseline[step]), 1e-8)
    finally:
        cache.clear()
    if not np.isfinite(errors).all():
        raise FloatingPointError("Nonfinite diagnostic hidden states")
    return TeacherTrace(fresh_logp, incremental_logp, fresh_ids, incremental_ids, errors)
