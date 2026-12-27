import numpy as np
import torch

from .acoustic_generation import _lengths


@torch.inference_mode()
def score_answers(
    decoder, prompt, answers, pad, bridge=None, slots=None, zero=False, *, chunk=32, xp=None
):
    if (
        not isinstance(chunk, int)
        or chunk < 1
        or answers.dtype not in (torch.int32, torch.int64)
        or torch.any((answers < 0) | (answers >= decoder.vocab))
    ):
        raise ValueError("Expected valid answer tokens and a positive projection batch")
    lengths = _lengths(answers, pad).cpu().numpy()
    if xp is None:
        import mlx.core as xp

    head, soft = decoder.prefix(prompt, pad, bridge, slots, zero)
    count = len(lengths)
    answers = answers[:, : int(lengths.max())].cpu()
    ids = xp.broadcast_to(head, (count, head.shape[1]))
    x = xp.broadcast_to(soft, (count, *soft.shape[1:])) if soft is not None else None
    if answers.size(1) > 1:
        suffix = xp.array(answers[:, :-1].contiguous().numpy(), dtype=xp.int32)
        ids = xp.concatenate([ids, suffix], axis=1)
        if x is not None:
            x = xp.concatenate([x, decoder.backbone.embed_tokens(suffix)], axis=1)
    hidden = decoder.backbone(ids, cache=None, input_embeddings=x)
    rows, steps = (answers != pad).nonzero(as_tuple=True)
    row = rows.numpy()
    states = hidden[
        xp.array(row, dtype=xp.int32), xp.array(steps.numpy() + head.shape[1] - 1, dtype=xp.int32)
    ]
    labels = xp.array(answers[rows, steps].numpy(), dtype=xp.int32)
    scores = []
    for n in range(0, len(row), chunk):
        logits = decoder.classifier(states[n : n + chunk]).astype(xp.float32)
        observed = xp.take_along_axis(logits, labels[n : n + chunk, None], axis=1)[:, 0]
        scores.append(np.asarray(observed - xp.logsumexp(logits, axis=1)))
    values = np.concatenate(scores)
    if not np.isfinite(values).all():
        raise FloatingPointError("Non-finite reference likelihood")
    return np.bincount(row, weights=values, minlength=count) / lengths
