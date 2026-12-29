from collections.abc import Mapping
from time import perf_counter

import numpy as np
import torch

from inkling_duplex.reversal import STOPS

if __package__:
    from . import v6_reversal_fit as fit
else:
    import v6_reversal_fit as fit


ARMS = ("base", "ce", "dpo", "no_cue", "no_preference")
QUERIES = {"prompts": 160, "no_cue": 80, "no_preference": 80}
CAP = 192


def _lengths(ids, vocab):
    if (
        not isinstance(ids, np.ndarray)
        or np.ma.isMaskedArray(ids)
        or ids.dtype != np.int64
        or ids.ndim != 2
        or not ids.size
        or ids.min() < -1
        or ids.max() >= vocab
        or (ids[:, 0] < 0).any()
        or ((ids[:, :-1] < 0) & (ids[:, 1:] >= 0)).any()
    ):
        raise ValueError("Expected nonempty int64 token sequences with -1 suffixes")
    return np.count_nonzero(ids >= 0, axis=1)


def validate(dev):
    if not isinstance(dev, Mapping) or set(dev) != set(QUERIES):
        raise ValueError("Expected only the three development prompt matrices")
    result = {}
    for key, count in QUERIES.items():
        ids = dev[key]
        _lengths(ids, fit.VOCAB)
        if ids.shape != (count, 256) or len(np.unique(ids, axis=0)) != count:
            raise ValueError("Unexpected development prompt count, width or duplicates")
        result[key] = ids.copy(order="C")
    return result


def _counts(ids, vocab, stops):
    lengths = _lengths(ids, vocab)
    final = ids[np.arange(len(ids)), lengths - 1]
    stopped = np.isin(final, stops)
    hits = np.count_nonzero(np.isin(ids, stops), axis=1)
    if (hits != stopped.astype(np.int64)).any() or ((lengths < ids.shape[1]) & ~stopped).any():
        raise ValueError("Each reply must end at its first stop or reach the full cap")
    return {
        "rows": len(ids),
        "tokens": int(lengths.sum()),
        "stops": {str(i): int((final == i).sum()) for i in stops},
        "capped": int((~stopped).sum()),
    }


def _trajectory(decoder, embed, head, prefix, row, stops):
    cache = None
    ids = prefix[None]
    start = perf_counter()
    for i in range(len(row)):
        out = decoder(inputs_embeds=embed(ids), use_cache=True, cache=cache)
        cache = out.cache
        if cache is None:
            raise ValueError("Missing native decoder cache")
        logits = head(out.last_hidden_state[:, -1])
        if logits.shape != (1, len(head.weight)) or logits.dtype != head.weight.dtype:
            raise ValueError("Expected the native last-position full-vocabulary logits")
        token = logits.argmax(dim=-1)
        choice = torch.where(torch.isfinite(logits).all(), token, -1).item()
        if choice < 0:
            raise ValueError("Nonfinite native logits")
        if i == 0:
            first = perf_counter()
        row[i] = choice
        if choice in stops:
            break
        ids = token[:, None]
    later = perf_counter() - first if i > 0 else 0.0
    return first - start, later


@torch.inference_mode()
def _decode(model, rows, *, stops, cap):
    embed = model.get_input_embeddings()
    head = model.get_output_embeddings()
    device, vocab = head.weight.device, len(head.weight)
    if (
        type(cap) is not int
        or not 1 <= cap <= CAP
        or not isinstance(stops, (tuple, list))
        or len(stops) != 2
        or any(type(i) is not int or not 0 <= i < vocab for i in stops)
        or stops[0] == stops[1]
    ):
        raise ValueError("Invalid greedy cap or terminal IDs")
    lengths = _lengths(rows, vocab)
    prompts = torch.from_numpy(rows).to(device)
    generated = np.full((len(rows), cap), -1, dtype=np.int64)
    first = later = 0.0
    with torch.autocast(device.type, enabled=False):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = perf_counter()
        for j, length in enumerate(lengths.tolist()):
            initial, rest = _trajectory(
                model.model, embed, head, prompts[j, :length], generated[j], stops
            )
            first += initial
            later += rest
        elapsed = perf_counter() - start
    counts = _counts(generated, vocab, stops)
    subsequent = counts["tokens"] - len(rows)
    return generated, counts | {
        "elapsed_s": elapsed,
        "first_token_s": first / len(rows),
        "later_token_s": later / subsequent if subsequent else None,
    }


def _evaluate(lm, states, report, dev, *, cap, stops):
    if report is None:
        raise ValueError("Expected the training report for strict adapter reload")
    generated, timing = {}, {}
    for replay in (False, True):
        layers = fit.reload(lm, states, report)
        for name in ARMS:
            key = name if name in QUERIES else "prompts"
            rows = dev[key]
            if replay:
                rows = rows[:4] if key == "prompts" else rows[:2]
            if name == "base":
                model = lm
            else:
                model = layers["ce" if name == "ce" else "dpo"].bind(lm)
            ids, stats = _decode(model, rows, stops=stops, cap=cap)
            if not replay:
                generated[name], timing[name] = ids, stats
                continue
            expected = generated[name][: len(rows)]
            counts = _counts(expected, len(lm.get_output_embeddings().weight), stops)
            if not np.array_equal(ids, expected) or any(stats[k] != v for k, v in counts.items()):
                raise ValueError(f"Fresh-cache replay changed for {name}")
            timing[name].update(replay_rows=stats["rows"], replay_tokens=stats["tokens"])
    return generated, timing


def evaluate(lm, states, report, dev):
    if (
        type(lm).__name__ != "Qwen3_5ForCausalLM"
        or lm.get_input_embeddings().weight.shape != (fit.VOCAB, 1024)
        or lm.get_input_embeddings().weight.dtype != torch.float16
        or lm.get_input_embeddings().weight.device.type != "cuda"
        or len(lm.model.layers) != 24
        or any(lm.model.layers[i].mlp.down_proj.in_features != 3584 for i in (22, 23))
    ):
        raise ValueError("Expected the frozen FP16 Qwen3.5-0.8B CUDA decoder")
    return _evaluate(lm, states, report, validate(dev), cap=CAP, stops=STOPS)
