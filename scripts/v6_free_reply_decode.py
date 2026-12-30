import time

import numpy as np
import torch


def _inputs(lm, rows, stops, cap, batch):
    embed = lm.get_input_embeddings()
    head = lm.get_output_embeddings()
    weight = embed.weight
    if (
        weight.ndim != 2 or weight.dtype != torch.float16 or weight.device.type not in ("cpu", "cuda")
        or head.weight is not weight or getattr(head, "bias", None) is not None
        or any(module.training for module in lm.modules()) or any(p.requires_grad for p in lm.parameters())
    ):
        raise ValueError("Expected a frozen FP16 decoder and its tied native vocabulary head")
    vocab, width = weight.shape
    if (
        type(cap) is not int or not 1 <= cap <= 48 or type(batch) is not int or not 1 <= batch <= 24
        or not isinstance(stops, (tuple, list)) or len(stops) != 2 or stops[0] == stops[1]
        or any(type(t) is not int or not 0 <= t < vocab for t in stops)
        or (vocab == 248320 and (width != 1024 or tuple(stops) != (248046, 248044)))
    ):
        raise ValueError("Invalid generation cap, batch limit or terminal IDs")
    if (
        type(rows) is not np.ndarray or rows.dtype != np.int64 or rows.ndim != 2
        or not rows.size or rows.shape[1] > 256 or rows.min() < -1 or rows.max() >= vocab
        or (rows[:, 0] < 0).any() or ((rows[:, :-1] < 0) & (rows[:, 1:] >= 0)).any()
    ):
        raise ValueError("Expected nonempty int64 prompt rows with -1 right padding")
    return (lm.model, embed, head), np.count_nonzero(rows >= 0, axis=1)


def _step(modules, ids, cache):
    decoder, embed, head = modules
    out = decoder(inputs_embeds=embed(ids), use_cache=True, cache=cache)
    if getattr(out, "cache", None) is None:
        raise ValueError("Missing native decoder cache")
    hidden = out.last_hidden_state
    vocab, width = head.weight.shape
    if hidden.shape != (*ids.shape, width) or hidden.dtype != torch.float16 or hidden.device != ids.device:
        raise ValueError("Expected one FP16 causal state per input token")
    logits = head(hidden[:, -1])
    if logits.shape != (len(ids), vocab) or logits.dtype != torch.float16 or logits.device != ids.device:
        raise ValueError("Expected full native FP16 logits for each last position")
    return logits, out.cache


def _single(modules, prefix, stops, cap):
    start = time.perf_counter_ns()
    result = np.full((1, cap), -1, np.int64)
    ids, cache = prefix, None
    for t in range(cap):
        logits, cache = _step(modules, ids, cache)
        token = logits.argmax(-1)
        choice = torch.where(torch.isfinite(logits).all(), token, -1).item()
        del logits
        if choice < 0:
            raise ValueError("Nonfinite singleton logits")
        if t == 0:
            first = time.perf_counter_ns()
        result[0, t] = choice
        if choice in stops:
            break
        ids = token[:, None]
    later = time.perf_counter_ns() - first if t else 0
    return result, first - start, later, t + 1, t + 1


def _group(modules, prefix, stops, cap):
    start = time.perf_counter_ns()
    ids, cache = prefix, None
    result = prefix.new_full((len(prefix), cap), -1)
    done = torch.zeros(len(prefix), device=prefix.device, dtype=torch.bool)
    bounds = []
    polls = 0
    for t in range(cap):
        logits, cache = _step(modules, ids, cache)
        token = logits.argmax(-1)
        bounds.extend(torch.aminmax(logits))
        del logits
        result[:, t] = token.masked_fill(done, -1)
        done |= (token == stops[0]) | (token == stops[1])
        if t % 4 == 0 or t == cap - 1:
            valid = torch.isfinite(torch.stack(bounds)).all()
            bounds.clear()
            polls += 1
            if t == 0:
                choices = torch.where(valid, token, -1).tolist()
                if min(choices) < 0:
                    raise ValueError("Nonfinite batched logits")
                first = time.perf_counter_ns()
                if all(x in stops for x in choices):
                    break
            else:
                status = torch.where(valid, done.all().long(), -1).item()
                if status < 0:
                    raise ValueError("Nonfinite batched logits")
                if status:
                    break
        ids = token[:, None]
    host = result.cpu().numpy()
    later = time.perf_counter_ns() - first if t else 0
    return host, first - start, later, t + 1, polls


def _counts(ids, stops):
    valid = ids >= 0
    lengths = valid.sum(1)
    last = ids[np.arange(len(ids)), lengths - 1]
    stopped = np.isin(last, stops)
    if (
        (lengths == 0).any() or (ids < -1).any() or (valid[:, 1:] & ~valid[:, :-1]).any()
        or (np.isin(ids, stops).sum(1) != stopped).any()
        or ((lengths < ids.shape[1]) & ~stopped).any()
    ):
        raise ValueError("Invalid reply boundary")
    return {
        "rows": len(ids), "tokens": int(lengths.sum()), "capped": int((~stopped).sum()),
        "stops": {str(token): int((last == token).sum()) for token in stops},
    }


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _panel(modules, prompts, lengths, stops, cap, batch, *, native=False, replay=False):
    device = prompts.device
    _sync(device)
    start = time.perf_counter_ns()
    n = len(prompts)
    output = np.empty((n, cap), np.int64)
    if native:
        order = np.arange(n)
        boundaries = range(1, n + 1)
        run = _single
    else:
        order = np.argsort(lengths, kind="stable")
        prompts = prompts.index_select(0, torch.from_numpy(order).to(device))
        edges = np.flatnonzero(np.diff(lengths[order])) + 1
        boundaries = [*edges.tolist(), n]
        run = _group
        _sync(device)
    first_ns = []
    later_ns = replay_ns = groups = peak = steps = slots = polls = 0
    begin = 0
    for end in boundaries:
        while begin < end:
            stop = min(begin + batch, end)
            index = order[begin:stop]
            prefix = prompts[begin:stop, :int(lengths[index[0]])]
            emitted, first, later, count, checks = run(modules, prefix, stops, cap)
            output[index] = emitted
            if replay and groups == 0:
                mark = time.perf_counter_ns()
                repeated = run(modules, prefix, stops, cap)[0]
                if not np.array_equal(emitted, repeated):
                    raise ValueError("Fresh-cache first-group replay changed")
                proof = _counts(repeated, stops)
                replay_ns = time.perf_counter_ns() - mark
            first_ns.extend([first] * len(index))
            later_ns += later
            groups += 1
            peak = max(peak, len(index))
            steps += count
            slots += len(index) * count
            polls += checks
            begin = stop
    _sync(device)
    elapsed = (time.perf_counter_ns() - start - replay_ns) / 1e9
    counts = _counts(output, stops)
    tokens = counts["tokens"]
    p50, p95 = np.quantile(first_ns, [0.5, 0.95], method="linear").tolist()
    stats = counts | {
        "elapsed_s": elapsed, "tokens_per_s": tokens / elapsed, "rows_per_s": n / elapsed,
        "groups": groups, "max_group": peak, "forward_steps": steps, "polls": polls,
        "computed_slots": slots, "inactive_slots": slots - tokens,
        "first_token_s": sum(first_ns) / (n * 1e9),
        "ttft_s": {"p50": p50 / 1e9, "p95": p95 / 1e9, "max": max(first_ns) / 1e9},
        "later_token_s": later_ns / ((tokens - n) * 1e9) if tokens > n else None,
    }
    if replay:
        stats["replay"] = proof | {"exact": True, "elapsed_s": replay_ns / 1e9}
    return output, stats


def _agreement(a, b):
    same = a == b
    return {
        "exact_sequences": int(same.all(1).sum()), "sequences": len(a),
        "exact_tokens": int((same & (a >= 0)).sum()),
        "tokens": int(((a >= 0) | (b >= 0)).sum()),
    }


@torch.inference_mode()
def decode(lm, rows, *, stops, cap=48, batch=24):
    start = time.perf_counter_ns()
    modules, lengths = _inputs(lm, rows, stops, cap, batch)
    device = modules[1].weight.device
    stops = tuple(stops)
    with torch.autocast(device.type, enabled=False):
        _sync(device)
        upload = time.perf_counter_ns()
        prompts = torch.from_numpy(rows.copy(order="C")).to(device)
        _sync(device)
        upload_s = (time.perf_counter_ns() - upload) / 1e9
        output, report = _panel(modules, prompts, lengths, stops, cap, batch, replay=True)
        n = min(len(rows), 16)
        sample = (modules, prompts[:n], lengths[:n], stops, cap)
        grouped, group_stats = _panel(*sample, batch)
        native, native_stats = _panel(*sample, 1, native=True)
    report["upload_s"] = upload_s
    report["comparison"] = {
        "rows": n, "grouped": group_stats, "native": native_stats,
        "grouped_vs_native": _agreement(grouped, native),
        "panel_vs_native": _agreement(output[:n], native),
        "panel_vs_grouped": _agreement(output[:n], grouped),
        "native_over_grouped_wall": native_stats["elapsed_s"] / group_stats["elapsed_s"],
        "grouped_over_native_tokens_per_s": group_stats["tokens_per_s"] / native_stats["tokens_per_s"],
    }
    report["wall_s"] = (time.perf_counter_ns() - start) / 1e9
    return output, report
