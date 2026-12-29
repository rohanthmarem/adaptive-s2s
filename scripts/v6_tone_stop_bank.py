import torch

if __package__:
    from scripts import v6_tone_rollout_gpu as roll
else:
    import v6_tone_rollout_gpu as roll


QUERIES = 271
TOKENS = 122203
EPS = 1e-6
CONFIG = {
    "width": 1024,
    "vocab": 248320,
    "size": 4096,
    "prompt": 224,
    "cap": 192,
    "reserved_start": 248044,
    "pad": 248044,
    "stops": [248046, 248044],
    "teacher_pack": 4,
    "micro_groups": 4,
    "head_chunk": 128,
    "subset_normalization_max_abs": 1e-4,
}


def _validate(model, layer, batch, support, cfg):
    if (
        not isinstance(cfg, dict)
        or any(type(cfg.get(k)) is not type(v) or cfg[k] != v for k, v in CONFIG.items())
        or "ordinary_exclusions" not in cfg
        or not isinstance(batch, dict)
        or set(batch) != {"prompts", "shuffled", "targets"}
        or any(
            not isinstance(t, torch.Tensor) or t.device.type != "cpu" or t.dtype != torch.long
            for t in batch.values()
        )
        or batch["prompts"].shape != (QUERIES, cfg["prompt"])
        or any(m.training for m in layer.modules())
        or getattr(layer, "static", False)
    ):
        raise ValueError("Expected the registered training inputs and frozen contextual readout")
    roll.parent.validate(batch, "train", cfg)
    head = roll.parent.cache.tied(model)
    if (
        head.weight.shape != (cfg["vocab"], cfg["width"])
        or any(
            p.requires_grad or p.device != head.weight.device or p.dtype != torch.float32
            for p in layer.parameters()
        )
        or not isinstance(support, torch.Tensor)
        or support.dtype != torch.long
        or support.device.type != "cpu"
        or support.shape != (cfg["size"],)
        or support.unique().numel() != len(support)
        or (support < 0).any()
        or (support >= cfg["vocab"]).any()
        or not roll.ordinary(cfg, "cpu")[support].all()
    ):
        raise ValueError("Unexpected output head or lexical support")
    lengths = (batch["targets"] >= 0).sum(-1)
    if int(lengths.sum()) != TOKENS:
        raise ValueError("Incomplete stop-inclusive training coverage")
    return head, lengths


def _alignment(bank, targets, support, cfg):
    device = support.device
    live = targets >= 0
    labels = targets[live].to(device)
    lookup = torch.full((cfg["vocab"],), -1, dtype=torch.long, device=device)
    lookup[support] = torch.arange(len(support), device=device)
    if (
        not 0 <= bank.max_error <= cfg["subset_normalization_max_abs"]
        or bank.hidden.shape != (TOKENS, cfg["width"])
        or bank.hidden.dtype != torch.float16
        or bank.base.shape != (TOKENS, cfg["size"])
        or bank.base.dtype != torch.float16
        or bank.gold.dtype != torch.float32
        or not torch.equal(bank.offsets.ge(0).cpu(), live)
        or not torch.equal(bank.offsets[bank.offsets >= 0], torch.arange(TOKENS, device=device))
        or not torch.equal(bank.positions, lookup[labels])
    ):
        raise ValueError("Teacher cache, support indices or normalization changed")
    return labels


def _matched(bank, layer, cfg):
    device = bank.hidden.device
    codes = torch.arange(4, device=device)
    for queries in torch.arange(QUERIES, device=device).split(cfg["micro_groups"]):
        layout = bank.offsets.index_select(0, queries)
        live = layout >= 0
        rows = layout[live]
        reference = bank.tokens(layer, queries)
        correction = layer(bank.hidden.index_select(0, rows))
        if (
            reference.shape != (len(queries), 4, 4, cfg["cap"])
            or reference.dtype != torch.float32
            or correction.shape != (len(rows), 4, cfg["size"])
            or correction.dtype != torch.float32
            or not torch.isfinite(reference).all()
            or reference.max() > 1e-5
        ):
            raise ValueError("Unexpected contextual projection or token likelihood")
        selected = codes.view(1, 4, 1).expand_as(layout)[live]
        matched = correction[torch.arange(len(rows), device=device), selected]
        del correction
        yield reference[:, codes, codes][live], matched


def _record(output, section, hidden, z, stops):
    raw = hidden.float()
    normalized = raw * torch.rsqrt(raw.square().mean(-1, keepdim=True) + EPS)
    output["hidden"][section] = normalized.half()
    stop = z.index_select(1, stops)
    stop_max, stop_index = stop.max(-1)
    z.index_fill_(1, stops, -torch.inf)
    other_max, other_index = z.max(-1)
    output["stop_id"][section] = stops[stop_index]
    output["nonstop_id"][section] = other_index
    output["stop_logit"][section] = stop_max
    output["nonstop_logit"][section] = other_max
    output["d"][section] = stop.logsumexp(-1) - z.logsumexp(-1)


def _replay(bank, layer, head, labels, support, cfg):
    stops = torch.tensor(sorted(cfg["stops"]), device=support.device, dtype=torch.long)
    chunk = cfg["head_chunk"]
    output = {
        "hidden": torch.empty_like(bank.hidden),
        "d": torch.empty_like(bank.gold),
        "stop_id": torch.empty_like(labels),
        "nonstop_id": torch.empty_like(labels),
        "stop_logit": torch.empty_like(bank.gold),
        "nonstop_logit": torch.empty_like(bank.gold),
    }
    aligned, errors, finite = [], [], []
    cursor = block_end = groups = 0
    for expected, delta in _matched(bank, layer, cfg):
        groups += 1
        group_start, group_end = cursor, cursor + len(expected)
        while cursor < group_end:
            if cursor == block_end:
                block_start = cursor
                block_end = min(cursor + chunk, TOKENS)
                block = head(bank.hidden[block_start:block_end])
                shape = (block_end - cursor, cfg["vocab"])
                if block.dtype != torch.float16 or block.shape != shape:
                    raise ValueError("Incorrect tied head projection")
                aligned.append(
                    (block.index_select(1, support) == bank.base[block_start:block_end]).all()
                )
            end = min(group_end, block_end)
            section = slice(cursor, end)
            local = slice(cursor - group_start, end - group_start)
            z = block[cursor - block_start : end - block_start].float()
            z[:, support] = bank.base[section].float() + delta[local]
            finite.append(torch.isfinite(z).all())
            gold = z.log_softmax(-1).gather(1, labels[section, None]).flatten()
            errors.append((gold - expected[local]).abs().amax())
            _record(output, section, bank.hidden[section], z, stops)
            del z
            cursor = end

    if (
        cursor != TOKENS
        or groups != (QUERIES + cfg["micro_groups"] - 1) // cfg["micro_groups"]
        or len(aligned) != (TOKENS + chunk - 1) // chunk
        or not torch.stack(aligned).all()
        or not torch.stack(finite).all()
        or any(not torch.isfinite(t).all() for t in output.values() if t.is_floating_point())
    ):
        raise ValueError("Incomplete, nonfinite or misaligned teacher projection")
    error = float(torch.stack(errors).amax())
    if not 0 <= error <= cfg["subset_normalization_max_abs"]:
        raise ValueError(f"Corrected teacher log probability disagrees by {error}")
    return output, {
        "support_aligned": True,
        "selected_gold_error": error,
        "positions_checked": cursor,
        "head_chunks": len(aligned),
        "projection_groups": groups,
    }


@torch.no_grad()
def build(model, layer, batch, support, cfg):
    head, lengths = _validate(model, layer, batch, support, cfg)
    device = head.weight.device
    before = roll.parent.stamp(model), roll.parent.stamp(layer)
    start = roll.parent.clock(device)
    with torch.autocast(device_type=device.type, enabled=False):
        teacher = roll.parent.teacher(model, batch, support, cfg)
        stats = roll.parent.describe(teacher, roll.parent.clock(device) - start)
        ids = support.to(device)
        labels = _alignment(teacher, batch["targets"], ids, cfg)
        output, checks = _replay(teacher, layer, head, labels, ids, cfg)
    if before != (roll.parent.stamp(model), roll.parent.stamp(layer)):
        raise ValueError("Frozen decoder or contextual readout changed")
    data = {k: value.contiguous().cpu() for k, value in output.items()}
    data["lengths"] = lengths
    audit = stats | checks | {
        "paths": lengths.numel(),
        "stop_positions": int((labels == cfg["stops"][0]).sum()),
        "nonstop_positions": TOKENS - lengths.numel(),
        "min_length": int(lengths.min()),
        "max_length": int(lengths.max()),
        "unchanged": True,
        "passed": True,
        "all_seconds": roll.parent.clock(device) - start,
    }
    return data, audit
