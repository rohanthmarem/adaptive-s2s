import torch

if __package__:
    from scripts import v6_tone_rollout_gpu as roll
else:
    import v6_tone_rollout_gpu as roll


QUERIES = 12
POSITIONS = (0, 1, 8, 32, 96, 191)
LATE = 32
ORDER = ("neutral", "happy", "sad", "angry", "zero")
ROWS = (0, 1, 2, 3, 16)
EXPAND = (0, 1, 2, 3) * 4 + (4,)
EPS = 1e-6
LIMITS = {
    "hidden_relative_l2": 0.02,
    "normalized_relative_l2": 0.02,
    "logits_relative_l2": 0.02,
    "logits_max_abs": 0.25,
    "nonstop_margin_abs": 0.125,
    "ordinary_margin_abs": 0.125,
    "cross_regret": 0.0625,
    "first_argmax_changes": 0,
    "stop_flips": 0,
    "argmax_change_rate": 0.05,
    "late_argmax_change_rate": 0.1,
}
COUNTS = (
    "argmax_changes",
    "near_ties",
    "material_changes",
    "stop_flips",
    "near_tie_stop_flips",
    "incremental_only_stops",
    "full_only_stops",
    "stop_vs_ordinary_flips",
    "stop_id_changes",
    "nonstop_id_changes",
    "ordinary_id_changes",
)


def _validate(model, layer, batch, support, cfg, n):
    shapes = roll.INPUTS["train"]["shapes"]
    if (
        type(n) is not int
        or not 1 <= n <= QUERIES
        or set(batch) != set(shapes)
        or any(
            not isinstance(x, torch.Tensor)
            or x.device.type != "cpu"
            or x.dtype != torch.long
            or list(x.shape) != shapes[k]
            for k, x in batch.items()
        )
        or cfg["cap"] != shapes["targets"][-1]
        or cfg["prompt"] != shapes["prompts"][-1]
        or any(m.training for m in layer.modules())
        or any(p.requires_grad for p in layer.parameters())
    ):
        raise ValueError("Expected the frozen training batch and contextual readout")
    head = roll.parent.cache.tied(model)
    if (
        head.weight.shape != (cfg["vocab"], cfg["width"])
        or not isinstance(support, torch.Tensor)
        or support.dtype != torch.long
        or support.device.type != "cpu"
        or support.shape != (cfg["size"],)
        or not len(support)
        or support.unique().numel() != len(support)
        or (support < 0).any()
        or (support >= cfg["vocab"]).any()
        or not roll.ordinary(cfg, "cpu")[support].all()
    ):
        raise ValueError("Unexpected output head or training support")
    roll.parent.cache.lengths(batch["prompts"][:n], cfg["vocab"])
    return head


def _record(h, z, stops, ordinary):
    stop_value, index = z.index_select(1, stops).max(-1)
    nonstop = z.index_fill(1, stops, -torch.inf).max(-1)
    lexical = z.masked_fill(~ordinary, -torch.inf).max(-1)
    raw = h.float()
    return {
        "generated": z.argmax(-1),
        "stop_id": stops[index],
        "nonstop_id": nonstop.indices,
        "ordinary_id": lexical.indices,
        "stop_logit": stop_value,
        "nonstop_logit": nonstop.values,
        "ordinary_logit": lexical.values,
        "hidden": (raw * torch.rsqrt(raw.square().mean(-1, keepdim=True) + EPS)).half(),
    }


class _Decoder:
    def __init__(self, model, head, layer, support, cfg):
        self.model = model
        self.head = head
        self.layer = layer
        self.device = head.weight.device
        self.embed = model.get_input_embeddings()
        self.support = support.to(self.device)
        self.ordinary = roll.ordinary(cfg, self.device)
        self.stops = torch.tensor(sorted(cfg["stops"]), device=self.device)
        self.rows = torch.tensor(ROWS, device=self.device)
        self.expand = torch.tensor(EXPAND, device=self.device)
        self.codes = torch.arange(4, device=self.device)
        self.cap = cfg["cap"]

    def forward(self, ids, *, cache, use_cache):
        out = self.model.model(inputs_embeds=self.embed(ids), cache=cache, use_cache=use_cache)
        if use_cache and out.cache is None:
            raise ValueError("Missing incremental cache")
        h = out.last_hidden_state[:, -1]
        if h.dtype != torch.float16 or h.shape != (len(EXPAND), self.head.weight.size(1)):
            raise ValueError("Unexpected decoder hidden state")
        z = self.head(h).float()
        z[:4, self.support] += self.layer(h[:4])[self.codes, self.codes]
        h, z = h.index_select(0, self.rows), z.index_select(0, self.rows)
        if not (torch.isfinite(h).all() & torch.isfinite(z).all()):
            raise ValueError("Nonfinite decision")
        return (h, z, _record(h, z, self.stops, self.ordinary)), out.cache if use_cache else None


def _relative(x, reference):
    return (x.float() - reference.float()).norm(dim=-1) / reference.float().norm(dim=-1).clamp_min(1e-8)


def _stop_beats_ordinary(row):
    margin = row["stop_logit"] - row["ordinary_logit"]
    return (margin > 0) | ((margin == 0) & (row["stop_id"] < row["ordinary_id"]))


def _errors(incremental, full):
    hi, zi, a = incremental
    hf, zf, b = full
    i, j = a["generated"], b["generated"]
    pi = zi.gather(1, torch.stack((i, j), dim=1))
    pf = zf.gather(1, torch.stack((j, i), dim=1))
    ri, rf = pi[:, 0] - pi[:, 1], pf[:, 0] - pf[:, 1]
    regret = torch.maximum(ri, rf)
    near = (i != j) & (regret <= LIMITS["cross_regret"])
    inc_stop, full_stop = i == a["stop_id"], j == b["stop_id"]
    stop_delta = a["stop_logit"] - b["stop_logit"]
    values = {
        "hidden_relative_l2": _relative(hi, hf),
        "normalized_relative_l2": _relative(a["hidden"], b["hidden"]),
        "logits_relative_l2": _relative(zi, zf),
        "logits_max_abs": (zi - zf).abs().amax(-1),
        "stop_logit_abs": stop_delta.abs(),
        "incremental_regret": ri,
        "full_regret": rf,
        "cross_regret": regret,
        "argmax_changes": i != j,
        "near_ties": near,
        "material_changes": (i != j) & ~near,
        "stop_flips": inc_stop != full_stop,
        "near_tie_stop_flips": near & (inc_stop != full_stop),
        "incremental_only_stops": inc_stop & ~full_stop,
        "full_only_stops": full_stop & ~inc_stop,
        "stop_vs_ordinary_flips": _stop_beats_ordinary(a) != _stop_beats_ordinary(b),
        "stop_id_changes": a["stop_id"] != b["stop_id"],
    }
    for name in ("nonstop", "ordinary"):
        delta = a[name + "_logit"] - b[name + "_logit"]
        values[name + "_logit_abs"] = delta.abs()
        values[name + "_margin_abs"] = (stop_delta - delta).abs()
        values[name + "_min_stop_gap"] = (a["stop_logit"] - a[name + "_logit"]).abs()
        values[name + "_id_changes"] = a[name + "_id"] != b[name + "_id"]
    return values


def _query(decoder, prompt, checks):
    ids = prompt[prompt >= 0].to(decoder.device)[None].expand(len(EXPAND), -1)
    prefix = [ids]
    live = torch.ones(len(ROWS), dtype=torch.bool, device=decoder.device)
    trace = {}
    cache = None
    reference_seconds = 0.0
    forwards = 0
    for step in range(decoder.cap):
        current, cache = decoder.forward(ids, cache=cache, use_cache=True)
        row = current[2]
        for name, value in row.items():
            if not step:
                shape = (len(ROWS), decoder.cap, *value.shape[1:])
                trace[name] = value.new_full(shape, -1 if value.dtype == torch.long else 0)
            slot = trace[name][:, step]
            slot.copy_(torch.where(live[:, None] if value.ndim == 2 else live, value, slot))
        stop = live & (row["generated"] == row["stop_id"])
        flags = (live.long() + stop.long()).tolist()
        if step in POSITIONS or 2 in flags:
            start = roll.parent.clock(decoder.device)
            fresh, _ = decoder.forward(torch.cat(prefix, 1), cache=None, use_cache=False)
            errors = _errors(current, fresh)
            matrix = torch.stack([v.float() for v in errors.values()], dim=1).cpu()
            if not torch.isfinite(matrix).all():
                raise ValueError("Nonfinite prefix audit")
            for path, flag in enumerate(flags):
                if flag:
                    entry = dict(zip(errors, matrix[path].tolist(), strict=True))
                    checks.append((step, path, flag == 2, entry))
            del fresh
            forwards += 1
            reference_seconds += roll.parent.clock(decoder.device) - start
        if 1 not in flags:
            break
        live &= ~stop
        ids = row["generated"].index_select(0, decoder.expand)[:, None]
        prefix.append(ids)
    return trace, step + 1, forwards, reference_seconds


def _summary(rows, metrics):
    summary = {"rows": len(rows)}
    for name in metrics:
        items = (row[3][name] for row in rows)
        if name in COUNTS:
            summary[name] = int(sum(items))
        else:
            reduce = min if name.endswith("_min_stop_gap") else max
            summary[name] = reduce(items, default=None)
    summary["argmax_change_rate"] = summary["argmax_changes"] / len(rows) if rows else None
    return summary


def _audit(checks):
    metrics = checks[0][3].keys()
    all_rows = _summary(checks, metrics)
    late = _summary([x for x in checks if x[0] >= LATE], metrics)
    scheduled = {str(t): _summary([x for x in checks if x[0] == t], metrics) for t in POSITIONS}
    numeric = {
        k: all_rows[k] <= limit
        for k, limit in LIMITS.items()
        if k.endswith(("_l2", "_abs", "_regret"))
    }
    behavior = {
        "first_argmax_changes": scheduled["0"]["argmax_changes"] <= LIMITS["first_argmax_changes"],
        "stop_flips": all_rows["stop_flips"] <= LIMITS["stop_flips"],
        "argmax_change_rate": all_rows["argmax_change_rate"] <= LIMITS["argmax_change_rate"],
        "late_argmax_change_rate": (
            late["argmax_change_rate"] <= LIMITS["late_argmax_change_rate"] if late["rows"] else None
        ),
    }
    numeric_ok = all(numeric.values())
    behavior_ok = all(v is not False for v in behavior.values())
    return {
        "overall": all_rows,
        "late": late,
        "at_stop": _summary([x for x in checks if x[2]], metrics),
        "by_position": scheduled,
        "by_path": {
            k: _summary([x for x in checks if x[1] == i], metrics) for i, k in enumerate(ORDER)
        },
        "limits": dict(LIMITS),
        "checks": numeric | behavior,
        "numeric_passed": numeric_ok,
        "behavior_passed": behavior_ok,
        "passed": numeric_ok and behavior_ok,
    }


@torch.no_grad()
def capture(model, layer, batch, support, cfg, n):
    head = _validate(model, layer, batch, support, cfg, n)
    decoder = _Decoder(model, head, layer, support, cfg)
    start = roll.parent.clock(decoder.device)
    records, checks = [], []
    steps = forwards = 0
    fresh_seconds = 0.0
    for prompt in batch["prompts"][:n]:
        record, count, full_count, seconds = _query(decoder, prompt, checks)
        records.append(record)
        steps += count
        forwards += full_count
        fresh_seconds += seconds
    data = {k: torch.stack([v[k] for v in records]).cpu() for k in records[0]}
    elapsed = roll.parent.clock(decoder.device) - start
    ids = data["generated"]
    stopped = torch.isin(ids, decoder.stops.cpu())
    audit = _audit(checks)
    if audit["at_stop"]["rows"] != int(stopped.sum()):
        raise ValueError("Missing first-stop comparison")
    audit.update(
        queries=n,
        paths=n * len(ROWS),
        empty=int(stopped[:, :, 0].sum()),
        at_cap=int((~stopped.any(-1)).sum()),
        generated_tokens=int((ids >= 0).sum()),
        incremental_forwards=steps,
        reference_forwards=forwards,
        seconds=elapsed,
        reference_seconds=fresh_seconds,
        instrumented_incremental_seconds=elapsed - fresh_seconds,
    )
    return data, audit
