import copy
import hashlib
import math
import time

import numpy as np


VOCAB = 248320
WIDTH = 1024
STOPS = (248046, 248044)
START = 248045
POPULATION = (512, 256, 74048, 159)
HISTORIES = 12
CAP = 48
KV = (2, 256)
CONV = (1, 6144, 4)
RECURRENT = (1, 16, 128, 128)
ATOL = 0.125
RTOL = 0.01
CONTROLS = (
    "wrong_owner", "wrong_history", "prefix_only", "disjoint_storage", "clone_identity",
    "mutated_copy", "wrong_length", "resident_unchanged", "alternate_replay", "first_reply_replay",
)


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _select(plain, stops):
    rows, width, tokens, longest = POPULATION
    _require(
        isinstance(stops, (tuple, list)) and all(type(t) is int for t in stops) and tuple(stops) == STOPS
        and type(plain) is np.ndarray and plain.dtype == np.int64 and plain.shape == (rows, width)
        and plain.min() >= -1 and plain.max() < VOCAB and (plain[:, 0] >= 0).all()
        and not ((plain[:, :-1] < 0) & (plain[:, 1:] >= 0)).any(),
        "Expected the plain P46 development matrix with native stop IDs",
    )
    lengths = (plain >= 0).sum(1)
    _require(lengths.sum() == tokens and lengths.max() == longest, "Wrong P46 prompt budget")
    groups = {}
    for i, raw in enumerate(plain):
        row = raw[:lengths[i]]
        markers = np.flatnonzero(np.isin(row, (START, *STOPS)))
        _require(
            markers.size == 9 and markers[0] == 0 and row[markers].tolist() == [START, STOPS[0]] * 4 + [START],
            "Expected four complete chat turns and the assistant header",
        )
        cut = int(markers[6])
        prefix, suffix = tuple(row[:cut].tolist()), tuple(row[cut:].tolist())
        groups.setdefault(prefix, {}).setdefault(suffix, i)
    eligible = [(len(p), *list(turns.values())[:2]) for p, turns in groups.items() if len(turns) >= 2]
    eligible.sort()
    count = len(eligible)
    _require(count >= HISTORIES, "Insufficient distinct histories with alternate turns")
    selected = [eligible[(2 * i + 1) * count // (2 * HISTORIES)] for i in range(HISTORIES)]
    return lengths, selected, {
        "plain_sha256": hashlib.sha256(plain.tobytes(order="C")).hexdigest(),
        "rows": rows, "histories": len(groups), "eligible": count, "selected": HISTORIES,
    }


def _parts(cache):
    _require(len(cache.layers) == 24 and not cache.offloading, "Wrong native cache structure")
    for i, layer in enumerate(cache.layers):
        if i % 4 == 3:
            _require(layer.is_initialized, "Uninitialized attention layer")
            yield layer.keys
            yield layer.values
        else:
            _require(
                not layer.record_past and layer.has_previous_state == {0: True}
                and layer.is_conv_states_initialized == layer.is_recurrent_states_initialized == {0: True}
                and layer.conv_kernel_size == {0: CONV[-1]},
                "Uninitialized linear attention layer",
            )
            yield layer.conv_states[0]
            yield layer.recurrent_states[0]
            yield layer.cumulative_length_linear


def _layout(cache, length, device):
    import torch

    counters = []
    tensors = tuple(_parts(cache))
    _require(all(t.device == device and not t.requires_grad for t in tensors), "Wrong native cache device")
    for i in range(0, len(tensors), 11):
        for j in (i, i + 3, i + 6):
            conv, state, count = tensors[j:j + 3]
            _require(
                conv.shape == CONV and conv.dtype == torch.float16 and state.shape == RECURRENT
                and state.dtype in (torch.float16, torch.float32) and state.dtype == tensors[1].dtype
                and count.ndim == 0 and count.dtype == torch.int64,
                "Incorrect GatedDeltaNet state",
            )
            counters.append(count)
        for tensor in tensors[i + 9:i + 11]:
            _require(
                tensor.shape == (1, KV[0], length, KV[1]) and tensor.dtype == torch.float16,
                "Incorrect K/V shape or absolute length",
            )
    _require(torch.stack(counters).eq(length).all().item(), "Wrong linear cache length")
    return tensors


def _finite(tensors):
    import torch

    _require(torch.stack([t.isfinite().all() for t in tensors]).all().item(), "Nonfinite cache state")


def _seal(tensors):
    import torch

    _finite(tensors)
    raw = torch.cat([t.contiguous().reshape(-1).view(torch.uint8) for t in tensors])
    return hashlib.sha256(raw.cpu().numpy()).digest()


def _storage(tensors):
    return {t.untyped_storage().data_ptr() for t in tensors}


def _clone(cache, tensors):
    memo = {id(t): t.clone() for t in tensors}
    branch = copy.deepcopy(cache, memo)
    copied = tuple(_parts(branch))
    _require(
        branch is not cache and branch.layers is not cache.layers
        and all(x is not y for x, y in zip(cache.layers, branch.layers, strict=True))
        and all(
            getattr(a, name) is not getattr(b, name)
            for i, (a, b) in enumerate(zip(cache.layers, branch.layers, strict=True)) if i % 4 != 3
            for name in (
                "conv_states", "recurrent_states", "has_previous_state", "conv_kernel_size",
                "is_conv_states_initialized", "is_recurrent_states_initialized",
            )
        )
        and all(memo[id(x)] is y for x, y in zip(tensors, copied, strict=True))
        and _storage(tensors).isdisjoint(_storage(copied)),
        "Fork shares native state with the resident prefix",
    )
    return branch


def _identity(lm):
    return id(lm), id(lm.model), tuple(
        (id(p), p.data_ptr(), None if p.is_inference() else p._version, p.requires_grad)
        for p in lm.parameters()
    )


class _Prefix:
    def __init__(self, lm, key, cache, device):
        self.key = key
        self.owner = _identity(lm)
        self.cache = cache
        self.device = device
        self.tensors = _layout(cache, len(key), device)
        self.digest = _seal(self.tensors)

    def fork(self, lm, prompt):
        _require(
            len(prompt) > len(self.key) and prompt[:len(self.key)] == self.key,
            "Wrong history or empty current turn",
        )
        _require(lm is not None and _identity(lm) == self.owner, "Wrong prefix owner or parameters")
        branch = _clone(self.cache, self.tensors)
        _layout(branch, len(self.key), self.device)
        return branch

    def verify(self):
        current = _layout(self.cache, len(self.key), self.device)
        _require(
            all(t is u for t, u in zip(self.tensors, current, strict=True)) and _seal(current) == self.digest,
            "Resident prefix changed",
        )

    def controls(self, lm, original, divergent):
        import torch

        for owner, tokens in ((None, original), (lm, divergent), (lm, self.key)):
            try:
                self.fork(owner, tokens)
            except ValueError:
                continue
            raise ValueError("Stale prefix was accepted")
        branch = self.fork(lm, original)
        tensors = tuple(_parts(branch))
        _require(_seal(tensors) == self.digest, "Fork changed native state")
        mutated = [tensors[j] for j in (0, 1, 9, 10)]
        for tensor in mutated:
            tensor.fill_(float("nan"))
        _require(torch.stack([t.isnan().all() for t in mutated]).all().item(), "Mutation control failed")
        tensors[2].add_(1)
        try:
            _layout(branch, len(self.key), self.device)
        except ValueError as exc:
            if str(exc) != "Wrong linear cache length":
                raise
        else:
            raise ValueError("Corrupt length was accepted")
        self.verify()


class _Trace:
    def __init__(self, chosen, logits, first, total, fork):
        self.chosen = chosen
        self.logits = logits
        self.first = first
        self.total = total
        self.fork = fork

    @property
    def stop(self):
        return self.chosen[-1] if self.chosen[-1] in STOPS else None

    def assert_replay(self, repeat, limit):
        import torch

        _require(
            self.chosen[:limit] == repeat.chosen
            and torch.equal(self.logits[:limit], repeat.logits),
            "Same-path replay changed or was truncated",
        )


def _compare(a, b):
    count = max(len(a.chosen), len(b.chosen))
    same = [x == y for x, y in zip(a.chosen, b.chosen)]
    mismatch = same.index(False) if False in same else None
    _require(mismatch is not None or len(same) == count, "Reply truncated without a differing decision")
    shared = count if mismatch is None else mismatch + 1
    ref = a.logits[:shared].float()
    delta = (b.logits[:shared].float() - ref).abs()
    normalized = delta / (ATOL + ref.abs() * RTOL)
    return {
        "A_tokens": len(a.chosen), "B_tokens": len(b.chosen), "A_stop": a.stop, "B_stop": b.stop,
        "A_total_ns": a.total, "B_total_ns": b.total, "first_mismatch": mismatch,
        "matching_tokens": sum(same), "union_tokens": count, "contexts": shared,
        "compared_logits": shared * VOCAB, "outside_tolerance": int((normalized > 1).sum().item()),
        "max_abs": delta.amax().item(), "max_normalized": normalized.amax().item(),
    }


class _Engine:
    def __init__(self, lm, plain, lengths, deadline):
        import torch

        self.lm = lm
        self.embed = lm.get_input_embeddings()
        self.head = lm.get_output_embeddings()
        self.device = self.embed.weight.device
        self.deadline = deadline
        self.forwards = 0
        self.rows = torch.from_numpy(plain.copy(order="C")).to(self.device)
        self.positions = torch.arange(plain.shape[1] + CAP, device=self.device)[None]
        self.prompts = [tuple(row[:n].tolist()) for row, n in zip(plain, lengths, strict=True)]
        self.sync()

    def sync(self):
        import torch

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def forward(self, ids, offset, cache):
        import torch

        if time.perf_counter_ns() >= self.deadline:
            raise TimeoutError("D35 worker budget exhausted before panel completion")
        self.forwards += 1
        out = self.lm.model(
            inputs_embeds=self.embed(ids), cache=cache, use_cache=True,
            position_ids=self.positions[:, offset:offset + ids.shape[1]],
        )
        _require(
            getattr(out, "cache", None) is not None and (cache is None or cache is out.cache)
            and out.last_hidden_state.shape == (*ids.shape, WIDTH)
            and out.last_hidden_state.dtype == torch.float16,
            "Missing cache or incorrect native causal state",
        )
        return out.last_hidden_state[:, -1], out.cache

    def build(self, index, cut):
        self.sync()
        start = time.perf_counter_ns()
        _, cache = self.forward(self.rows[index:index + 1, :cut], 0, None)
        self.sync()
        core = time.perf_counter_ns() - start
        prefix = _Prefix(self.lm, self.prompts[index][:cut], cache, self.device)
        ready = time.perf_counter_ns() - start
        return prefix, {
            "prefix_tokens": cut, "prefill_ns": core, "ready_ns": ready,
            "resident_bytes": sum(t.nbytes for t in prefix.tensors),
            "recurrent_element_bytes": prefix.tensors[1].element_size(),
        }

    def emit(self, index, prefix, limit):
        import torch

        self.sync()
        start = time.perf_counter_ns()
        prompt = self.prompts[index]
        offset, cache, fork = 0, None, 0
        if prefix is not None:
            cache = prefix.fork(self.lm, prompt)
            offset = len(prefix.key)
            self.sync()
            fork = time.perf_counter_ns() - start
        ids = self.rows[index:index + 1, offset:len(prompt)]
        chosen, scores = [], []
        for i in range(limit):
            state, cache = self.forward(ids, offset, cache)
            offset += ids.shape[1]
            logits = self.head(state)
            _require(logits.shape == (1, VOCAB) and logits.dtype == torch.float16, "Wrong native vocabulary")
            token = logits.argmax(-1)
            value = torch.where(torch.isfinite(logits).all(), token, -1).item()
            _require(value >= 0, "Nonfinite native logits")
            if i == 0:
                first = time.perf_counter_ns() - start
            chosen.append(value)
            scores.append(logits)
            if value in STOPS:
                break
            ids = token[:, None]
        total = time.perf_counter_ns() - start
        _require(
            (len(chosen) == limit or chosen[-1] in STOPS) and offset == len(prompt) + len(chosen) - 1,
            "Truncated trajectory or wrong absolute position",
        )
        _finite(_layout(cache, offset, self.device))
        return _Trace(chosen, torch.cat(scores), first, total, fork)

    def pair(self, index, prefix, parity):
        clocks = {"A_ns": [], "B_ns": [], "fork_ns": [], "orders": []}
        for r, limit in enumerate((CAP, 1, 1)):
            order = "AB" if (parity + r) % 2 == 0 else "BA"
            traces = {arm: self.emit(index, prefix if arm == "B" else None, limit) for arm in order}
            clocks["orders"].append(order)
            clocks["fork_ns"].append(traces["B"].fork)
            for arm in "AB":
                clocks[arm + "_ns"].append(traces[arm].first)
            if r == 0:
                full = traces
            else:
                for arm in "AB":
                    full[arm].assert_replay(traces[arm], 1)
        return {
            "prompt_tokens": len(self.prompts[index]), **clocks, **_compare(full["A"], full["B"]),
        }, full["B"]

    def history(self, rank, sample, divergent):
        cut, first, other = sample
        prefix, record = self.build(first, cut)
        prefix.controls(self.lm, self.prompts[first], self.prompts[divergent])
        a, original = self.pair(first, prefix, rank)
        b, alternate = self.pair(other, prefix, rank + 1)
        partial = self.emit(other, prefix, 3)
        alternate.assert_replay(partial, 3)
        repeat = self.emit(first, prefix, CAP)
        original.assert_replay(repeat, CAP)
        prefix.verify()
        return record | {
            "pairs": [a, b], "partial_tokens": len(partial.chosen),
            "interrupted": partial.stop is None, "replay_tokens": len(repeat.chosen),
            "partial_ns": partial.total, "replay_ns": repeat.total,
            "controls": {key: True for key in CONTROLS},
        }


def _positive(n):
    return type(n) is int and n > 0


def _valid_pair(p, size, parity):
    _require(
        set(p) == {
            "prompt_tokens", "A_ns", "B_ns", "fork_ns", "orders", "A_tokens", "B_tokens", "A_stop",
            "B_stop", "A_total_ns", "B_total_ns", "first_mismatch", "matching_tokens", "union_tokens",
            "contexts", "compared_logits", "outside_tolerance", "max_abs", "max_normalized",
        }
        and p["prompt_tokens"] == size
        and p["orders"] == ["AB" if (parity + i) % 2 == 0 else "BA" for i in range(3)]
        and all(
            isinstance(p[k], list) and len(p[k]) == 3 and all(_positive(ns) for ns in p[k])
            for k in ("A_ns", "B_ns", "fork_ns")
        )
        and all(x < y for x, y in zip(p["fork_ns"], p["B_ns"], strict=True)),
        "Invalid timing or pairing order",
    )
    for arm in "AB":
        n, stop, total = (p[arm + k] for k in ("_tokens", "_stop", "_total_ns"))
        _require(
            _positive(n) and n <= CAP and _positive(total) and total >= p[arm + "_ns"][0]
            and ((type(stop) is int and stop in STOPS) or (stop is None and n == CAP)),
            "Incorrect terminal or truncated trajectory",
        )
    length = max(p["A_tokens"], p["B_tokens"])
    common = min(p["A_tokens"], p["B_tokens"])
    diff = p["first_mismatch"]
    equal = p["matching_tokens"]
    same_stop = length == common and p["A_stop"] is not None and p["A_stop"] == p["B_stop"]
    distinct_end = length != common or p["A_stop"] != p["B_stop"]
    _require(
        _positive(p["union_tokens"]) and _positive(p["contexts"])
        and p["union_tokens"] == length and type(equal) is int and (
            (diff is None and p["contexts"] == equal == length == common and p["A_stop"] == p["B_stop"])
            or (
                type(diff) is int and 0 <= diff <= equal < common and p["contexts"] == diff + 1
                and (not same_stop or equal > diff)
                and (not distinct_end or diff == common - 1 or equal < common - 1)
            )
        ),
        "Impossible sequence agreement",
    )
    errors = p["outside_tolerance"]
    scaled, absolute = p["max_normalized"], p["max_abs"]
    _require(
        _positive(p["compared_logits"]) and p["compared_logits"] == p["contexts"] * VOCAB
        and type(errors) is int and 0 <= errors <= p["compared_logits"]
        and all(type(x) in (float, int) and math.isfinite(x) for x in (scaled, absolute))
        and 0 <= absolute <= 131008 and 0 <= scaled <= absolute / ATOL
        and (scaled > 1) == bool(errors) and (absolute == 0) == (scaled == 0)
        and (diff is None or absolute > 0),
        "Impossible FP16 drift",
    )


def _distribution(ns):
    p50, p95 = np.quantile(ns, (0.5, 0.95), method="linear").tolist()
    return {"p50_ms": p50 / 1e6, "p95_ms": p95 / 1e6, "max_ms": max(ns) / 1e6, "sum_ns": sum(ns)}


def _summary(histories):
    pairs = [p for h in histories for p in h["pairs"]]
    a = [sorted(p["A_ns"])[1] for p in pairs]
    b = [sorted(p["B_ns"])[1] for p in pairs]
    fresh, reuse = _distribution(a), _distribution(b)
    ratio = float(np.median([x / y for x, y in zip(a, b, strict=True)]))
    warm = ratio > 1 and reuse["p95_ms"] <= fresh["p95_ms"] and sum(b) < sum(a)
    changes = sum(p["first_mismatch"] is not None for p in pairs)
    errors = sum(p["outside_tolerance"] for p in pairs)
    parity = changes == errors == 0
    charges = [h["ready_ns"] for h in histories]
    breaks = []
    for i, cost in enumerate(charges):
        savings = sum(a[2*i:2*i + 2]) - sum(b[2*i:2*i + 2])
        breaks.append(2 * cost // savings + 1 if savings > 0 else None)
    return {
        "status": "numerical_mismatch" if not parity else ("warm_speedup" if warm else "no_speedup"),
        "promotion": False, "warm_speed_gate": warm, "numerical_parity": parity, "speedup": parity and warm,
        "histories": len(histories), "pairs": len(pairs), "ttft_repetitions_per_arm": 3,
        "interrupted": sum(h["interrupted"] for h in histories),
        "prefix": _distribution(charges), "prefill": _distribution([h["prefill_ns"] for h in histories]),
        "peak_resident_bytes": max(h["resident_bytes"] for h in histories),
        "A_ttft": fresh, "B_ttft": reuse, "paired_median_A_over_B": ratio,
        "fork": _distribution([sorted(p["fork_ns"])[1] for p in pairs]),
        "slower_pairs": sum(x < y for x, y in zip(a, b, strict=True)),
        "worst_regression_ms": max(0, max(y - x for x, y in zip(a, b, strict=True))) / 1e6,
        "A_total": _distribution([p["A_total_ns"] for p in pairs]),
        "B_total": _distribution([p["B_total_ns"] for p in pairs]),
        "A_tokens": sum(p["A_tokens"] for p in pairs), "B_tokens": sum(p["B_tokens"] for p in pairs),
        "A_capped": sum(p["A_stop"] is None for p in pairs), "B_capped": sum(p["B_stop"] is None for p in pairs),
        "first_use_A_ns": sum(a[::2]), "first_use_B_charged_ns": sum(charges) + sum(b[::2]),
        "two_uses_A_ns": sum(a), "two_uses_B_charged_ns": sum(charges) + sum(b),
        "break_even_uses_by_history": breaks, "never_break_even": breaks.count(None),
        "exact_sequences": len(pairs) - changes,
        "matching_tokens": sum(p["matching_tokens"] for p in pairs),
        "union_tokens": sum(p["union_tokens"] for p in pairs),
        "compared_logits": sum(p["compared_logits"] for p in pairs), "outside_tolerance": errors,
        "max_abs": max(p["max_abs"] for p in pairs), "max_normalized": max(p["max_normalized"] for p in pairs),
    }


def check(receipt, plain, *, stops):
    lengths, sample, info = _select(plain, stops)
    _require(
        set(receipt) == {
            "study", "selection", "budget_s", "upload_ns", "warmup_ns", "warmup_forwards",
            "forward_calls", "wall_ns", "histories", "summary",
        }
        and receipt["study"] == "D35" and receipt["selection"] == info
        and _positive(receipt["budget_s"]) and receipt["budget_s"] <= 300
        and _positive(receipt["wall_ns"]) and receipt["wall_ns"] <= receipt["budget_s"] * 10**9
        and _positive(receipt["warmup_ns"]) and _positive(receipt["upload_ns"])
        and type(receipt["warmup_forwards"]) is int and 3 <= receipt["warmup_forwards"] <= 5
        and _positive(receipt["forward_calls"])
        and type(receipt["histories"]) is list and len(receipt["histories"]) == HISTORIES,
        "Incomplete D35 receipt",
    )
    calls = receipt["warmup_forwards"]
    accounted = receipt["upload_ns"] + receipt["warmup_ns"]
    for rank, (h, (cut, first, other)) in enumerate(zip(receipt["histories"], sample, strict=True)):
        _require(
            set(h) == {
                "prefix_tokens", "prefill_ns", "ready_ns", "resident_bytes", "recurrent_element_bytes",
                "pairs", "partial_tokens", "interrupted", "replay_tokens", "partial_ns", "replay_ns", "controls",
            }
            and h["prefix_tokens"] == cut and type(h["pairs"]) is list and len(h["pairs"]) == 2
            and set(h["controls"]) == set(CONTROLS) and all(v is True for v in h["controls"].values())
            and all(_positive(h[k]) for k in (
                "ready_ns", "prefill_ns", "partial_ns", "replay_ns", "partial_tokens", "replay_tokens",
                "resident_bytes", "recurrent_element_bytes",
            ))
            and h["ready_ns"] >= h["prefill_ns"] and h["recurrent_element_bytes"] in (2, 4)
            and h["resident_bytes"] == (
                6 * 2 * math.prod(KV) * cut * 2
                + 18 * (math.prod(CONV) * 2 + math.prod(RECURRENT) * h["recurrent_element_bytes"] + 8)
            ),
            "Wrong history, cache geometry, controls or clock",
        )
        for j, p in enumerate(h["pairs"]):
            _valid_pair(p, int(lengths[(first, other)[j]]), rank + j)
            calls += p["A_tokens"] + p["B_tokens"] + 4
            accounted += p["A_total_ns"] + p["B_total_ns"] + sum(p["A_ns"][1:]) + sum(p["B_ns"][1:])
        a, b = h["pairs"]
        _require(
            h["partial_tokens"] == min(3, b["B_tokens"]) and h["replay_tokens"] == a["B_tokens"]
            and h["interrupted"] is (b["B_tokens"] > 3 or b["B_stop"] is None),
            "Incorrect alternate suffix replay or cancellation",
        )
        calls += 1 + h["partial_tokens"] + h["replay_tokens"]
        accounted += h["ready_ns"] + h["partial_ns"] + h["replay_ns"]
    summary = _summary(receipt["histories"])
    _require(
        receipt["wall_ns"] >= accounted and receipt["forward_calls"] == calls and receipt["summary"] == summary,
        "D35 accounting or decision mismatch",
    )
    return summary


def _model(lm):
    import torch

    embed = lm.get_input_embeddings()
    head = lm.get_output_embeddings()
    _require(
        type(lm).__name__ == "Qwen3_5ForCausalLM" and len(lm.model.layers) == 24
        and embed.weight.shape == (VOCAB, WIDTH) and embed.weight.dtype == torch.float16
        and embed.weight.device.type == "cuda" and head.weight is embed.weight and head.bias is None
        and not any(m.training for m in lm.modules()) and not any(p.requires_grad for p in lm.parameters())
        and all(isinstance(block.mlp.down_proj, torch.nn.Linear) for block in lm.model.layers),
        "Expected the frozen unadapted P46 FP16 CUDA backbone",
    )


def run(lm, plain, *, stops, budget_s=210):
    import torch

    start = time.perf_counter_ns()
    _require(_positive(budget_s) and budget_s <= 300, "Invalid D35 wall budget")
    deadline = start + budget_s * 10**9
    _model(lm)
    lengths, sample, info = _select(plain, stops)
    owner = _identity(lm)
    with torch.inference_mode(), torch.autocast(lm.get_input_embeddings().weight.device.type, enabled=False):
        mark = time.perf_counter_ns()
        engine = _Engine(lm, plain, lengths, deadline)
        upload = time.perf_counter_ns() - mark
        mark = time.perf_counter_ns()
        cut, first, _ = sample[0]
        warm, _ = engine.build(first, cut)
        engine.emit(first, None, 2)
        engine.emit(first, warm, 2)
        warm.verify()
        del warm
        warmup = time.perf_counter_ns() - mark
        warm_calls = engine.forwards
        histories = [
            engine.history(i, group, sample[(i + 1) % len(sample)][1])
            for i, group in enumerate(sample)
        ]
        engine.sync()
    _require(_identity(lm) == owner, "Decoder identity changed")
    result = {
        "study": "D35", "selection": info, "budget_s": budget_s, "upload_ns": upload,
        "warmup_ns": warmup, "warmup_forwards": warm_calls, "forward_calls": engine.forwards,
        "histories": histories, "summary": _summary(histories), "wall_ns": time.perf_counter_ns() - start,
    }
    if result["wall_ns"] > budget_s * 10**9:
        raise TimeoutError("D35 worker budget exceeded")
    check(result, plain, stops=stops)
    return result
