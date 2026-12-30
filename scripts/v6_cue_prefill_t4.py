from dataclasses import dataclass, replace
from hashlib import sha256
from time import perf_counter_ns, process_time_ns

import torch

if __package__:
    from scripts import v6_cue_prefill as protocol
    from scripts import v6_prefix_reuse as native
else:
    import v6_cue_prefill as protocol
    import v6_prefix_reuse as native


require = protocol.require
CUT = protocol.CUT
FULL = "full_attention"
LINEAR = "linear_attention"
TYPES = (LINEAR, LINEAR, LINEAR, FULL) * 6


def _digest(raw):
    return sha256(raw.cpu().numpy()).hexdigest()


def _bytes(tensors):
    return torch.cat([x.contiguous().reshape(-1).view(torch.uint8) for x in tensors])


def _storage(tensors):
    stores = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tensors}
    return sum(stores.values())


def _lower(cache, length, device):
    require(len(cache.layers) == 24 and not cache.offloading, "Unexpected Qwen cache")
    parts = []
    lengths = []
    for i, layer in enumerate(cache.layers):
        active = i < CUT
        if TYPES[i] == FULL:
            require(layer.is_initialized is active, "Partial full attention cache")
            if not active:
                require(layer.keys is None and layer.values is None, "Precomputed conditioned K/V")
                continue
            for t in (layer.keys, layer.values):
                require(
                    t.shape == (1, native.KV[0], length, native.KV[1]) and t.dtype == torch.float16,
                    "Unexpected K/V dimensions",
                )
                parts.append(t)
        else:
            expected = {0: active}
            require(
                not layer.record_past and layer.has_previous_state == expected
                and layer.is_conv_states_initialized == layer.is_recurrent_states_initialized == expected,
                "Partial recurrent cache",
            )
            counter = layer.cumulative_length_linear
            require(counter.dtype == torch.int64 and counter.ndim == 0, "Invalid recurrent offset")
            if not active:
                require(
                    layer.conv_states == layer.recurrent_states == {0: None}
                    and layer.conv_kernel_size == {0: None} and counter.item() == 0,
                    "Conditioned block has already run",
                )
                continue
            conv, state = layer.conv_states[0], layer.recurrent_states[0]
            require(
                layer.conv_kernel_size == {0: native.CONV[-1]}
                and conv.shape == native.CONV and conv.dtype == torch.float16
                and state.shape == native.RECURRENT and state.dtype in (torch.float16, torch.float32)
                and (not parts or state.dtype == parts[1].dtype),
                "Unexpected lower recurrent state",
            )
            lengths.append(counter)
            parts.extend((conv, state, counter))
    require(
        len(parts) == 53 and all(t.device == device and not t.requires_grad for t in parts)
        and torch.stack(lengths).eq(length).all().item(),
        "Invalid depth, device or prompt length",
    )
    return parts


@dataclass
class _Body:
    hidden: torch.Tensor
    cache: object
    positions: torch.Tensor
    rotary: tuple
    masks: dict

    def pack(self):
        h = self.hidden
        n = h.shape[1]
        require(
            h.shape == (1, n, native.WIDTH) and h.dtype == torch.float16
            and self.positions.shape == (1, n) and self.positions.dtype == torch.int64
            and torch.equal(self.positions, torch.arange(n, device=h.device)[None])
            and len(self.rotary) == 2 and set(self.masks) == {FULL, LINEAR},
            "Invalid pre-19 residual or absolute positions",
        )
        parts = _lower(self.cache, n, h.device)
        parts.extend((h, self.positions, *self.rotary))
        parts.extend(self.masks[k] for k in (FULL, LINEAR) if self.masks[k] is not None)
        require(all(t.device == h.device and not t.requires_grad for t in parts), "Unexpected split tensor device")
        layout = tuple((tuple(t.shape), str(t.dtype)) for t in parts)
        layout += tuple(self.masks[k] is not None for k in (FULL, LINEAR))
        return parts, layout

    def forward(self, model, start, stop, active):
        for i in range(start, stop):
            if not active():
                return False
            self.hidden = model.layers[i](
                self.hidden, position_embeddings=self.rotary, attention_mask=self.masks[TYPES[i]],
                position_ids=self.positions, cache=self.cache, use_cache=True,
            )
        return active()


@dataclass(frozen=True)
class _Seal:
    layout: tuple
    raw: torch.Tensor
    resident_bytes: int

    @classmethod
    def capture(cls, body):
        parts, layout = body.pack()
        native._finite(parts)
        raw = _bytes(parts)
        return cls(layout, raw, _storage([*parts, raw]))

    def verify(self, body):
        parts, layout = body.pack()
        require(layout == self.layout and torch.equal(self.raw, _bytes(parts)), "Corrupted provisional state")

    def digest(self):
        h = sha256(repr(self.layout).encode())
        h.update(self.raw.cpu().numpy())
        return h.hexdigest()


@dataclass(frozen=True)
class _Pending:
    owner: object
    ids: tuple
    body: _Body
    seal: _Seal


@dataclass
class _Trace:
    ids: list
    scores: list
    first: int
    cache: object
    lower: _Seal | None

    def evidence(self, length):
        final_length = length + len(self.ids) - 1
        tensors = native._layout(self.cache, final_length, self.scores[0].device)
        native._finite(tensors)
        return {
            "hybrid": _digest(_bytes(tensors)), "state_length": final_length,
            "first_logits": _digest(_bytes(self.scores[:1])), "trajectory": _digest(_bytes(self.scores)),
            "lower": None if self.lower is None else self.lower.digest(),
        }


class Decoder:
    preparations = 0
    resumptions = 0
    native_prompts = 0
    decisions = 0

    def __init__(self, lm, adapter, deadline):
        from transformers.models.qwen3_5 import modeling_qwen3_5

        native._model(lm)
        require(
            tuple(lm.model.config.layer_types) == TYPES and lm.model.config.num_hidden_layers == 24
            and tuple(block.block_type for block in lm.model.layers) == TYPES
            and adapter.layers == (19, 23) and adapter.rank == 4
            and not any(m.training for m in adapter.modules())
            and not any(p.requires_grad for p in adapter.parameters())
            and sum(p.numel() for p in adapter.parameters()) == 36928,
            "Expected the frozen P40 context adapter and hybrid layout",
        )
        self.lm = lm
        self.adapter = adapter
        self.device = lm.get_input_embeddings().weight.device
        self.qwen = modeling_qwen3_5
        self.head = lm.get_output_embeddings()
        self.deadline = deadline

    def check(self):
        if perf_counter_ns() >= self.deadline:
            raise TimeoutError("D40 worker budget exceeded")

    def sync(self):
        torch.cuda.synchronize(self.device)
        self.check()

    def prepare(self, ids, active):
        self.check()
        self.preparations += 1
        model = self.lm.model
        cache = self.qwen.DynamicCache(config=model.config)
        hidden = model.embed_tokens(torch.tensor([ids], dtype=torch.long, device=self.device))
        positions = torch.arange(len(ids), device=self.device)[None]
        options = dict(
            config=model.config, inputs_embeds=hidden, attention_mask=None, cache=cache, position_ids=positions,
        )
        masks = {
            FULL: self.qwen.create_causal_mask(**options),
            LINEAR: self.qwen.create_recurrent_attention_mask(**options),
        }
        rotary = model.rotary_emb(hidden, positions[None].expand(3, 1, -1))
        body = _Body(hidden, cache, positions, rotary, masks)
        if not body.forward(model, 0, CUT, active):
            return None
        seal = _Seal.capture(body)
        self.sync()
        return _Pending(self, ids, body, seal)

    def _bound(self, code):
        codes = torch.tensor([code], dtype=torch.long, device=self.device)
        return self.adapter.bind(self.lm, codes).model

    def _native(self, model, ids, cache):
        out = model(input_ids=ids, use_cache=True, cache=cache)
        require(
            out.cache is not None and (cache is None or out.cache is cache)
            and out.last_hidden_state.shape == (*ids.shape, native.WIDTH)
            and out.last_hidden_state.dtype == torch.float16,
            "Lost native cache or hidden state",
        )
        return out.last_hidden_state, out.cache

    def _choose(self, hidden):
        logits = self.head(hidden[:, -1])
        require(logits.shape == (1, protocol.VOCAB) and logits.dtype == torch.float16, "Unexpected P40 logits")
        choice = logits.argmax(-1)
        token = torch.where(torch.isfinite(logits).all(), choice, -1).item()
        require(token >= 0, "Nonfinite P40 decision")
        return token, logits, choice[:, None]

    def decode(self, ids, code, state, limit, active):
        self.check()
        model = self._bound(code)
        if state is None:
            self.native_prompts += 1
            tokens = torch.tensor([ids], dtype=torch.long, device=self.device)
            hidden, cache = self._native(model, tokens, None)
        else:
            require(state.owner is self and state.ids == ids, "Changed decoder or rendered IDs")
            body = state.body
            state.seal.verify(body)
            self.resumptions += 1
            if not body.forward(model, CUT, len(TYPES), active):
                return None
            hidden, cache = model.norm(body.hidden), body.cache
        generated, scores = [], []
        for i in range(limit):
            self.check()
            if not active():
                return None
            if i:
                hidden, cache = self._native(model, tokens, cache)
            token, logits, tokens = self._choose(hidden)
            self.decisions += 1
            if not active():
                return None
            generated.append(token)
            scores.append(logits)
            if i == 0:
                first = perf_counter_ns()
            if token >= 248044:
                break
        return _Trace(generated, scores, first, cache, None if state is None else state.seal)

    def oracle(self, ids, code):
        self.sync()
        start = perf_counter_ns()
        model = self._bound(code)
        masks = {}
        captured = []

        def capture(module, args, kwargs):
            masks[module.block_type] = kwargs["attention_mask"]
            if module.block_type == FULL:
                body = _Body(args[0], kwargs["cache"], kwargs["position_ids"], kwargs["position_embeddings"], masks)
                captured.append(_Seal.capture(body))

        before = model.layers[CUT - 1].register_forward_pre_hook(capture, with_kwargs=True)
        after = model.layers[CUT].register_forward_pre_hook(capture, with_kwargs=True)
        try:
            hidden, cache = self._native(model, torch.tensor([ids], dtype=torch.long, device=self.device), None)
        finally:
            after.remove()
            before.remove()
        require(len(captured) == 1, "Expected one native pre-19 residual")
        token, logits, _ = self._choose(hidden)
        seal = captured[0]
        tensors = native._layout(cache, len(ids), self.device)
        native._finite(tensors)
        result = {
            "first": token, "first_logits": _digest(_bytes([logits])), "hybrid": _digest(_bytes(tensors)),
            "lower": seal.digest(), "guard_bytes": seal.raw.nbytes, "resident_bytes": seal.resident_bytes,
        }
        self.sync()
        result["elapsed_ns"] = perf_counter_ns() - start
        return result


def _identity(ids):
    sample = sha256(repr(ids).encode()).digest()
    return protocol.Prompt(object(), 0, 2, 32000, 32512, bytes(32), sample, ids)


def _control(final, reason, other):
    if reason == "edited":
        return replace(final, revision=1, ids=other, text=_identity(other).text)
    if reason == "aba":
        return replace(final, revision=0)
    if reason == "resumed":
        return replace(final, voice_end=final.voice_end - 512)
    require(reason in ("fallback", None), "Unrecognized refusal")
    return final


def _trial(decoder, ids, code, arm, limit, *, refusal=None, other=None):
    final = _identity(ids)
    offer = _control(final, refusal, other)
    origin = "fallback" if refusal == "fallback" else "stream"
    decoder.sync()
    cpu_start = process_time_ns()
    start = perf_counter_ns()
    turn = protocol.Turn(decoder, offer, lambda: True)
    if arm != "A":
        require(turn.prepare(), "Unexpected cancellation during setup")
    prepared = perf_counter_ns() if arm != "A" else start
    cue_at = prepared if arm == "B" else start
    route, trace = turn.finish(final, code, origin=origin, limit=limit)
    decoder.sync()
    end = perf_counter_ns()
    cpu = process_time_ns() - cpu_start
    require(trace is not None, "Missing timed response")
    return {
        "route": route, "ids": trace.ids, "reason": protocol.finish_reason(trace.ids, limit),
        "first_ns": trace.first - cue_at, "end_ns": end - cue_at, "prep_ns": prepared - start,
        "cpu_ns": cpu, **trace.evidence(len(ids)),
    }


def _cancel(decoder, ids):
    decoder.sync()
    prior = decoder.decisions
    start = perf_counter_ns()
    key = _identity(ids)
    turn = protocol.Turn(decoder, key, lambda: True)
    require(turn.prepare(), "Missing cancellation precondition")
    prep = perf_counter_ns() - start
    turn.cancel()
    route, trace = turn.finish(key, 0)
    decoder.sync()
    emitted = decoder.decisions - prior
    require(route == "revoked" and trace is None and emitted == 0, "Cancelled speculative state escaped")
    return {"route": route, "emitted": emitted, "prep_ns": prep, "elapsed_ns": perf_counter_ns() - start}


def measure(decoder, raw, start):
    prompts = protocol.panel(raw)
    cold = _trial(decoder, prompts[0], 0, "A", 1)
    for arm in "BC":
        _trial(decoder, prompts[0], 0, arm, 1)
    warmup = perf_counter_ns() - start
    records = []
    for index, row, code in protocol.cases():
        ids = prompts[protocol.ROWS.index(row)]
        oracle = decoder.oracle(ids, code)
        trials = []
        for repeat in range(protocol.REPEATS):
            order = protocol.render_order(index, repeat)
            trial = {"order": order}
            for arm in order:
                limit = 1 if repeat or arm == "C" else protocol.CAP
                trial[arm] = _trial(decoder, ids, code, arm, limit)
            trials.append(trial)
        record = {"row": row, "code": code, "length": len(ids), "oracle": oracle, "trials": trials}
        protocol._case(record, index, row, code, len(ids))
        records.append(record)
    revisions = []
    for index, reason in enumerate(protocol.REFUSALS):
        control = _trial(
            decoder, prompts[0], index, "B", protocol.CAP, refusal=reason, other=prompts[1],
        )
        require(protocol._same(control, records[index]["trials"][0]["A"]), "Incorrect fresh fallback")
        revisions.append({"case": index, "reason": reason, "result": control})
    cancel = _cancel(decoder, prompts[0])
    receipt = {
        "study": "D40", "input_sha": sha256(raw).hexdigest(), "budget_s": protocol.BUDGET,
        "cold_first_ns": cold["first_ns"], "work": {
            "preparations": decoder.preparations, "resumptions": decoder.resumptions,
            "native_prompts": decoder.native_prompts, "decisions": decoder.decisions,
        },
        "warmup_ns": warmup, "records": records, "revisions": revisions, "cancellation": cancel,
        "summary": protocol._summary(records, revisions), "wall_ns": perf_counter_ns() - start,
    }
    protocol.check(receipt, raw)
    return receipt


@torch.inference_mode()
def run(lm, adapter, raw):
    start = perf_counter_ns()
    decoder = Decoder(lm, adapter, start + protocol.BUDGET * 10**9)
    with torch.autocast("cuda", enabled=False):
        return measure(decoder, raw, start)
